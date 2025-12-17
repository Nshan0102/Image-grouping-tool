from __future__ import annotations

import concurrent.futures as cf
import json
import logging
import os
import sys
from functools import partial
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from src import cache, cluster, organize, quality, report
from src.config import AppConfig, build_arg_parser, config_from_args
from src.face_pipeline import FacePipeline
from src.io_utils import (
    RAW_EXTS,
    JPG_EXTS,
    compute_file_id,
    ensure_dir,
    load_image,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

_PIPELINE: FacePipeline | None = None
_CACHE_DIR: str = ""
_QUALITY_CFG = None
_DET_SIZE: int = 1280


def init_worker(pipeline_cfg: Dict, cache_dir: str, quality_cfg, det_size: int) -> None:
    global _PIPELINE, _CACHE_DIR, _QUALITY_CFG, _DET_SIZE
    _PIPELINE = FacePipeline(**pipeline_cfg)
    _CACHE_DIR = cache_dir
    _QUALITY_CFG = quality_cfg
    _DET_SIZE = det_size


def reapply_quality_and_main(result: Dict, qcfg) -> Dict:
    for face in result.get("faces", []):
        metrics = face.get("metrics", {})
        passed, reasons = quality.passes_quality(metrics, face.get("det_conf", 0.0), qcfg)
        face["quality"] = {"passed": passed, "reasons": reasons}
        face.setdefault("main_target", False)

    shape = result.get("image_shape", (1, 1, 3))
    if len(shape) < 2 or shape[0] <= 0 or shape[1] <= 0:
        shape = (1, 1, 3)
    main_indices = quality.select_main_targets(result.get("faces", []), qcfg, tuple(shape))
    for idx, face in enumerate(result.get("faces", [])):
        face["main_target"] = idx in main_indices
    return result


def analyze_image(path: str) -> Dict:
    global _PIPELINE
    file_id = compute_file_id(path)
    cached = cache.load(_CACHE_DIR, file_id)
    if cached is not None:
        return reapply_quality_and_main(cached, _QUALITY_CFG)

    if _PIPELINE is None:
        _PIPELINE = FacePipeline(det_size=_DET_SIZE)

    image = load_image(path, max_side=_DET_SIZE)
    if image is None:
        return {"path": path, "faces": [], "errors": ["load_failed"], "image_shape": [0, 0, 3]}

    detections = _PIPELINE.detect(image)
    faces: List[Dict] = []
    for det in detections:
        metrics = quality.compute_metrics(
            image, det["bbox"], np.array(det["landmarks"]) if det["landmarks"] is not None else None
        )
        passed, reasons = quality.passes_quality(metrics, det["det_conf"], _QUALITY_CFG)
        faces.append(
            {
                "bbox": det["bbox"],
                "det_conf": float(det["det_conf"]),
                "embedding": det["embedding"],
                "landmarks": det["landmarks"],
                "metrics": metrics,
                "quality": {"passed": passed, "reasons": reasons},
                "main_target": False,
            }
        )

    main_indices = quality.select_main_targets(faces, _QUALITY_CFG, image.shape)
    for idx in main_indices:
        faces[idx]["main_target"] = True

    result = {
        "path": path,
        "file_id": file_id,
        "image_shape": list(image.shape),
        "faces": faces,
        "errors": [],
    }
    cache.save(_CACHE_DIR, file_id, result)
    return result


def gather_files(input_dir: str) -> List[str]:
    allowed = RAW_EXTS | JPG_EXTS
    paths: List[str] = []
    for root, _, files in os.walk(input_dir):
        for name in files:
            if os.path.splitext(name)[1].lower() in allowed:
                paths.append(os.path.join(root, name))
    return sorted(paths)


def extract_embeddings(results: List[Dict]) -> Tuple[List[List[float]], List[Dict]]:
    embs: List[List[float]] = []
    face_refs: List[Dict] = []
    for img in results:
        for face in img.get("faces", []):
            if face["quality"]["passed"]:
                embs.append(face["embedding"])
                face_refs.append(face)
    return embs, face_refs


def apply_cluster_labels(face_refs: List[Dict], labels: List[int]) -> None:
    for face, label in zip(face_refs, labels):
        face["cluster"] = label


def ensure_cluster_default(results: List[Dict]) -> None:
    for img in results:
        for face in img.get("faces", []):
            if "cluster" not in face:
                face["cluster"] = -1


def run_sanity_checks(results: List[Dict], person_map: Dict[int, str], mapping: Dict[str, List]) -> None:
    # 1) Never assign photo to person if that person face not detected as main target.
    valid_pairs = set()
    for img in results:
        for face in img.get("faces", []):
            if face.get("main_target") and face.get("cluster", -1) >= 0:
                pid = person_map.get(face["cluster"])
                if pid:
                    valid_pairs.add((img["path"], pid))
    for pid, items in mapping.items():
        for path, _ in items:
            assert (
                (path, pid) in valid_pairs
            ), f"Sanity check failed: {path} in {pid} without main-target detection"

    # 2) Only main-target faces create folder inclusion for that image/person.
    for img in results:
        mapped_for_image = {pid for pid, lst in mapping.items() for path, _ in lst if path == img["path"]}
        if not mapped_for_image:
            continue
        for face in img.get("faces", []):
            pid = person_map.get(face.get("cluster", -1))
            if pid in mapped_for_image:
                assert face.get("main_target"), f"Non-main target from {img['path']} mapped to {pid}"


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config: AppConfig = config_from_args(args)

    input_dir = os.path.abspath(config.input_dir)
    output_dir = os.path.abspath(config.output_dir)
    ensure_dir(output_dir)
    cache_dir = os.path.join(output_dir, "cache")
    if config.clear_cache and os.path.exists(cache_dir):
        for f in os.listdir(cache_dir):
            try:
                os.remove(os.path.join(cache_dir, f))
            except Exception:
                pass

    files = gather_files(input_dir)
    if not files:
        logging.error("No images found in %s", input_dir)
        sys.exit(1)

    logging.info("Processing %d files (workers=%d)", len(files), config.workers)
    pipeline_cfg = {"det_size": config.det_size, "ctx_id": config.ctx_id}

    results: List[Dict] = []
    if config.workers > 1:
        with cf.ProcessPoolExecutor(
            max_workers=config.workers,
            initializer=init_worker,
            initargs=(pipeline_cfg, cache_dir, config.quality, config.det_size),
        ) as executor:
            for res in tqdm(executor.map(analyze_image, files), total=len(files)):
                results.append(res)
    else:
        init_worker(pipeline_cfg, cache_dir, config.quality, config.det_size)
        for path in tqdm(files):
            results.append(analyze_image(path))

    embeddings, face_refs = extract_embeddings(results)
    labels = cluster.cluster_embeddings(
        embeddings,
        method=config.clustering.method,
        threshold=config.clustering.threshold,
        min_samples=config.clustering.min_samples,
        min_cluster_size=config.clustering.min_cluster_size,
    )
    apply_cluster_labels(face_refs, labels)
    ensure_cluster_default(results)

    person_map = organize.build_cluster_person_map(labels)
    person_images = organize.collect_person_images(results, person_map)
    run_sanity_checks(results, person_map, person_images)

    index_payload = {
        "config": config.to_dict(),
        "person_map": person_map,
        "images": results,
    }
    with open(os.path.join(output_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index_payload, f, indent=2)

    if not config.dry_run:
        organize.write_person_folders(person_images, output_dir, mode=config.mode)
    report.build_report(results, person_map, output_dir)

    logging.info(
        "Done. %d persons found. Output at %s", len(person_map), output_dir
    )


if __name__ == "__main__":
    main()

