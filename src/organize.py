from __future__ import annotations

import os
import shutil
from typing import Dict, List, Tuple

from .io_utils import ensure_dir, safe_symlink_or_copy


def build_cluster_person_map(labels: List[int]) -> Dict[int, str]:
    cluster_ids = sorted(list({l for l in labels if l >= 0}))
    return {cid: f"person-{idx+1:03d}" for idx, cid in enumerate(cluster_ids)}


def assign_person_ids(results: List[Dict], labels: List[int]) -> Dict[str, int]:
    """Update results faces with cluster label, return label counts."""
    counts: Dict[str, int] = {}
    idx = 0
    for img in results:
        for face in img["faces"]:
            if face["quality"]["passed"]:
                face["cluster"] = labels[idx]
                idx += 1
            else:
                face["cluster"] = -1
    # count
    for img in results:
        for face in img["faces"]:
            label = face.get("cluster", -1)
            if label >= 0:
                counts[str(label)] = counts.get(str(label), 0) + 1
    return counts


def collect_person_images(results: List[Dict], person_map: Dict[int, str]) -> Dict[str, List[Tuple[str, str]]]:
    """Return mapping person_id -> list of (image_path, suggested_name)."""
    mapping: Dict[str, List[Tuple[str, str]]] = {}
    for img in results:
        path = img["path"]
        basename = os.path.basename(path)
        for face in img["faces"]:
            label = face.get("cluster", -1)
            if label < 0:
                continue
            if not face.get("main_target", False):
                continue
            person_id = person_map.get(label)
            if person_id is None:
                continue
            mapping.setdefault(person_id, []).append((path, basename))
    return mapping


def write_person_folders(
    person_images: Dict[str, List[Tuple[str, str]]],
    output_dir: str,
    mode: str = "link",
) -> None:
    for person_id, images in person_images.items():
        person_dir = os.path.join(output_dir, person_id)
        ensure_dir(person_dir)
        name_counts: Dict[str, int] = {}
        for src, base in images:
            target_name = base
            if target_name in name_counts:
                name_counts[target_name] += 1
                stem, ext = os.path.splitext(base)
                target_name = f"{stem}_{name_counts[base]}{ext}"
            else:
                name_counts[target_name] = 0
            dst = os.path.join(person_dir, target_name)
            if os.path.exists(dst):
                continue
            safe_symlink_or_copy(src, dst, mode=mode)


def clear_output_dirs(output_dir: str) -> None:
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

