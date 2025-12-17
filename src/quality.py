from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import QualityConfig


def face_area(bbox: List[float]) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, (x2 - x1) * (y2 - y1))


def laplacian_variance(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness_contrast(crop: np.ndarray) -> Tuple[float, float]:
    if crop.size == 0:
        return 0.0, 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)), float(np.std(gray))


def eye_distance_ratio(landmarks: Optional[np.ndarray], bbox: List[float]) -> float:
    """Heuristic proxy for severe yaw/occlusion using eye spacing vs bbox width."""
    if landmarks is None or len(landmarks) < 2:
        return 1.0  # assume OK when unknown
    x1, y1 = landmarks[0]
    x2, y2 = landmarks[1]
    dist = math.hypot(x2 - x1, y2 - y1)
    width = max(1e-6, bbox[2] - bbox[0])
    return float(dist / width)


def center_offset(bbox: List[float], image_shape: Tuple[int, int, int]) -> Tuple[float, float]:
    h, w = image_shape[:2]
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    return float(abs(cx - w / 2.0) / w), float(abs(cy - h / 2.0) / h)


def compute_metrics(
    image: np.ndarray,
    bbox: List[float],
    landmarks: Optional[np.ndarray],
) -> Dict[str, float]:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
    crop = image[y1:y2, x1:x2]

    area_ratio = face_area(bbox) / float(image.shape[0] * image.shape[1] + 1e-6)
    blur = laplacian_variance(crop)
    brightness, contrast = brightness_contrast(crop)
    eye_ratio = eye_distance_ratio(landmarks, bbox)
    off_x, off_y = center_offset(bbox, image.shape)

    return {
        "area_ratio": area_ratio,
        "width": float(x2 - x1),
        "height": float(y2 - y1),
        "blur": blur,
        "brightness": brightness,
        "contrast": contrast,
        "eye_distance_ratio": eye_ratio,
        "center_off_x": off_x,
        "center_off_y": off_y,
    }


def passes_quality(
    metrics: Dict[str, float],
    det_conf: float,
    config: QualityConfig,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if det_conf < config.det_conf:
        reasons.append(f"det_conf<{config.det_conf}")
    if metrics["area_ratio"] < config.min_face_ratio:
        reasons.append("face_too_small_ratio")
    if metrics["width"] < config.min_face_width:
        reasons.append("face_too_narrow")
    if metrics["blur"] < config.blur_threshold:
        reasons.append("blur")
    if metrics["brightness"] < config.brightness_min or metrics["brightness"] > config.brightness_max:
        reasons.append("brightness")
    if metrics["contrast"] < config.contrast_threshold:
        reasons.append("low_contrast")
    if metrics["eye_distance_ratio"] < config.eye_distance_min_ratio:
        reasons.append("yaw_or_occlusion")
    return len(reasons) == 0, reasons


def select_main_targets(
    faces: List[Dict[str, Any]],
    config: QualityConfig,
    image_shape: Tuple[int, int, int],
) -> List[int]:
    """Return indices of faces considered main targets."""
    if len(image_shape) < 2 or image_shape[0] <= 0 or image_shape[1] <= 0:
        return []
    qualified = [
        (idx, f)
        for idx, f in enumerate(faces)
        if f["quality"]["passed"]
    ]
    if not qualified:
        return []

    h, w = image_shape[:2]
    center_margin_x = (1.0 - config.center_fraction) / 2.0
    center_margin_y = (1.0 - config.center_fraction) / 2.0

    def in_center(face_bbox: List[float]) -> bool:
        cx = (face_bbox[0] + face_bbox[2]) / 2.0 / w
        cy = (face_bbox[1] + face_bbox[3]) / 2.0 / h
        return (
            center_margin_x <= cx <= 1.0 - center_margin_x
            and center_margin_y <= cy <= 1.0 - center_margin_y
        )

    # Candidate faces must be central.
    candidates = [(idx, f) for idx, f in qualified if in_center(f["bbox"])]
    if not candidates:
        return []

    # Score: prioritize area, then centrality, then sharpness.
    def score(face: Dict[str, Any]) -> float:
        area = face_area(face["bbox"])
        center_penalty = abs(face["metrics"]["center_off_x"]) + abs(face["metrics"]["center_off_y"])
        blur = face["metrics"]["blur"]
        return area * 1.0 - center_penalty * 0.1 + blur * 0.01

    candidates.sort(key=lambda tup: score(tup[1]), reverse=True)
    best_area = face_area(candidates[0][1]["bbox"])
    best_blur = candidates[0][1]["metrics"]["blur"]

    main_indices: List[int] = []
    for idx, face in candidates:
        area = face_area(face["bbox"])
        blur = face["metrics"]["blur"]
        size_close = area >= best_area * (1.0 - config.size_tie_ratio)
        sharp_enough = blur + config.sharpness_delta >= best_blur
        if not size_close:
            continue
        if not sharp_enough:
            continue
        if not config.allow_multiple_main_targets and main_indices:
            break
        main_indices.append(idx)

    if not main_indices:
        main_indices.append(candidates[0][0])
    return main_indices

