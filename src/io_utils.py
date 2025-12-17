from __future__ import annotations

import hashlib
import logging
import os
import shutil
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import rawpy  # type: ignore
except Exception:  # pragma: no cover - optional dependency may be missing
    rawpy = None  # type: ignore


RAW_EXTS = {".cr2", ".cr3", ".nef", ".arw"}
JPG_EXTS = {".jpg", ".jpeg", ".jpe"}


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def compute_file_id(path: str) -> str:
    """Hash of path + mtime + size to track cache validity."""
    stat = os.stat(path)
    h = hashlib.sha1()
    h.update(path.encode("utf-8"))
    h.update(str(stat.st_mtime_ns).encode("utf-8"))
    h.update(str(stat.st_size).encode("utf-8"))
    return h.hexdigest()


def _orientation_from_exif(path: str) -> int:
    try:
        with Image.open(path) as img:
            return img.getexif().get(0x0112, 1)  # type: ignore
    except Exception:
        return 1


def _apply_orientation(img: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 1:
        return img
    if orientation == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if orientation == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def load_image(path: str, max_side: int = 2048) -> Optional[np.ndarray]:
    """Load image as BGR np.ndarray with EXIF orientation applied.

    CR2 is decoded through rawpy if available. Returns None on failure.
    """
    ext = os.path.splitext(path)[1].lower()
    orientation = _orientation_from_exif(path)
    try:
        if ext in RAW_EXTS and rawpy is not None:
            with rawpy.imread(path) as raw:
                # Fast half-size preview when available keeps things quick.
                rgb = raw.postprocess(
                    use_camera_wb=True, no_auto_bright=True, output_bps=8, half_size=True
                )
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif ext in RAW_EXTS and rawpy is None:
            logging.warning("rawpy not installed; cannot decode RAW %s", path)
            return None
        else:
            bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            logging.warning("Failed to read image %s", path)
            return None
        bgr = _apply_orientation(bgr, orientation)

        h, w = bgr.shape[:2]
        scale = max(h, w) / float(max_side)
        if scale > 1.0:
            new_w, new_h = int(w / scale), int(h / scale)
            bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return bgr
    except Exception as exc:  # pragma: no cover - robustness
        logging.warning("Error decoding %s: %s", path, exc)
        return None


def save_thumbnail(src_path: str, dst_path: str, size: int = 360) -> bool:
    """Create a small JPEG thumbnail for report display."""
    try:
        with Image.open(src_path) as img:
            img = ImageOps.exif_transpose(img)
            img.thumbnail((size, size))
            ensure_dir(os.path.dirname(dst_path))
            img.convert("RGB").save(dst_path, "JPEG", quality=85)
        return True
    except Exception:
        # fallback: try via cv2 for formats PIL cannot open
        bgr = cv2.imread(src_path)
        if bgr is None:
            return False
        h, w = bgr.shape[:2]
        scale = max(h, w) / float(size)
        if scale > 1.0:
            bgr = cv2.resize(bgr, (int(w / scale), int(h / scale)), interpolation=cv2.INTER_AREA)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        return cv2.imwrite(dst_path, bgr)


def safe_symlink_or_copy(src: str, dst: str, mode: str = "link") -> None:
    """Create symlink or copy with Windows fallback."""
    ensure_dir(os.path.dirname(dst))
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(src, dst)
    except (AttributeError, NotImplementedError, OSError):
        shutil.copy2(src, dst)

