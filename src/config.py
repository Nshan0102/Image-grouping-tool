from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from typing import Tuple, Any, Dict


@dataclass
class QualityConfig:
    """Thresholds for conservative face filtering."""

    det_conf: float = 0.6
    min_face_ratio: float = 0.02  # area vs. image area
    min_face_width: int = 80
    blur_threshold: float = 90.0
    brightness_min: float = 20.0
    brightness_max: float = 235.0
    contrast_threshold: float = 12.0
    eye_distance_min_ratio: float = 0.18  # proxy for severe yaw/occlusion
    center_fraction: float = 0.7  # main-target central region
    size_tie_ratio: float = 0.12  # allow size tie within 12%
    sharpness_delta: float = 15.0
    allow_multiple_main_targets: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClusterConfig:
    method: str = "dbscan"  # dbscan|hdbscan
    threshold: float = 0.38  # cosine distance epsilon / selection epsilon
    min_samples: int = 2
    min_cluster_size: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AppConfig:
    input_dir: str
    output_dir: str
    mode: str = "link"  # link|copy
    workers: int = 1
    dry_run: bool = False
    clear_cache: bool = False
    det_size: int = 1280
    ctx_id: int = -1  # -1 CPU, >=0 GPU id
    quality: QualityConfig = QualityConfig()
    clustering: ClusterConfig = ClusterConfig()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            "mode": self.mode,
            "workers": self.workers,
            "dry_run": self.dry_run,
            "clear_cache": self.clear_cache,
            "det_size": self.det_size,
            "ctx_id": self.ctx_id,
            "quality": self.quality.to_dict(),
            "clustering": self.clustering.to_dict(),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline face clustering and organizer (conservative defaults)."
    )
    parser.add_argument("--input", required=True, help="Input directory with photos")
    parser.add_argument(
        "--output", default="./output", help="Output directory (will be created)"
    )
    parser.add_argument(
        "--mode",
        choices=["link", "copy"],
        default="link",
        help="Use symlinks by default; copies on Windows if symlinks unavailable.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="ProcessPool workers. Use 1 for GPU or low RAM; >1 CPU-only for speed.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Skip writing person folders.")
    parser.add_argument("--clear-cache", action="store_true", help="Drop cached detections.")

    # Quality overrides
    parser.add_argument("--det-conf", type=float, help="Min detection confidence.")
    parser.add_argument("--min-face-size", type=int, help="Min face width in pixels.")
    parser.add_argument(
        "--min-face-ratio",
        type=float,
        help="Min face area ratio vs image (e.g., 0.02 = 2%%).",
    )
    parser.add_argument(
        "--blur-threshold",
        type=float,
        help="Min variance of Laplacian for acceptable sharpness.",
    )
    parser.add_argument(
        "--allow-multiple-main-targets",
        action="store_true",
        help="Allow multiple main targets when sizes are similar.",
    )
    parser.add_argument(
        "--center-fraction",
        type=float,
        help="Fraction of image (0-1) defining central box for main-target (default 0.7).",
    )

    # Clustering
    parser.add_argument(
        "--cluster-method",
        choices=["dbscan", "hdbscan"],
        default="dbscan",
        help="Clustering backend (dbscan default).",
    )
    parser.add_argument(
        "--cluster-threshold",
        type=float,
        help="Cosine distance epsilon (DBSCAN) or selection epsilon (HDBSCAN).",
    )
    parser.add_argument(
        "--cluster-min-samples",
        type=int,
        help="Min samples for DBSCAN.",
    )
    parser.add_argument(
        "--cluster-min-size",
        type=int,
        help="Min cluster size for HDBSCAN.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> AppConfig:
    quality = QualityConfig()
    if args.det_conf is not None:
        quality.det_conf = args.det_conf
    if args.min_face_size is not None:
        quality.min_face_width = args.min_face_size
    if args.min_face_ratio is not None:
        quality.min_face_ratio = args.min_face_ratio
    if args.blur_threshold is not None:
        quality.blur_threshold = args.blur_threshold
    if args.allow_multiple_main_targets:
        quality.allow_multiple_main_targets = True
    if args.center_fraction is not None:
        quality.center_fraction = args.center_fraction

    clustering = ClusterConfig(
        method=args.cluster_method,
        threshold=args.cluster_threshold
        if args.cluster_threshold is not None
        else ClusterConfig.threshold,
        min_samples=args.cluster_min_samples
        if args.cluster_min_samples is not None
        else ClusterConfig.min_samples,
        min_cluster_size=args.cluster_min_size
        if args.cluster_min_size is not None
        else ClusterConfig.min_cluster_size,
    )

    return AppConfig(
        input_dir=args.input,
        output_dir=args.output,
        mode=args.mode,
        workers=max(1, args.workers),
        dry_run=args.dry_run,
        clear_cache=args.clear_cache,
        quality=quality,
        clustering=clustering,
    )

