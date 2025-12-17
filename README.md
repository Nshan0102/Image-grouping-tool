# Offline Face Grouping Tool

Conservative, offline face detector/clusterer that ingests JPEG + Canon RAW (`.CR2`) photos, filters out low‑quality faces, clusters by identity, and organizes main-target images into per-person folders using symlinks (or copies).

## Features
- InsightFace (buffalo\_l) for detection + embeddings; optional `face_recognition` fallback.
- Strict quality gates: detection confidence, face size, blur, brightness/contrast, yaw/occlusion proxy.
- Main-target enforcement: only largest, central, sharp faces per photo are kept.
- DBSCAN/HDBSCAN cosine clustering; outliers marked as unknown.
- Output: `person-###/` folders (links or copies), `index.json`, `report.html` with thumbnails.
- Caching per file hash for fast re-runs; dry-run mode to only emit JSON/report.

## Install
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
# Optional fallback (heavy build): pip install face_recognition
```

Notes:
- InsightFace downloads model weights on first run; keep network enabled once for that step (all processing is offline).
- RAW support needs `rawpy`; it is included in requirements. If missing, RAW files are skipped.
- Windows symlinks may require Developer Mode or administrator. If linking fails, the tool falls back to copying.

## Usage
```bash
python main.py --input "/home/dev/projects/AI/Image-grouping-tool/images" --output "./output"
```

Common options:
- `--mode link|copy` (default link; copy used automatically if links unsupported)
- `--workers N` (use 1 for GPU or to avoid VRAM issues; CPU-only can use more)
- `--dry-run` to skip creating person folders (still writes JSON + report)
- `--clear-cache` to drop cached detections
- Quality tuning: `--det-conf`, `--min-face-size`, `--min-face-ratio`, `--blur-threshold`, `--center-fraction`, `--allow-multiple-main-targets`
- Clustering: `--cluster-method dbscan|hdbscan`, `--cluster-threshold`, `--cluster-min-samples`, `--cluster-min-size`

Examples:
```bash
# Conservative default, symlinks
python main.py --input "/path/to/photos" --output "./output"

# Copy files instead of links
python main.py --input "/path/to/photos" --output "./output" --mode copy

# More permissive main-target tie handling and relaxed blur/center box
python main.py --input "/path/to/photos" --allow-multiple-main-targets --blur-threshold 70 --center-fraction 0.85

# HDBSCAN clustering
python main.py --input "/path/to/photos" --cluster-method hdbscan --cluster-threshold 0.40
```

## Output Layout
- `output/person-001/`, `person-002/`, ...: symlinks or copies of images where that person is the **main target** and face quality passed.
- `output/index.json`: full structured results (per-image detections, quality metrics, main-target decisions, cluster labels, config).
- `output/report.html`: quick visual review of main-target thumbnails per person.
- `output/cache/`: cached detections/embeddings per file hash (delete or `--clear-cache` to recompute).

## Thresholds (conservative defaults)
- Detection confidence ≥ 0.6
- Face area ≥ 2% of image **and** width ≥ 80 px (post downscale)
- Blur variance (Laplacian) ≥ 90
- Brightness within 20–235 and contrast ≥ 12
- Eye-distance ratio ≥ 0.18 (proxy for extreme yaw/occlusion)
- Main target: must be within central 70% box (tune with `--center-fraction`), largest (±12% tie), and sharp (within +15 blur of best)

Tighten thresholds to avoid false positives; relax them only if you see too many misses.

## Guarantees & Checks
- A photo is placed in a `person-###` folder **only** if that person’s face was detected, passed quality, and was selected as a main target in that photo.
- Outliers/noise clusters are ignored (label `-1`).
- Sanity checks run after clustering to ensure no non-main-target inclusions.

## Performance Tips
- Default `--workers 1` avoids GPU contention. Increase workers for CPU-only runs.
- Images are downscaled to a configurable detection size (`det_size` in code, default 1280).
- Cache keeps repeated runs fast; clear when you change files or models.

## Windows Symlink Notes
- Run Terminal as Administrator or enable Developer Mode to allow symlinks.
- If linking fails, the script transparently copies instead (or set `--mode copy`).

## Troubleshooting
- Missing RAW decoder: install `rawpy` (already in requirements) or convert CR2 to JPEG externally.
- InsightFace download blocked: pre-download buffalo\_l model into `~/.insightface/models`.
- dlib/face_recognition build issues: skip installing the optional fallback; primary pipeline uses InsightFace.

## Performance tuning
- GPU: use `--workers 1` to avoid GPU contention.
- CPU-only: start with `--workers 1`, then try 2–4; insightface already multithreads, so very high worker counts can hurt.
- To avoid over-threading when using multiple workers, you can set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` in your shell before running.

## Option reference (frequent)
- `--mode link|copy` – organize with symlinks or physical copies.
- `--det-conf`, `--min-face-size`, `--min-face-ratio`, `--blur-threshold`, `--center-fraction`, `--allow-multiple-main-targets` – quality/main-target tuning.
- `--cluster-method dbscan|hdbscan`, `--cluster-threshold`, `--cluster-min-samples`, `--cluster-min-size` – clustering sensitivity.
- `--clear-cache` – recompute detections/embeddings; otherwise cache speeds re-runs.
- `--dry-run` – produce `index.json` + `report.html` only, without person folders.

