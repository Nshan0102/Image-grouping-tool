from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np


class FacePipeline:
    """Wrapper around insightface with optional face_recognition fallback."""

    def __init__(
        self,
        det_size: int = 1280,
        ctx_id: int = -1,
        model_name: str = "buffalo_l",
    ) -> None:
        self.det_size = det_size
        self.ctx_id = ctx_id
        self.model_name = model_name
        self._insight_app = None
        self._fallback_available = None

    def _load_insightface(self):
        if self._insight_app is not None:
            return self._insight_app
        from insightface.app import FaceAnalysis  # lazy import

        app = FaceAnalysis(name=self.model_name)
        app.prepare(ctx_id=self.ctx_id, det_size=(self.det_size, self.det_size))
        self._insight_app = app
        logging.info("Loaded insightface model=%s ctx_id=%s", self.model_name, self.ctx_id)
        return app

    def _load_fallback(self):
        if self._fallback_available is False:
            return None
        try:
            import face_recognition  # type: ignore
        except Exception:
            self._fallback_available = False
            return None
        self._fallback_available = True
        return face_recognition

    def detect(self, image_bgr: np.ndarray) -> List[Dict]:
        """Return list of detected faces with bbox, conf, embedding, landmarks."""
        try:
            app = self._load_insightface()
            insight_faces = app.get(image_bgr)
            results: List[Dict] = []
            for f in insight_faces:
                # Some versions provide normed_embedding, some embedding.
                emb = (
                    f.normed_embedding
                    if hasattr(f, "normed_embedding") and f.normed_embedding is not None
                    else f.embedding
                )
                if emb is None:
                    continue
                bbox = f.bbox.astype(float).tolist()
                landmarks = None
                if hasattr(f, "landmark_2d_106") and f.landmark_2d_106 is not None:
                    landmarks = np.array(f.landmark_2d_106)
                elif hasattr(f, "kps") and f.kps is not None:
                    landmarks = np.array(f.kps)

                results.append(
                    {
                        "bbox": bbox,
                        "det_conf": float(getattr(f, "det_score", 1.0)),
                        "embedding": emb.astype(float).tolist(),
                        "landmarks": landmarks.tolist() if landmarks is not None else None,
                    }
                )
            return results
        except Exception as exc:
            logging.warning("Insightface failed (%s). Trying fallback.", exc)

        face_recognition = self._load_fallback()
        if face_recognition is None:
            logging.error("No detection backend available.")
            return []

        rgb = image_bgr[:, :, ::-1]
        boxes = face_recognition.face_locations(rgb, model="hog")
        embeddings = face_recognition.face_encodings(rgb, boxes, num_jitters=1, model="small")
        results: List[Dict] = []
        for bbox, emb in zip(boxes, embeddings):
            top, right, bottom, left = bbox
            results.append(
                {
                    "bbox": [float(left), float(top), float(right), float(bottom)],
                    "det_conf": 0.85,  # heuristic
                    "embedding": emb.astype(float).tolist(),
                    "landmarks": None,
                }
            )
        return results

