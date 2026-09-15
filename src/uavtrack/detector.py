"""Person-detection front end and the foot-pixel measurement.

Two measurement sources are provided:

``YOLODetector``
    Wraps an Ultralytics YOLO model.  The detector used in Chapter 6 is a
    YOLOv11-small trained on the union of VisDrone, SARD and HERIDAL
    (14,783 labelled aerial images, one ``person`` class).  **Those weights are
    not distributed with this repository** -- see the README.  Point
    ``weights_path`` at your own checkpoint, or at a stock ``yolo11s.pt``, which
    also emits COCO class 0 = person.

``MetadataMeasurementProvider``
    Replays pre-computed detections from a JSONL file, one JSON object per
    frame.  This is the offline substitute that lets the pipeline run without
    the weights and without a GPU.

Both yield a :class:`Measurement` whose ``feet`` field is the *foot pixel*: the
mid-bottom of the bounding box, ``[(x1 + x2) / 2, y2]``.  The chapter states
this rule in prose rather than as a numbered equation; Section 6.2.2 of the
dissertation is explicit that it is a heuristic stand-in for the true
ground-contact point, offset from it by a few tens of pixels in practice.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


Pixel = Tuple[float, float]
BBox = Tuple[float, float, float, float]


@dataclass
class Measurement:
    frame_idx: int
    feet: Optional[Pixel]
    bbox: Optional[BBox]
    source: str
    score: Optional[float] = None


class MetadataMeasurementProvider:
    def __init__(self, metadata_path: Path):
        self.path = Path(metadata_path)
        self.entries: Dict[int, Dict] = {}
        self.timestamps: Dict[int, float] = {}
        if not self.path.exists():
            logger.warning("Metadata file %s does not exist.", self.path)
            return
        with self.path.open("r") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                frame_idx = int(entry.get("frame_number", len(self.entries)))
                self.entries[frame_idx] = entry
                ts = (
                    entry.get("client_receive_time_s")
                    or entry.get("server_capture_utc_s")
                    or entry.get("timestamp")
                    or entry.get("t")
                )
                if ts is not None:
                    self.timestamps[frame_idx] = float(ts)

    def __len__(self) -> int:
        return len(self.entries)

    def get_timestamp(self, frame_idx: int) -> Optional[float]:
        return self.timestamps.get(frame_idx)

    def get_measurement(self, frame_idx: int) -> Optional[Measurement]:
        entry = self.entries.get(frame_idx)
        if entry is None:
            return None
        bbox = extract_bbox(entry)
        feet = extract_feet(entry, bbox=bbox)
        if feet is None and bbox is None:
            return None
        return Measurement(
            frame_idx=frame_idx,
            feet=feet,
            bbox=bbox,
            source="metadata",
            score=None,
        )


class YOLODetector:
    def __init__(
        self,
        weights_path: Path,
        device: str = "cpu",
        conf: float = 0.25,
        top_cutoff_ratio: float = 0.0,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "ultralytics package is required for YOLO detection. "
                "Install it with `pip install ultralytics`."
            ) from exc

        self.model = YOLO(str(weights_path))
        self.device = device
        self.conf = conf
        self.top_cutoff_ratio = top_cutoff_ratio

    def detect(self, frame_bgr: np.ndarray, frame_idx: int) -> Optional[Measurement]:
        detections = self.detect_all(frame_bgr, frame_idx, max_detections=1)
        return detections[0] if detections else None

    def detect_all(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        max_detections: Optional[int] = None,
    ) -> List[Measurement]:
        frame_rgb = frame_bgr[..., ::-1].copy()
        results = self.model.predict(
            source=frame_rgb,
            device=self.device,
            verbose=False,
            conf=self.conf,
        )
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or boxes.xyxy is None or boxes.xyxy.shape[0] == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy() if boxes.cls is not None else np.zeros_like(conf)
        person_mask = (cls == 0).astype(bool)
        if self.top_cutoff_ratio and self.top_cutoff_ratio > 0.0:
            height = frame_bgr.shape[0]
            cutoff = height * float(self.top_cutoff_ratio)
            feet_y = xyxy[:, [1, 3]].max(axis=1)
            person_mask &= feet_y >= cutoff
        valid_indices = np.where(person_mask)[0]
        if valid_indices.size == 0:
            logger.debug(
                "Frame %d: discarded detections due to top cutoff or class filter.", frame_idx
            )
            return []
        sorted_idx = valid_indices[np.argsort(conf[valid_indices])[::-1]]
        if max_detections is not None:
            sorted_idx = sorted_idx[:max(1, int(max_detections))]
        measurements: List[Measurement] = []
        for idx in sorted_idx:
            bbox = tuple(map(float, xyxy[idx]))
            score = float(conf[idx])
            feet = bbox_bottom_center(bbox)
            measurements.append(
                Measurement(
                    frame_idx=frame_idx,
                    feet=feet,
                    bbox=bbox,
                    source="detector",
                    score=score,
                )
            )
        return measurements


def extract_feet(entry: Dict, bbox: Optional[BBox]) -> Optional[Pixel]:
    direct_keys = ("feet_uv", "foot_uv", "feet", "pixel")
    for key in direct_keys:
        if key in entry:
            values = entry[key]
            if isinstance(values, dict):
                values = list(values.values())
            if isinstance(values, (list, tuple)) and len(values) >= 2:
                return float(values[0]), float(values[1])
    measurement = entry.get("measurement") or entry.get("point")
    if isinstance(measurement, dict):
        maybe = extract_feet(measurement, bbox=bbox)
        if maybe is not None:
            return maybe
    detections = entry.get("detections") or entry.get("objects")
    if isinstance(detections, list):
        best = select_detection_with_bbox(detections)
        if best is not None:
            return bbox_bottom_center(best)
    if bbox is not None:
        return bbox_bottom_center(bbox)
    return None


def extract_bbox(entry: Dict) -> Optional[BBox]:
    for key in ("bbox", "bbox_xyxy", "bbox_xywh", "roi"):
        if key in entry:
            bbox = entry[key]
            parsed = parse_bbox(bbox)
            if parsed is not None:
                return parsed
    detections = entry.get("detections") or entry.get("objects")
    if isinstance(detections, list):
        best = select_detection_with_bbox(detections)
        if best is not None:
            return best
    return None


def select_detection_with_bbox(detections: Iterable[Dict]) -> Optional[BBox]:
    best_bbox: Optional[BBox] = None
    best_score = -np.inf
    for det in detections:
        cls_name = det.get("class") or det.get("label") or det.get("category")
        if cls_name not in (None, "person", 0, "0"):
            continue
        bbox = (
            parse_bbox(det.get("bbox"))
            or parse_bbox(det.get("bbox_xyxy"))
            or parse_bbox(det)
        )
        if bbox is None:
            continue
        score = float(det.get("score", det.get("confidence", 1.0)))
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        rank = score * max(area, 1.0)
        if rank > best_score:
            best_score = rank
            best_bbox = bbox
    return best_bbox


def parse_bbox(value) -> Optional[BBox]:
    if value is None:
        return None
    if isinstance(value, dict):
        if all(k in value for k in ("x1", "y1", "x2", "y2")):
            return (
                float(value["x1"]),
                float(value["y1"]),
                float(value["x2"]),
                float(value["y2"]),
            )
        if all(k in value for k in ("x", "y", "w", "h")):
            x1 = float(value["x"])
            y1 = float(value["y"])
            w = float(value["w"])
            h = float(value["h"])
            return (x1, y1, x1 + w, y1 + h)
        if all(k in value for k in ("left", "top", "width", "height")):
            x1 = float(value["left"])
            y1 = float(value["top"])
            w = float(value["width"])
            h = float(value["height"])
            return (x1, y1, x1 + w, y1 + h)
    if isinstance(value, (list, tuple)) and len(value) >= 4:
        return (
            float(value[0]),
            float(value[1]),
            float(value[2]),
            float(value[3]),
        )
    return None


def bbox_bottom_center(bbox: BBox) -> Pixel:
    """Foot pixel: horizontal midpoint of the box, lower edge (Section 6.2.2).

    The box centroid is deliberately *not* used: it floats with the target's
    apparent height and does not lie on the ground plane, so it cannot be lifted
    by the ray/plane intersection.
    """
    x1, y1, x2, y2 = bbox
    return (0.5 * (x1 + x2), max(y1, y2))
