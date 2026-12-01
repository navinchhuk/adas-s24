#!/usr/bin/env python3
"""Test the exported UK sign models (.tflite) on real speed-limit photos.

Mirrors the app pipeline exactly:
  1. Letterbox the photo to 640x640 (114-grey pad), 0..1 floats, NCHW.
  2. Run sign_detector.tflite ([1, 12, 8400]: 4 box + 8 group scores).
     Parse like ObjectDetector.kt: best group per anchor, per-group
     confidence threshold, per-group NMS IoU 0.45. Box coordinates are
     checked for the normalised-vs-pixel format (prints the max box
     value) — do NOT assume.
  3. For each detected sign in the speed_limit / national_speed_limit /
     red_circle_other groups: crop the sign face from the ORIGINAL
     photo using the model card's rule (top square if the box is tall,
     15% padding), resize to 96x96, run sign_classifier.tflite
     ([1, 54]), softmax the logits, and report the top classes
     restricted to the speed-limit classes + "other" (per the model
     card's guidance).

Usage:
    python test_uk_sign_models.py photo1.jpg photo2.jpg ...
    python test_uk_sign_models.py --dir photos/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS = REPO_ROOT / "app" / "src" / "main" / "assets"
DET_PATH = ASSETS / "sign_detector.tflite"
CLS_PATH = ASSETS / "sign_classifier.tflite"

INPUT_SIZE = 640
CLS_SIZE = 96
LETTERBOX_GRAY = 114

DETECTOR_GROUPS = [
    "speed_limit", "national_speed_limit", "red_circle_other",
    "red_triangle", "blue_circle", "give_way_stop", "direction_info",
    "sign_back",
]

# Classifier class names in index order (from the model card).
# Speed limits are UK mph values: the number on the sign.
CLASSIFIER_NAMES = [
    "ahead_only", "bus_cycle_lane", "clearway_no_stopping",
    "cycles_only", "give_priority_oncoming", "give_way",
    "keep_left", "keep_right", "mini_roundabout",
    "national_speed_limit", "no_entry", "no_left_turn",
    "no_pavement_parking", "no_right_turn", "no_u_turn", "other",
    "pass_either_side", "prohibitory_other",
    "segregated_cycle_ped", "shared_cycle_ped", "speed_20",
    "speed_30", "speed_40", "speed_50", "speed_60", "speed_70",
    "stop", "turn_left", "turn_right", "warning_animals",
    "warning_bend_left", "warning_bend_right", "warning_chevron",
    "warning_children", "warning_crossroads", "warning_cyclists",
    "warning_double_bend", "warning_elderly", "warning_hump",
    "warning_low_bridge", "warning_merge", "warning_narrows",
    "warning_other_danger", "warning_pedestrians",
    "warning_roadworks", "warning_roundabout", "warning_side_road",
    "warning_signals", "warning_slippery", "warning_steep_hill",
    "warning_two_way", "warning_zebra", "weight_limit_7_5t",
    "width_height_limit",
]
SPEED_CLASSES = {"speed_20", "speed_30", "speed_40",
                 "speed_50", "speed_60", "speed_70"}
OTHER_INDEX = CLASSIFIER_NAMES.index("other")

DET_CONF = 0.35  # model card's operating point for the detector
NMS_IOU = 0.45


def letterbox(img: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Resize to 640x640 with 114-grey padding. Returns (img, scale,
    pad_x, pad_y)."""
    h, w = img.shape[:2]
    scale = min(INPUT_SIZE / w, INPUT_SIZE / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    pad_x = (INPUT_SIZE - new_w) / 2.0
    pad_y = (INPUT_SIZE - new_h) / 2.0
    import cv2
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), LETTERBOX_GRAY,
                     dtype=np.uint8)
    canvas[int(pad_y):int(pad_y) + new_h, int(pad_x):int(pad_x) + new_w] = resized
    return canvas, scale, pad_x, pad_y


def to_nchw(img: np.ndarray) -> np.ndarray:
    """HWC uint8 -> NCHW float32 0..1, batch 1."""
    f = img.astype(np.float32) / 255.0
    return np.transpose(f, (2, 0, 1))[None, :, :, :]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


def run_detector(interp, img_nchw: np.ndarray) -> list[dict]:
    """Run the detector .tflite and return parsed detections."""
    from ai_edge_litert.interpreter import Interpreter  # noqa: F401 (typing)
    interp.set_tensor(interp.get_input_details()[0]["index"], img_nchw)
    interp.invoke()
    out = interp.get_tensor(interp.get_output_details()[0]["index"])[0]
    # out: [12, 8400] — rows 0..3 boxes, rows 4..11 group scores.
    rows = out
    max_box = float(np.max(np.abs(rows[:4])))
    print(f"    [det] max |box value| = {max_box:.3f} "
          f"({'NORMALISED 0..1' if max_box <= 1.5 else 'PIXEL coords'})")
    cands: list[dict] = []
    for i in range(rows.shape[1]):
        scores = rows[4:, i]
        g = int(np.argmax(scores))
        conf = float(scores[g])
        if conf < DET_CONF:
            continue
        cx, cy, w, h = (float(rows[0][i]), float(rows[1][i]),
                        float(rows[2][i]), float(rows[3][i]))
        # Convert normalised boxes to 640-px letterbox space.
        if max_box <= 1.5:
            cx, cy, w, h = cx * 640, cy * 640, w * 640, h * 640
        cands.append({"group": g, "conf": conf,
                      "x1": cx - w / 2, "y1": cy - h / 2,
                      "x2": cx + w / 2, "y2": cy + h / 2})
    # Per-group NMS.
    kept: list[dict] = []
    for g in range(8):
        group_cands = sorted(
            [c for c in cands if c["group"] == g],
            key=lambda c: -c["conf"])
        suppressed = [False] * len(group_cands)
        for i, a in enumerate(group_cands):
            if suppressed[i]:
                continue
            kept.append(a)
            for j in range(i + 1, len(group_cands)):
                if suppressed[j]:
                    continue
                b = group_cands[j]
                ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
                ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
                iw, ih = ix2 - ix1, iy2 - iy1
                if iw <= 0 or ih <= 0:
                    continue
                inter = iw * ih
                area_a = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])
                area_b = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
                if inter / (area_a + area_b - inter) > NMS_IOU:
                    suppressed[j] = True
    return kept


def classify_crop(interp, crop_bgr: np.ndarray) -> list[tuple[str, float]]:
    """Run the classifier .tflite on a BGR crop; return the ranking as
    (class_name, prob) pairs, best first.

    NOTE: the exported .tflite output is ALREADY a probability
    distribution (sums to 1.0 — the exporter includes the softmax).
    Do NOT apply softmax again: doing so compresses a confident
    0.998 into ~0.05 and makes every answer look like noise
    (found 2026-12-01 during v3.3.0 testing).
    """
    import cv2
    resized = cv2.resize(crop_bgr, (CLS_SIZE, CLS_SIZE),
                         interpolation=cv2.INTER_LINEAR)
    inp = to_nchw(resized)
    interp.set_tensor(interp.get_input_details()[0]["index"], inp)
    interp.invoke()
    probs = interp.get_tensor(interp.get_output_details()[0]["index"])[0]
    probs = np.asarray(probs, dtype=np.float64)
    order = np.argsort(-probs)
    return [(CLASSIFIER_NAMES[int(i)], float(probs[int(i)])) for i in order]


def crop_face(img: np.ndarray, det: dict, scale: float,
              pad_x: float, pad_y: float) -> np.ndarray:
    """Map a letterbox-space box back to the original photo and crop
    the sign face using the model card's rule (top square for tall
    boxes, 15% padding)."""
    h, w = img.shape[:2]
    x0 = max(0, int(round((det["x1"] - pad_x) / scale)))
    y0 = max(0, int(round((det["y1"] - pad_y) / scale)))
    x1 = min(w, int(round((det["x2"] - pad_x) / scale)))
    y1 = min(h, int(round((det["y2"] - pad_y) / scale)))
    bw, bh = x1 - x0, y1 - y0
    # Tall box = sign with a plate under it: keep the top square.
    y1_face = min(h, y0 + bw) if (bw > 0 and bh > 1.25 * bw) else y1
    pad = int(round(0.15 * max(bw, y1_face - y0)))
    x0c = max(0, x0 - pad)
    y0c = max(0, y0 - pad)
    x1c = min(w, x1 + pad)
    y1c = min(h, y1_face + pad)
    return img[y0c:y1c, x0c:x1c]


def test_photo(path: Path, det_interp, cls_interp) -> None:
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        print(f"  !! could not read {path}")
        return
    print(f"\n=== {path.name} ({img.shape[1]}x{img.shape[0]}) ===")
    letterboxed, scale, pad_x, pad_y = letterbox(img)
    dets = run_detector(det_interp, to_nchw(letterboxed))
    if not dets:
        print("    [det] no sign groups detected")
        return
    for d in dets:
        gname = DETECTOR_GROUPS[d["group"]]
        print(f"    [det] {gname} conf={d['conf']:.2f} "
              f"box=({d['x1']:.0f},{d['y1']:.0f})-({d['x2']:.0f},{d['y2']:.0f}) "
              f"[letterbox px]")
        if d["group"] in (0, 1, 2):  # speed_limit, national, red_circle_other
            crop = crop_face(img, d, scale, pad_x, pad_y)
            if crop.size == 0:
                print("    [cls] empty crop, skipping")
                continue
            ranking = classify_crop(cls_interp, crop)
            top = ranking[0]
            # Restricted view: speed classes + other (model card guidance).
            restricted = [r for r in ranking
                          if r[0] in SPEED_CLASSES or r[0] == "other"]
            verdict = (
                f"ACCEPTED {restricted[0][0]}"
                if restricted and restricted[0][0] in SPEED_CLASSES
                and restricted[0][1] >= 0.70 else "rejected (no limit)")
            print(f"    [cls] top overall: {top[0]} {top[1]:.2f} | "
                  f"restricted (speed+other): "
                  + ", ".join(f"{n} {p:.2f}" for n, p in restricted[:3])
                  + f" -> {verdict}")
        else:
            print("    [cls] group not classified (not a speed-limit group)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Test the UK sign .tflite models on photos.")
    parser.add_argument("photos", nargs="+", help="Photo files to test.")
    args = parser.parse_args()

    from ai_edge_litert.interpreter import Interpreter
    det_interp = Interpreter(model_path=str(DET_PATH))
    det_interp.allocate_tensors()
    cls_interp = Interpreter(model_path=str(CLS_PATH))
    cls_interp.allocate_tensors()
    print(f"[setup] detector: {DET_PATH} "
          f"({DET_PATH.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"[setup] classifier: {CLS_PATH} "
          f"({CLS_PATH.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"[setup] detector conf threshold: {DET_CONF}")

    for photo in args.photos:
        test_photo(Path(photo), det_interp, cls_interp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
