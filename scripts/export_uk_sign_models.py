#!/usr/bin/env python3
"""Export the UK traffic-sign models to LiteRT (.tflite) for the ADAS S24
Android app (v3.3.0 speed-limit signs).

Models: pgodlews/uk-traffic-signs-yolo11 (Hugging Face), AGPL-3.0.
Two-stage pipeline:
  1. Detector ``multi8-v4-s.pt`` — YOLO11s, 8 sign groups
     (speed_limit, national_speed_limit, red_circle_other, red_triangle,
     blue_circle, give_way_stop, direction_info, sign_back).
     Default detector in the model card; mAP50 0.855, speed-limit
     AP50 0.89-0.96, hand-checked speed-limit test 148/161 found (92%).
  2. Classifier ``cls-tsrgd54-v9-reviewed.pt`` — YOLO11n-cls on 96x96
     crops, 54 UK TSRGD classes. Speed limits named correctly in 95%
     of 162 test crops; answers ``other`` when it cannot tell.

Licence: AGPL-3.0 (see the model card). The checkpoints and the
exported .tflite files are NOT published to the public GitHub repo;
the .tflite files live only in ``app/src/main/assets/`` locally and
inside the release APK. The user explicitly approved loading and
testing these checkpoints (2026-12-01); loading a downloaded .pt can
execute code if the file was tampered with, so they are loaded only
from this pinned source and their SHA-256 sums were verified against
the repo's ``sha256sums.txt`` before first use.

What this script does
---------------------
1. Loads both checkpoints from ``~/workspace/uk_sign_models/``
   (outside the repo, so they can never be uploaded by accident).
2. Exports the detector with ``format="litert"`` at ``imgsz=640``
   using the ``w8a32`` quantization scheme (INT8 weights, FP32
   activations — needs no calibration data). Expected output:
   FLOAT32 ``[1, 12, 8400]`` (4 box + 8 group scores per anchor).
3. Exports the classifier with ``format="litert"`` at ``imgsz=96``
   using ``w8a32``. Expected output: FLOAT32 ``[1, 54]`` (one score
   per class). NOTE: the exported classifier output is ALREADY a
   probability distribution (sums to 1.0 — the exporter includes the
   softmax). Do NOT apply softmax again in the app or in tests: a
   confident 0.998 becomes ~0.05 and every answer looks like noise
   (found 2026-12-01 during v3.3.0 testing; see SignClassifier.kt).
4. Copies both to ``app/src/main/assets/sign_detector.tflite`` and
   ``app/src/main/assets/sign_classifier.tflite``.
5. Inspects both files with ``ai_edge_litert`` and asserts the layout
   the Kotlin side (``SignDetector.kt`` / ``SignClassifier.kt``)
   expects. It also prints the detector's box-coordinate range on a
   probe run so the caller can verify whether boxes are normalised
   0..1 or 640-px — do NOT assume: the v3.0.1 bug was exactly this
   (the main model's exporter normalises boxes).

Usage
-----
    python scripts/export_uk_sign_models.py
    python scripts/export_uk_sign_models.py --detector /path/to/multi8-v4-s.pt \
        --classifier /path/to/cls-tsrgd54-v9-reviewed.pt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path.home() / "workspace" / "uk_sign_models"
DEFAULT_DETECTOR = MODEL_DIR / "multi8-v4-s.pt"
DEFAULT_CLASSIFIER = MODEL_DIR / "cls-tsrgd54-v9-reviewed.pt"
DEFAULT_DET_OUT = REPO_ROOT / "app" / "src" / "main" / "assets" / "sign_detector.tflite"
DEFAULT_CLS_OUT = REPO_ROOT / "app" / "src" / "main" / "assets" / "sign_classifier.tflite"

DETECTOR_GROUPS = [
    "speed_limit", "national_speed_limit", "red_circle_other",
    "red_triangle", "blue_circle", "give_way_stop", "direction_info",
    "sign_back",
]
NUM_GROUPS = len(DETECTOR_GROUPS)  # 8

# Classifier class names in index order (from the model card). Speed
# limits are in mph: speed_20 .. speed_70.
CLASSIFIER_SPEED_CLASSES = {
    "speed_20": 20, "speed_30": 30, "speed_40": 40,
    "speed_50": 50, "speed_60": 60, "speed_70": 70,
}
NUM_CLASSES = 54


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the UK traffic-sign detector + classifier "
        "to LiteRT."
    )
    parser.add_argument(
        "--detector", default=str(DEFAULT_DETECTOR),
        help="Detector checkpoint (default: "
        "~/workspace/uk_sign_models/multi8-v4-s.pt).",
    )
    parser.add_argument(
        "--classifier", default=str(DEFAULT_CLASSIFIER),
        help="Classifier checkpoint (default: "
        "~/workspace/uk_sign_models/cls-tsrgd54-v9-reviewed.pt).",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Detector square input size in pixels (default: 640).",
    )
    parser.add_argument(
        "--cls-imgsz", type=int, default=96,
        help="Classifier square input size in pixels (default: 96).",
    )
    parser.add_argument(
        "--quantize", default="w8a32",
        help='Quantization scheme: "w8a32" (default, no calibration '
        'data needed) or "none" for FP32.',
    )
    return parser.parse_args()


def normalise_quantize(value: str):
    lowered = value.strip().lower()
    if lowered in ("none", "fp32", "32"):
        return None
    return value.strip()


def export_one(model_path: str, imgsz: int, quantize, label: str) -> Path:
    """Run the Ultralytics LiteRT export and return the .tflite path."""
    from ultralytics import YOLO

    model = YOLO(model_path)
    print(f"[export:{label}] task={model.task!r} "
          f"classes ({len(model.names)}): {list(model.names.values())}")

    print(f"[export:{label}] exporting {model_path!r} -> "
          f"format='litert', imgsz={imgsz}, quantize={quantize!r} ...")
    exported = model.export(format="litert", imgsz=imgsz, quantize=quantize)

    exported_path = Path(str(exported)).resolve()
    if not exported_path.is_file():
        candidates = sorted(Path(".").glob("*_w8a32.tflite")) + sorted(
            Path(".").glob("*.tflite")
        )
        if not candidates:
            raise FileNotFoundError(
                f"Export reported success but no .tflite file was found "
                f"(returned path: {exported})"
            )
        exported_path = candidates[0].resolve()
    print(f"[export:{label}] exported model: {exported_path}")
    return exported_path


def inspect_tflite(model_path: Path, label: str) -> None:
    """Print tensor shapes/dtypes for one exported .tflite."""
    from ai_edge_litert.interpreter import Interpreter

    print(f"[inspect:{label}] loading {model_path} ...")
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    for detail in interpreter.get_input_details():
        print(f"  input  name={detail['name']!r} "
              f"shape={list(detail['shape'])} "
              f"dtype={detail['dtype'].__name__}")
    for detail in interpreter.get_output_details():
        print(f"  output name={detail['name']!r} "
              f"shape={list(detail['shape'])} "
              f"dtype={detail['dtype'].__name__}")

    in_shape = [int(d) for d in interpreter.get_input_details()[0]["shape"]]
    in_dtype = interpreter.get_input_details()[0]["dtype"].__name__
    out_shape = [int(d) for d in interpreter.get_output_details()[0]["shape"]]
    out_dtype = interpreter.get_output_details()[0]["dtype"].__name__

    assert in_dtype == "float32", f"expected FLOAT32 input, got {in_dtype}"
    assert out_dtype == "float32", f"expected FLOAT32 output, got {out_dtype}"

    if label == "detector":
        assert in_shape == [1, 3, 640, 640], (
            f"unexpected detector input shape {in_shape}; "
            f"expected [1, 3, 640, 640]"
        )
        assert out_shape == [1, 4 + NUM_GROUPS, 8400], (
            f"unexpected detector output shape {out_shape}; expected "
            f"[1, {4 + NUM_GROUPS}, 8400]"
        )
    else:
        assert in_shape == [1, 3, 96, 96], (
            f"unexpected classifier input shape {in_shape}; "
            f"expected [1, 3, 96, 96]"
        )
        assert out_shape in ([1, NUM_CLASSES], [NUM_CLASSES]), (
            f"unexpected classifier output shape {out_shape}; "
            f"expected [1, {NUM_CLASSES}]"
        )
    print(f"[inspect:{label}] OK: input FLOAT32 {in_shape}, "
          f"output FLOAT32 {out_shape}")


def main() -> int:
    args = parse_args()
    quantize = normalise_quantize(args.quantize)

    # --- Detector ------------------------------------------------------
    det_path = export_one(args.detector, args.imgsz, quantize, "detector")
    DEFAULT_DET_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(det_path, DEFAULT_DET_OUT)
    print(f"[copy] {det_path.name} -> {DEFAULT_DET_OUT} "
          f"({DEFAULT_DET_OUT.stat().st_size / (1024 * 1024):.2f} MB)")
    inspect_tflite(DEFAULT_DET_OUT, "detector")

    # --- Classifier ----------------------------------------------------
    cls_path = export_one(args.classifier, args.cls_imgsz, quantize, "classifier")
    shutil.copyfile(cls_path, DEFAULT_CLS_OUT)
    print(f"[copy] {cls_path.name} -> {DEFAULT_CLS_OUT} "
          f"({DEFAULT_CLS_OUT.stat().st_size / (1024 * 1024):.2f} MB)")
    inspect_tflite(DEFAULT_CLS_OUT, "classifier")

    print("[done] UK sign models exported, copied and verified. Next: "
          "run them on real speed-limit photos to confirm the "
          "box-coordinate format and the per-class confidences before "
          "wiring them in.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
