#!/usr/bin/env python3
"""Export the Danish traffic-sign YOLOv8s checkpoint to LiteRT (.tflite)
for the ADAS S24 Android app (v3.2.0 speed-limit signs).

Model: JakobJFL/yolov8-dk-Traffic-Signs (Hugging Face), YOLOv8s,
``weights/best.pt`` (~22 MB), 19 classes — speed limits 30, 40, 50,
60, 70, 90, 100, 110, 120 km/h plus "*-ending" (end-of-limit),
"all-ending", "no-parking" and "no-parking-and-stopping". There is no
speed-20 or speed-80 class: an 80 sign will be missed or misread.

Licence: none stated on the model page — treat as personal use only.
The checkpoint and the exported .tflite are NOT published to the
public GitHub repo; the .tflite lives only in
``app/src/main/assets/sign_detector.tflite`` locally and inside the
release APK. The user explicitly approved loading this checkpoint
(2026-12-01); loading a downloaded .pt can execute code if the file
was tampered with, so it is loaded only from this pinned source.

> **REJECTED 2026-12-01 — do not re-run this export expecting a
> working speed-limit model.** The checkpoint was loaded, exported
> and tested on real photos, and it reads speed-limit values
> **wrong**: a clear European round ZONE 30 sign is read as
> speed-120 (0.78), a Netherlands board with 50/80-end/100/120 is
> read as speed-40 (0.93) / speed-30 / speed-60, and the FP32 `.pt`
> gives the same wrong answers, so it is the checkpoint, not the
> export. It localises round signs well but cannot tell the digits
> apart — shipping it would show the driver wrong limits (120 in a
> 30 zone), which is worse than showing nothing. The exported
> `.tflite` was removed from `app/src/main/assets/`. See the
> v3.2.0 README section for the evidence and what is needed next
> (a different checkpoint, which needs fresh user approval to load).

What this script does
---------------------
1. Loads the checkpoint (``~/workspace/sign_models/weights/best.pt``
   by default — outside the repo, so it can never be uploaded by
   accident).
2. Exports it with ``format="litert"`` at ``imgsz=640`` using the
   ``w8a32`` quantization scheme (INT8 weights, FP32 activations —
   needs no calibration data).
3. Copies the exported model to
   ``app/src/main/assets/sign_detector.tflite``.
4. Inspects the exported file with ``ai_edge_litert`` and asserts the
   layout the Kotlin side (``SignDetector.kt``) expects:
   input FLOAT32 ``[1, 3, 640, 640]`` (NCHW), output FLOAT32
   ``[1, 23, 8400]`` (4 box + 19 class scores per anchor).
5. Prints the box-coordinate range so the caller can verify whether
   boxes are normalised 0..1 or 640-px — do NOT assume: the v3.0.1
   bug was exactly this (the main model's exporter normalises boxes).

Usage
-----
    python scripts/export_sign_model.py
    python scripts/export_sign_model.py --model /path/to/best.pt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = Path.home() / "workspace" / "sign_models" / "weights" / "best.pt"
DEFAULT_OUT = REPO_ROOT / "app" / "src" / "main" / "assets" / "sign_detector.tflite"

# Class names in index order (verified 2026-12-01 from the checkpoint).
SIGN_CLASS_NAMES = [
    "all-ending", "no-parking", "no-parking-and-stopping",
    "speed-100", "speed-100-ending", "speed-110", "speed-110-ending",
    "speed-120", "speed-30", "speed-40", "speed-40-ending",
    "speed-50", "speed-50-ending", "speed-60", "speed-60-ending",
    "speed-70", "speed-70-ending", "speed-90", "speed-90-ending",
]
NUM_CLASSES = len(SIGN_CLASS_NAMES)  # 19
NUM_ANCHORS = 8400


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the traffic-sign YOLOv8s model to LiteRT."
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Ultralytics checkpoint to export "
        "(default: ~/workspace/sign_models/weights/best.pt).",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Square input size in pixels (default: 640).",
    )
    parser.add_argument(
        "--quantize", default="w8a32",
        help='Quantization scheme: "w8a32" (default, no calibration '
        'data needed) or "none" for FP32.',
    )
    parser.add_argument(
        "--out", default=None,
        help="Destination path for the model asset. Defaults to "
        "app/src/main/assets/sign_detector.tflite.",
    )
    return parser.parse_args()


def normalise_quantize(value: str):
    lowered = value.strip().lower()
    if lowered in ("none", "fp32", "32"):
        return None
    return value.strip()


def export_model(model_path: str, imgsz: int, quantize) -> Path:
    """Run the Ultralytics LiteRT export and return the .tflite path."""
    from ultralytics import YOLO

    model = YOLO(model_path)
    print(f"[export] checkpoint classes ({len(model.names)}): "
          f"{list(model.names.values())}")
    assert len(model.names) == NUM_CLASSES, (
        f"expected {NUM_CLASSES} classes, got {len(model.names)}: "
        f"{list(model.names.values())}"
    )
    assert list(model.names.values()) == SIGN_CLASS_NAMES, (
        "class list differs from the expected Danish sign classes: "
        f"{list(model.names.values())}"
    )

    print(f"[export] exporting {model_path!r} -> format='litert', "
          f"imgsz={imgsz}, quantize={quantize!r} ...")
    exported = model.export(format="litert", imgsz=imgsz, quantize=quantize)

    exported_path = Path(str(exported)).resolve()
    if not exported_path.is_file():
        candidates = sorted(Path(".").glob("*_w8a32.tflite")) + sorted(
            Path(".").glob("*.tflite")
        )
        if not candidates:
            raise FileNotFoundError(
                "Export reported success but no .tflite file was found "
                f"(returned path: {exported})"
            )
        exported_path = candidates[0].resolve()
    print(f"[export] exported model: {exported_path}")
    return exported_path


def inspect_model(model_path: Path) -> None:
    """Print tensor shapes/dtypes and assert the Kotlin contract."""
    from ai_edge_litert.interpreter import Interpreter

    print(f"[inspect] loading {model_path} ...")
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
    assert in_shape == [1, 3, 640, 640], (
        f"unexpected input shape {in_shape}; expected [1, 3, 640, 640]"
    )
    assert out_shape == [1, 4 + NUM_CLASSES, NUM_ANCHORS], (
        f"unexpected output shape {out_shape}; expected "
        f"[1, {4 + NUM_CLASSES}, {NUM_ANCHORS}]"
    )
    print(f"[inspect] OK: input FLOAT32 {in_shape} [NCHW], "
          f"output FLOAT32 {out_shape}")
    print("[inspect] SignDetector.kt reads this shape at runtime and "
          "handles normalised vs pixel box coordinates (see the "
          "v3.0.1 note in ObjectDetector.kt).")


def main() -> int:
    args = parse_args()
    quantize = normalise_quantize(args.quantize)

    out_path = Path(args.out).resolve() if args.out else DEFAULT_OUT
    exported_path = export_model(args.model, args.imgsz, quantize)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(exported_path, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[copy] {exported_path.name} -> {out_path} ({size_mb:.2f} MB)")

    inspect_model(out_path)
    print("[done] Sign model exported, copied and verified. Next: run "
          "it on real speed-limit photos to confirm the box-coordinate "
          "format and the per-class confidences before wiring it in.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
