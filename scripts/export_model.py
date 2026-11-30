#!/usr/bin/env python3
"""Export YOLO11n to LiteRT (.tflite) for the ADAS S24 Android app.

Phase 1 of the ADAS S24 build.

What this script does
---------------------
1. Loads the Ultralytics YOLO11n checkpoint (``yolo11n.pt`` — downloaded
   automatically on first run if it is not present).
2. Exports it with ``format="litert"`` at ``imgsz=640`` using the
   ``w8a32`` quantization scheme: INT8 weights, FP32 activations. This
   scheme needs **no calibration data**, so no ``coco128.yaml`` is required
   for it (the ``data`` argument is only passed when a static-INT8 scheme
   is selected; see ``--quantize``).
3. Copies the exported model to ``app/src/main/assets/adas_detector.tflite``.
4. Inspects the exported file with ``ai_edge_litert`` and prints the exact
   input/output tensor shapes, data types, and quantization parameters,
   then asserts the layout the Kotlin side expects.

Verified tensor contract (Ultralytics >= 8.4.83, litert-torch exporter)
-----------------------------------------------------------------------
* Input:  FLOAT32, shape ``[1, 3, 640, 640]`` — channels-first (NCHW).
  The legacy onnx2tf-based TFLite export used NHWC ``[1, 640, 640, 3]``;
  the current litert-torch exporter traces PyTorch directly and emits
  NCHW. ``ObjectDetector.kt`` reads the input tensor shape at runtime and
  handles both layouts, defaulting to NCHW.
* Output: FLOAT32, shape ``[1, 84, 8400]`` — raw predictions (4 box
  values + 80 COCO class scores per anchor, 8400 anchors), no embedded
  NMS. The Kotlin side runs its own NMS (IoU 0.45, confidence 0.25).

Usage
-----
    pip install -r scripts/requirements.txt
    python scripts/export_model.py

    # Static INT8 instead (needs calibration data):
    python scripts/export_model.py --quantize 8 --data coco128.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Quantization schemes accepted by Ultralytics' LiteRT exporter.
#   "w8a32" : INT8 weights + FP32 activations (dynamic/weight-only INT8).
#             Needs NO calibration data. This is the project default.
#   "8"     : static INT8 (INT8 weights + INT8 activations).
#             NEEDS calibration data (``--data coco128.yaml``).
#   "w8a16" : static INT8 weights + INT16 activations.
#             NEEDS calibration data.
#   None    : FP32, no quantization.
STATIC_QUANTIZE_SCHEMES = ("8", 8, "w8a16")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export YOLO11n to LiteRT (.tflite) for the ADAS S24 app."
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Ultralytics checkpoint to export (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Square input size in pixels (default: 640).",
    )
    parser.add_argument(
        "--quantize",
        default="w8a32",
        help='Quantization scheme: "w8a32" (default), "8" (static INT8), '
        '"w8a16", or "none" for FP32.',
    )
    parser.add_argument(
        "--data",
        default="coco128.yaml",
        help="Calibration dataset YAML. Only used for static INT8 "
        "schemes (quantize=8 / w8a16). Ignored for w8a32.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Destination path for the model asset. Defaults to "
        "app/src/main/assets/adas_detector.tflite relative to the "
        "repository root.",
    )
    return parser.parse_args()


def normalise_quantize(value: str) -> str | int | None:
    """Map the CLI string to the value Ultralytics' exporter expects."""
    lowered = value.strip().lower()
    if lowered in ("none", "fp32", "32"):
        return None
    if lowered in ("8", "int8"):
        return 8
    return value.strip()


def export_model(model_name: str, imgsz: int, quantize, data: str) -> Path:
    """Run the Ultralytics LiteRT export and return the .tflite path."""
    from ultralytics import YOLO

    model = YOLO(model_name)

    export_kwargs: dict = {
        "format": "litert",
        "imgsz": imgsz,
        "quantize": quantize,
    }
    if quantize in STATIC_QUANTIZE_SCHEMES:
        # Static quantization needs representative calibration data.
        export_kwargs["data"] = data
        print(f"[export] static quantization selected; using data={data!r}")
    else:
        print("[export] w8a32/FP32 selected; no calibration data needed")

    print(f"[export] exporting {model_name!r} -> format='litert', "
          f"imgsz={imgsz}, quantize={quantize!r} ...")
    exported = model.export(**export_kwargs)

    exported_path = Path(str(exported)).resolve()
    if not exported_path.is_file():
        # Ultralytics returns the path as a string; fall back to a glob
        # next to the checkpoint in case the return value is a directory.
        candidates = sorted(Path(".").glob("yolo11n*.tflite"))
        if not candidates:
            raise FileNotFoundError(
                f"Export reported success but no .tflite file was found "
                f"(returned path: {exported})"
            )
        exported_path = candidates[0].resolve()
    print(f"[export] exported model: {exported_path}")
    return exported_path


def inspect_model(model_path: Path) -> None:
    """Print exact input/output tensor shapes, dtypes and quant params.

    Uses the LiteRT Python runtime (``ai_edge_litert``) — the same runtime
    family the Android app uses — and asserts the contract the Kotlin
    ObjectDetector relies on.
    """
    from ai_edge_litert.interpreter import Interpreter

    print(f"[inspect] loading {model_path} ...")
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    print("[inspect] ---- INPUT TENSORS ----")
    for detail in interpreter.get_input_details():
        quant = detail.get("quantization_parameters", {})
        print(
            f"  name={detail['name']!r} shape={list(detail['shape'])} "
            f"dtype={detail['dtype'].__name__} "
            f"quantization: scales={quant.get('scales')} "
            f"zero_points={quant.get('zero_points')} "
            f"quantized_dimension={quant.get('quantized_dimension')}"
        )

    print("[inspect] ---- OUTPUT TENSORS ----")
    for detail in interpreter.get_output_details():
        quant = detail.get("quantization_parameters", {})
        print(
            f"  name={detail['name']!r} shape={list(detail['shape'])} "
            f"dtype={detail['dtype'].__name__} "
            f"quantization: scales={quant.get('scales')} "
            f"zero_points={quant.get('zero_points')} "
            f"quantized_dimension={quant.get('quantized_dimension')}"
        )

    # ---- Contract assertions (fail loudly if the export disagrees) ----
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    assert len(input_details) == 1, (
        f"expected exactly 1 input tensor, got {len(input_details)}"
    )
    assert len(output_details) == 1, (
        f"expected exactly 1 output tensor, got {len(output_details)}"
    )

    in_shape = [int(d) for d in input_details[0]["shape"]]
    in_dtype = input_details[0]["dtype"].__name__
    out_shape = [int(d) for d in output_details[0]["shape"]]
    out_dtype = output_details[0]["dtype"].__name__

    # w8a32 / FP32 exports keep FLOAT32 activations end to end.
    assert in_dtype == "float32", (
        f"expected FLOAT32 input, got {in_dtype}. If you exported static "
        f"INT8, the Kotlin side must be updated to feed UINT8 input."
    )
    assert out_dtype == "float32", (
        f"expected FLOAT32 output, got {out_dtype}"
    )
    assert out_shape == [1, 84, 8400], (
        f"expected output shape [1, 84, 8400], got {out_shape}. "
        f"Kotlin NMS in ObjectDetector.kt assumes 84 rows (4 box + 80 "
        f"class scores) x 8400 anchors."
    )

    if in_shape == [1, 3, 640, 640]:
        layout = "NCHW (channels-first) — current litert-torch exporter"
    elif in_shape == [1, 640, 640, 3]:
        layout = "NHWC (channels-last) — legacy onnx2tf exporter"
    else:
        raise AssertionError(
            f"unexpected input shape {in_shape}; expected [1, 3, 640, 640] "
            f"(NCHW) or [1, 640, 640, 3] (NHWC) at imgsz=640"
        )

    print(f"[inspect] OK: input FLOAT32 {in_shape} [{layout}], "
          f"output FLOAT32 {out_shape}")
    print("[inspect] Kotlin ObjectDetector reads this shape at runtime "
          "and fills the input buffer in the matching layout.")


def main() -> int:
    args = parse_args()
    quantize = normalise_quantize(args.quantize)

    repo_root = Path(__file__).resolve().parent.parent
    default_out = repo_root / "app" / "src" / "main" / "assets" / "adas_detector.tflite"
    out_path = Path(args.out).resolve() if args.out else default_out

    exported_path = export_model(args.model, args.imgsz, quantize, args.data)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(exported_path, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[copy] {exported_path.name} -> {out_path} ({size_mb:.2f} MB)")

    inspect_model(out_path)
    print("[done] Model exported, copied and verified. "
          "Build the app with: ./gradlew assembleDebug")
    return 0


if __name__ == "__main__":
    sys.exit(main())
