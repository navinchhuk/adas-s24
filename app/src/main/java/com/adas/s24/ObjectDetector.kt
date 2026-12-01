package com.adas.s24

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.RectF
import android.os.SystemClock
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * YOLO11n object detector running on LiteRT.
 *
 * ## Runtime (verified 2026-11-30)
 * LiteRT **1.4.2** is pinned because it is the last line that ships the
 * `Interpreter` + `GpuDelegate` API on Android. LiteRT 2.x (latest 2.4.1)
 * made `Interpreter` CPU-only and moved GPU acceleration to the
 * `CompiledModel` API (`Accelerator.GPU`). The 1.4.2 AARs still expose the
 * Java API under the legacy `org.tensorflow.lite` package — verified by
 * inspecting the downloaded AARs — so the imports below are
 * `org.tensorflow.lite.Interpreter` and `org.tensorflow.lite.gpu.GpuDelegate`,
 * even though the Gradle coordinates are `com.google.ai.edge.litert`.
 *
 * ## Tensor contract (verified against Ultralytics docs)
 * The Ultralytics LiteRT exporter (>= 8.4.83, litert-torch) traces PyTorch
 * directly and emits:
 *  - Input:  FLOAT32, shape `[1, 3, 640, 640]` (NCHW, channels-first),
 *    values normalised to 0..1. (The legacy onnx2tf exporter emitted NHWC
 *    `[1, 640, 640, 3]`; this class reads the input tensor shape at runtime
 *    and fills the buffer in whichever layout the model actually has.)
 *  - Output: FLOAT32, shape `[1, 84, 8400]` — raw predictions, no embedded
 *    NMS: rows 0..3 are (cx, cy, w, h), rows 4..83 are the 80 COCO class
 *    scores, one column per anchor.
 *    **Box coordinates are NORMALISED to 0..1, not 640-px values.**
 *    Verified 2026-12-01 against the shipped model: cx spans
 *    0.005..0.996 while the FP32 `.pt` weights emit 0..640 — the
 *    litert-torch exporter normalises the boxes. [parseAndNms] scales
 *    them to 640-px letterbox space (tolerating a future re-export that
 *    emits pixels). The original code read them as pixels, so every
 *    rect collapsed to under 4 px and the small-box filter dropped
 *    every detection — signs, cars, everything (v3.0.1 fix).
 * `scripts/export_model.py` prints and asserts this exact layout.
 *
 * ## Pre-processing
 * Letterbox resize to 640x640 with 114-grey padding (YOLO convention).
 * The letterbox scale/pad are tracked so boxes map back to camera pixels.
 *
 * ## Post-processing
 * Confidence >= 0.25 (0.18 for traffic lights, class 9 — v3.2.0:
 * realistic driving-distance lights score 0.20–0.24 while streets
 * with no lights score nothing above 0.10), IoU 0.45 NMS (per class),
 * road classes only:
 * person (0), bicycle (1), car (2), motorcycle (3), bus (5), truck (7),
 * traffic light (9), stop sign (11). v2.0.0 added classes 9 and 11 — no
 * model re-export was needed, both are already in the [1, 84, 8400]
 * output; only the class filter, labels and box colours changed.
 */
class ObjectDetector(context: Context, modelAssetPath: String = MODEL_ASSET) {

    companion object {
        private const val TAG = "ObjectDetector"
        const val MODEL_ASSET = "adas_detector.tflite"
        const val INPUT_SIZE = 640
        const val NUM_CLASSES = 80
        const val NUM_ANCHORS = 8400
        const val CONFIDENCE_THRESHOLD = 0.25f
        const val IOU_THRESHOLD = 0.45f
        const val LETTERBOX_GRAY = 114

        /**
         * Traffic lights are small and far away by the time they
         * matter: realistic driving-distance lights score 0.20–0.24
         * on the shipped .tflite (v3.2.0 test — close lights score
         * 0.84–0.91), just under the 0.25 default, while streets with
         * no lights at all score nothing above 0.10. Class 9
         * therefore gets its own lower threshold; everything else
         * keeps 0.25. See the v3.2.0 README section for the numbers.
         */
        const val TRAFFIC_LIGHT_CONFIDENCE_THRESHOLD = 0.18f

        /** Per-class confidence threshold: traffic lights (9) are
         * small and distant, so they get a lower bar than the rest. */
        fun confidenceThresholdFor(classId: Int): Float =
            if (classId == 9) TRAFFIC_LIGHT_CONFIDENCE_THRESHOLD
            else CONFIDENCE_THRESHOLD

        /** Road classes only — everything else the model sees is ignored. */
        val ROAD_CLASSES = setOf(0, 1, 2, 3, 5, 7, 9, 11)

        /** Display labels for road classes (title case, for the HUD tags). */
        val DISPLAY_LABELS = mapOf(
            0 to "Person",
            1 to "Bicycle",
            2 to "Car",
            3 to "Motorcycle",
            5 to "Bus",
            7 to "Truck",
            9 to "Traffic light",
            11 to "Stop sign"
        )

        /**
         * Per-class HUD box colours (ARGB). These mirror the palette in
         * res/values/colors.xml; this map is the single source of truth
         * for detection colours, the XML file covers HUD chrome.
         * v3.0.0: muted (desaturated) so the boxes sit quietly on the
         * Tesla-style dark theme instead of shouting in full saturation.
         */
        val CLASS_COLORS = mapOf(
            0 to Color.rgb(217, 154, 91),   // person: muted orange
            1 to Color.rgb(95, 168, 160),   // bicycle: muted teal
            2 to Color.rgb(122, 155, 214),  // car: muted steel blue
            3 to Color.rgb(127, 169, 122),  // motorcycle: muted green
            5 to Color.rgb(155, 126, 189),  // bus: muted purple
            7 to Color.rgb(138, 123, 184),  // truck: muted deep purple
            9 to Color.rgb(217, 164, 65),   // traffic light: muted amber
            11 to Color.rgb(217, 93, 93)    // stop sign: muted red
        )

        /** Human-readable HUD label for a COCO class id. */
        fun displayLabelFor(classId: Int): String =
            DISPLAY_LABELS[classId] ?: COCO_LABELS.getOrNull(classId) ?: "object"

        /** HUD box colour for a COCO class id. */
        fun colorFor(classId: Int): Int =
            CLASS_COLORS[classId] ?: Color.rgb(76, 175, 80)

        val COCO_LABELS = arrayOf(
            "person", "bicycle", "car", "motorcycle", "airplane", "bus",
            "train", "truck", "boat", "traffic light", "fire hydrant",
            "stop sign", "parking meter", "bench", "bird", "cat", "dog",
            "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
            "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat",
            "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
            "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
            "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
            "mouse", "remote", "keyboard", "cell phone", "microwave",
            "oven", "toaster", "sink", "refrigerator", "book", "clock",
            "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
        )
    }

    /** One detection, in source-image pixel coordinates. */
    data class Detection(
        val classId: Int,
        val label: String,
        val confidence: Float,
        val rect: RectF,
        /** Filled in by [AdasSafetyEngine]; NaN until then. */
        var distanceMeters: Float = Float.NaN,
        /** Filled in by [AdasSafetyEngine]; +Inf until then. */
        var ttcSeconds: Float = Float.POSITIVE_INFINITY,
        /** Traffic-light state, filled in by [TrafficLightStateDetector]
         * for class 9; UNKNOWN for everything else and until classified. */
        var lightState: TrafficLightState = TrafficLightState.UNKNOWN
    )

    private enum class InputLayout { NCHW, NHWC }

    private data class LetterboxParams(val scale: Float, val padX: Float, val padY: Float)

    private val interpreter: Interpreter
    private val gpuDelegate: GpuDelegate?

    /** Human-readable backend for the HUD telemetry line. */
    val backendLabel: String

    private val inputLayout: InputLayout
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * 3 * INPUT_SIZE * INPUT_SIZE * 4)
            .apply { order(ByteOrder.nativeOrder()) }

    // Reused letterbox scratch objects (avoids a 640x640 alloc per frame).
    private val letterboxed: Bitmap =
        Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
    private val letterboxCanvas = Canvas(letterboxed)
    private val letterboxPixels = IntArray(INPUT_SIZE * INPUT_SIZE)

    init {
        val modelBuffer = loadModelFile(context, modelAssetPath)

        var delegate: GpuDelegate? = null
        var backend = "CPU 4-thread"
        val options = Interpreter.Options().apply {
            // Try the GPU delegate first; fall back to multi-thread CPU.
            try {
                val gpuOptions = GpuDelegate.Options()
                    .setPrecisionLossAllowed(true)
                    .setInferencePreference(
                        GpuDelegate.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED
                    )
                delegate = GpuDelegate(gpuOptions)
                addDelegate(delegate)
                backend = "GPU delegate"
                Log.i(TAG, "GPU delegate attached")
            } catch (e: Exception) {
                Log.w(TAG, "GPU delegate unavailable, using CPU: ${e.message}")
                delegate = null
                setNumThreads(4)
                setUseXNNPACK(true)
                backend = "CPU 4-thread"
            }
        }
        gpuDelegate = delegate
        backendLabel = backend

        interpreter = Interpreter(modelBuffer, options)

        // --- Verify the tensor contract at runtime -----------------------
        val inputTensor = interpreter.getInputTensor(0)
        val shape = inputTensor.shape()
        require(inputTensor.dataType() == DataType.FLOAT32) {
            "ObjectDetector expects a FLOAT32 input tensor, got " +
                "${inputTensor.dataType()} (shape=${shape.contentToString()}). " +
                "Re-export with quantize=\"w8a32\" (see scripts/export_model.py)."
        }
        inputLayout = when {
            shape.contentEquals(intArrayOf(1, 3, INPUT_SIZE, INPUT_SIZE)) ->
                InputLayout.NCHW
            shape.contentEquals(intArrayOf(1, INPUT_SIZE, INPUT_SIZE, 3)) ->
                InputLayout.NHWC
            else -> throw IllegalStateException(
                "Unexpected model input shape ${shape.contentToString()}; " +
                    "expected [1, 3, 640, 640] (NCHW) or [1, 640, 640, 3] (NHWC)."
            )
        }
        val outputShape = interpreter.getOutputTensor(0).shape()
        require(outputShape.contentEquals(intArrayOf(1, 84, NUM_ANCHORS))) {
            "Unexpected model output shape ${outputShape.contentToString()}; " +
                "expected [1, 84, 8400]."
        }
        Log.i(
            TAG,
            "Model loaded: backend=$backendLabel, input layout=$inputLayout, " +
                "output=${outputShape.contentToString()}"
        )
    }

    /**
     * Runs detection on [src] (camera frame, any size) and returns the
     * road-class detections with boxes in [src] pixel coordinates, plus
     * the inference time in milliseconds.
     */
    fun detect(src: Bitmap): Pair<List<Detection>, Long> {
        val t0 = SystemClock.elapsedRealtime()
        val (scale, padX, padY) = letterbox(src)
        fillInputBuffer()
        val output = Array(1) { Array(84) { FloatArray(NUM_ANCHORS) } }
        interpreter.run(inputBuffer, output)
        val inferenceMs = SystemClock.elapsedRealtime() - t0
        val detections = parseAndNms(output[0], scale, padX, padY, src.width, src.height)
        return detections to inferenceMs
    }

    /** Letterbox-resizes [src] into the reused 640x640 bitmap. */
    private fun letterbox(src: Bitmap): LetterboxParams {
        val scale = minOf(
            INPUT_SIZE / src.width.toFloat(),
            INPUT_SIZE / src.height.toFloat()
        )
        val newW = (src.width * scale).roundToInt()
        val newH = (src.height * scale).roundToInt()
        val padX = (INPUT_SIZE - newW) / 2f
        val padY = (INPUT_SIZE - newH) / 2f
        letterboxCanvas.drawColor(Color.rgb(LETTERBOX_GRAY, LETTERBOX_GRAY, LETTERBOX_GRAY))
        val matrix = Matrix().apply {
            setScale(scale, scale)
            postTranslate(padX, padY)
        }
        letterboxCanvas.drawBitmap(src, matrix, null)
        return LetterboxParams(scale, padX, padY)
    }

    /** Copies the letterboxed bitmap into the float input buffer (0..1). */
    private fun fillInputBuffer() {
        letterboxed.getPixels(letterboxPixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        inputBuffer.rewind()
        when (inputLayout) {
            InputLayout.NCHW -> {
                // Channel-major: all R, then all G, then all B.
                for (c in 0 until 3) {
                    for (pixel in letterboxPixels) {
                        val v = when (c) {
                            0 -> (pixel shr 16) and 0xFF
                            1 -> (pixel shr 8) and 0xFF
                            else -> pixel and 0xFF
                        }
                        inputBuffer.putFloat(v / 255f)
                    }
                }
            }
            InputLayout.NHWC -> {
                for (pixel in letterboxPixels) {
                    inputBuffer.putFloat(((pixel shr 16) and 0xFF) / 255f)
                    inputBuffer.putFloat(((pixel shr 8) and 0xFF) / 255f)
                    inputBuffer.putFloat((pixel and 0xFF) / 255f)
                }
            }
        }
        inputBuffer.rewind()
    }

    /**
     * Parses the raw [1, 84, 8400] output: rows 0..3 are (cx, cy, w, h)
     * NORMALISED to 0..1 (see the tensor-contract note above), rows 4..83
     * are class scores. Boxes are scaled to 640-px letterbox space, then
     * mapped back to source-image pixels via the letterbox inverse, then
     * per-class NMS is applied.
     */
    private fun parseAndNms(
        rows: Array<FloatArray>,
        scale: Float,
        padX: Float,
        padY: Float,
        srcWidth: Int,
        srcHeight: Int
    ): List<Detection> {
        // The exported model emits box coordinates normalised to 0..1
        // (verified 2026-12-01: cx max 0.996 on the .tflite vs 637 on the
        // FP32 .pt). Scale to 640-px letterbox space; if a future
        // re-export emits pixel coordinates instead (max > 1.5), use
        // them as-is. Without this, every rect was < 4 px wide and the
        // small-box filter below dropped every detection.
        var maxBox = 0f
        for (i in 0 until NUM_ANCHORS) {
            maxBox = maxOf(
                maxBox, rows[0][i], rows[1][i], rows[2][i], rows[3][i]
            )
        }
        val boxScale = if (maxBox <= 1.5f) INPUT_SIZE.toFloat() else 1f

        val candidates = ArrayList<Detection>(64)
        for (i in 0 until NUM_ANCHORS) {
            val cx = rows[0][i] * boxScale
            val cy = rows[1][i] * boxScale
            val w = rows[2][i] * boxScale
            val h = rows[3][i] * boxScale
            var bestClass = -1
            var bestScore = 0f
            for (k in 0 until NUM_CLASSES) {
                val score = rows[4 + k][i]
                if (score > bestScore) {
                    bestScore = score
                    bestClass = k
                }
            }
            if (bestScore < confidenceThresholdFor(bestClass)) continue
            if (bestClass !in ROAD_CLASSES) continue

            // Letterbox inverse: 640-space -> source pixels.
            val x1 = ((cx - w / 2f) - padX) / scale
            val y1 = ((cy - h / 2f) - padY) / scale
            val x2 = ((cx + w / 2f) - padX) / scale
            val y2 = ((cy + h / 2f) - padY) / scale
            val rect = RectF(
                x1.coerceIn(0f, srcWidth.toFloat()),
                y1.coerceIn(0f, srcHeight.toFloat()),
                x2.coerceIn(0f, srcWidth.toFloat()),
                y2.coerceIn(0f, srcHeight.toFloat())
            )
            if (rect.width() < 4f || rect.height() < 4f) continue
            candidates.add(
                Detection(bestClass, displayLabelFor(bestClass), bestScore, rect)
            )
        }
        return nonMaxSuppression(candidates)
    }

    /** Class-aware NMS: only same-class boxes suppress each other. */
    private fun nonMaxSuppression(candidates: List<Detection>): List<Detection> {
        if (candidates.isEmpty()) return emptyList()
        val sorted = candidates.sortedByDescending { it.confidence }
        val suppressed = BooleanArray(sorted.size)
        val kept = ArrayList<Detection>()
        for (i in sorted.indices) {
            if (suppressed[i]) continue
            val a = sorted[i]
            kept.add(a)
            for (j in i + 1 until sorted.size) {
                if (suppressed[j]) continue
                val b = sorted[j]
                if (a.classId != b.classId) continue
                if (iou(a.rect, b.rect) > IOU_THRESHOLD) suppressed[j] = true
            }
        }
        return kept
    }

    private fun iou(a: RectF, b: RectF): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interW = interRight - interLeft
        val interH = interBottom - interTop
        if (interW <= 0f || interH <= 0f) return 0f
        val interArea = interW * interH
        val unionArea = a.width() * a.height() + b.width() * b.height() - interArea
        return if (unionArea <= 0f) 0f else interArea / unionArea
    }

    private fun loadModelFile(context: Context, assetPath: String): java.nio.MappedByteBuffer {
        val fd = context.assets.openFd(assetPath)
        return FileInputStream(fd.fileDescriptor).channel.map(
            FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength
        )
    }

    fun close() {
        try {
            interpreter.close()
        } catch (_: Exception) {
        }
        try {
            gpuDelegate?.close()
        } catch (_: Exception) {
        }
        if (!letterboxed.isRecycled) letterboxed.recycle()
    }
}
