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
 * UK traffic-sign detector (stage 1 of the two-stage speed-limit
 * pipeline, v3.3.0) running on LiteRT.
 *
 * Model: pgodlews/uk-traffic-signs-yolo11, detector
 * ``multi8-v4-s.pt`` (YOLO11s, 8 sign groups), AGPL-3.0. The
 * checkpoint and the exported .tflite are NOT in the public GitHub
 * repo; the .tflite lives only in ``app/src/main/assets/`` locally
 * and inside the release APK. The user explicitly approved loading
 * and testing this checkpoint (2026-12-01).
 *
 * ## Tensor contract (verified 2026-12-01 by running the export)
 *  - Input:  FLOAT32, shape ``[1, 3, 640, 640]`` (NCHW), 0..1.
 *  - Output: FLOAT32, shape ``[1, 12, 8400]`` — raw predictions, no
 *    embedded NMS: rows 0..3 are (cx, cy, w, h), rows 4..11 are the
 *    8 group scores, one column per anchor.
 *  - **Box coordinates are NORMALISED to 0..1** (max box value
 *    1.089–1.386 on the .tflite), exactly like the main model — see
 *    the v3.0.1 note in [ObjectDetector]. [parseAndNms] scales them
 *    ×640 when the max box value is ≤ 1.5, so a future re-export
 *    emitting pixels still works.
 *
 * ## Groups (index order, verified from the checkpoint)
 * 0 speed_limit, 1 national_speed_limit, 2 red_circle_other,
 * 3 red_triangle, 4 blue_circle, 5 give_way_stop,
 * 6 direction_info, 7 sign_back.
 *
 * Only groups 0–2 are passed to the classifier ([SignClassifier]):
 * the two red-circle groups share the speed-limit class set, and
 * the model card says to restrict the classifier to the detected
 * group's classes plus ``other``. The other groups are still
 * returned by [detect] so callers can see them; MainActivity
 * filters to 0–2 before classifying.
 *
 * ## Operating point
 * Confidence 0.35 (the model card's operating point; its
 * hand-checked speed-limit test found 92% of signs at this
 * threshold), IoU 0.45 per-group NMS. The classifier is the gate
 * for false positives: a box that is not a sign comes back as
 * ``other`` and produces no limit.
 *
 * Pre-processing mirrors [ObjectDetector]: letterbox resize to
 * 640x640 with 114-grey padding, 0..1 floats, NCHW (NHWC also
 * handled, read from the tensor shape at runtime).
 */
class SignDetector(context: Context, modelAssetPath: String = MODEL_ASSET) {

    companion object {
        private const val TAG = "SignDetector"
        const val MODEL_ASSET = "sign_detector.tflite"
        const val INPUT_SIZE = 640
        const val NUM_GROUPS = 8
        const val CONFIDENCE_THRESHOLD = 0.35f
        const val IOU_THRESHOLD = 0.45f
        const val LETTERBOX_GRAY = 114

        /** Groups the classifier is run on (speed-limit groups). */
        val CLASSIFY_GROUPS = setOf(0, 1, 2)

        /** Group names in index order. */
        val GROUP_NAMES = arrayOf(
            "speed_limit", "national_speed_limit", "red_circle_other",
            "red_triangle", "blue_circle", "give_way_stop",
            "direction_info", "sign_back"
        )

        /** Human-readable group name. */
        fun groupNameFor(group: Int): String =
            GROUP_NAMES.getOrNull(group) ?: "group $group"
    }

    /** One detected sign region, in source-image pixel coordinates. */
    data class SignDetection(
        val group: Int,
        val confidence: Float,
        val rect: RectF
    )

    private enum class InputLayout { NCHW, NHWC }

    private data class LetterboxParams(val scale: Float, val padX: Float, val padY: Float)

    private val interpreter: Interpreter
    private val gpuDelegate: GpuDelegate?

    /** Human-readable backend for logs. */
    val backendLabel: String

    /** Number of anchors, read from the output tensor at runtime. */
    private val numAnchors: Int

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
            "SignDetector expects a FLOAT32 input tensor, got " +
                "${inputTensor.dataType()} (shape=${shape.contentToString()})."
        }
        inputLayout = when {
            shape.contentEquals(intArrayOf(1, 3, INPUT_SIZE, INPUT_SIZE)) ->
                InputLayout.NCHW
            shape.contentEquals(intArrayOf(1, INPUT_SIZE, INPUT_SIZE, 3)) ->
                InputLayout.NHWC
            else -> throw IllegalStateException(
                "Unexpected sign model input shape ${shape.contentToString()}; " +
                    "expected [1, 3, 640, 640] (NCHW) or [1, 640, 640, 3] (NHWC)."
            )
        }
        val outputShape = interpreter.getOutputTensor(0).shape()
        require(outputShape.size == 3 && outputShape[0] == 1 &&
            outputShape[1] == 4 + NUM_GROUPS) {
            "Unexpected sign model output shape ${outputShape.contentToString()}; " +
                "expected [1, ${4 + NUM_GROUPS}, anchors]."
        }
        numAnchors = outputShape[2]
        Log.i(
            TAG,
            "Sign model loaded: backend=$backendLabel, input layout=$inputLayout, " +
                "output=${outputShape.contentToString()}"
        )
    }

    /**
     * Runs detection on [src] (camera frame, any size) and returns the
     * sign-group detections with boxes in [src] pixel coordinates, plus
     * the inference time in milliseconds.
     */
    fun detect(src: Bitmap): Pair<List<SignDetection>, Long> {
        val t0 = SystemClock.elapsedRealtime()
        val (scale, padX, padY) = letterbox(src)
        fillInputBuffer()
        val output = Array(1) { Array(4 + NUM_GROUPS) { FloatArray(numAnchors) } }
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
     * Parses the raw [1, 12, anchors] output: rows 0..3 are (cx, cy, w, h),
     * rows 4..11 are group scores. Boxes are scaled to 640-px letterbox
     * space (normalised 0..1 handling, same as [ObjectDetector]), then
     * mapped back to source-image pixels via the letterbox inverse,
     * then per-group NMS is applied.
     */
    private fun parseAndNms(
        rows: Array<FloatArray>,
        scale: Float,
        padX: Float,
        padY: Float,
        srcWidth: Int,
        srcHeight: Int
    ): List<SignDetection> {
        // The exported model emits box coordinates normalised to 0..1
        // (verified 2026-12-01: max box value 1.089-1.386 on the .tflite).
        // Scale to 640-px letterbox space; if a future re-export emits
        // pixel coordinates instead (max > 1.5), use them as-is.
        var maxBox = 0f
        for (i in 0 until numAnchors) {
            maxBox = maxOf(
                maxBox, rows[0][i], rows[1][i], rows[2][i], rows[3][i]
            )
        }
        val boxScale = if (maxBox <= 1.5f) INPUT_SIZE.toFloat() else 1f

        val candidates = ArrayList<SignDetection>(32)
        for (i in 0 until numAnchors) {
            val cx = rows[0][i] * boxScale
            val cy = rows[1][i] * boxScale
            val w = rows[2][i] * boxScale
            val h = rows[3][i] * boxScale
            var bestGroup = -1
            var bestScore = 0f
            for (k in 0 until NUM_GROUPS) {
                val score = rows[4 + k][i]
                if (score > bestScore) {
                    bestScore = score
                    bestGroup = k
                }
            }
            if (bestScore < CONFIDENCE_THRESHOLD) continue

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
            candidates.add(SignDetection(bestGroup, bestScore, rect))
        }
        return nonMaxSuppression(candidates)
    }

    /** Class-aware NMS: only same-group boxes suppress each other. */
    private fun nonMaxSuppression(candidates: List<SignDetection>): List<SignDetection> {
        if (candidates.isEmpty()) return emptyList()
        val sorted = candidates.sortedByDescending { it.confidence }
        val suppressed = BooleanArray(sorted.size)
        val kept = ArrayList<SignDetection>()
        for (i in sorted.indices) {
            if (suppressed[i]) continue
            val a = sorted[i]
            kept.add(a)
            for (j in i + 1 until sorted.size) {
                if (suppressed[j]) continue
                val b = sorted[j]
                if (a.group != b.group) continue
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
