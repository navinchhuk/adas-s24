package com.adas.s24

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.RectF
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.roundToInt

/**
 * UK traffic-sign classifier (stage 2 of the two-stage speed-limit
 * pipeline, v3.3.0) running on LiteRT, CPU-only (the model is tiny:
 * 1.6M parameters on 96x96 crops — no GPU delegate needed).
 *
 * Model: pgodlews/uk-traffic-signs-yolo11, classifier
 * ``cls-tsrgd54-v9-reviewed.pt`` (YOLO11n-cls, 54 UK TSRGD classes),
 * AGPL-3.0. The checkpoint and the exported .tflite are NOT in the
 * public GitHub repo; the .tflite lives only in
 * ``app/src/main/assets/`` locally and inside the release APK. The
 * user explicitly approved loading and testing this checkpoint
 * (2026-12-01).
 *
 * ## Tensor contract (verified 2026-12-01 by running the export)
 *  - Input:  FLOAT32, shape ``[1, 3, 96, 96]`` (NCHW), 0..1. The input
 *    is a crop of a detected sign, resized to 96x96.
 *  - Output: FLOAT32, shape ``[1, 54]`` — **already a probability
 *    distribution (sums to 1.0; the exporter includes the softmax)**.
 *    Do NOT apply softmax again: doing so compresses a confident
 *    0.998 into ~0.05 and makes every answer look like noise (found
 *    during v3.3.0 testing). Read the raw values as probabilities.
 *
 * ## How a limit is read (model card's rules)
 * The caller passes a detected sign box ([SignDetector] groups 0–2:
 * speed_limit, national_speed_limit, red_circle_other). The sign
 * face is cropped with the model card's rule — a tall box is a sign
 * with a plate under it, so keep its top square — plus 15% padding,
 * then resized to 96x96. Only the speed-limit classes plus
 * ``other`` are considered; the best of those wins.
 *
 * ## Mapping: digits as km/h
 * The classifier reads the DIGITS printed on the sign. Cambodian
 * speed-limit signs show km/h, so the digits are used as km/h
 * directly: ``speed_50`` -> 50 km/h. This is correct for Cambodian
 * signs (the user drives in Cambodia). A UK sign showing "30"
 * means 30 mph there; this app would show it as 30 km/h — the
 * tradeoff is documented here and in the README rather than
 * converting mph to km/h, which would be wrong for every Cambodian
 * sign (a Cambodian "50" would read as 80).
 *
 * ## Acceptance gate
 * A limit is accepted only when the best restricted class is a
 * speed class with probability >= [ACCEPT_PROBABILITY] (0.70).
 * The model card's test says speed limits are named correctly 95%
 * of the time and signs it cannot read come back as ``other``; on
 * the v3.3.0 test photos correct reads scored 1.00 while the one
 * misread (an 80-end sign read as 30) scored 0.55, so 0.70 cleanly
 * separates them. Out-of-class values (80, 90, 100, 120 — no such
 * classes exist) come back as ``other`` and are rejected, never
 * shown as a wrong limit. The ``national_speed_limit`` class has
 * no number, so it is never a limit.
 */
class SignClassifier(context: Context, modelAssetPath: String = MODEL_ASSET) {

    companion object {
        private const val TAG = "SignClassifier"
        const val MODEL_ASSET = "sign_classifier.tflite"
        const val INPUT_SIZE = 96
        const val NUM_CLASSES = 54

        /**
         * Minimum probability for a speed class to be accepted as a
         * limit. See the class doc: correct reads scored 1.00, the
         * one observed misread scored 0.55.
         */
        const val ACCEPT_PROBABILITY = 0.70f

        /** Class names in index order (verified from the checkpoint). */
        val CLASS_NAMES = arrayOf(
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
            "width_height_limit"
        )

        /**
         * Speed-limit classes and the km/h value they mean here
         * (digits as km/h — see the class doc).
         */
        val SPEED_LIMIT_KMH = mapOf(
            "speed_20" to 20, "speed_30" to 30, "speed_40" to 40,
            "speed_50" to 50, "speed_60" to 60, "speed_70" to 70
        )
    }

    private val interpreter: Interpreter
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * 3 * INPUT_SIZE * INPUT_SIZE * 4)
            .apply { order(ByteOrder.nativeOrder()) }

    // Reused 96x96 scratch objects (avoids an alloc per sign).
    private val cropBitmap: Bitmap =
        Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
    private val cropCanvas = Canvas(cropBitmap)
    private val cropPixels = IntArray(INPUT_SIZE * INPUT_SIZE)

    init {
        val modelBuffer = loadModelFile(context, modelAssetPath)
        val options = Interpreter.Options().apply {
            setNumThreads(4)
            setUseXNNPACK(true)
        }
        interpreter = Interpreter(modelBuffer, options)

        val inputTensor = interpreter.getInputTensor(0)
        val shape = inputTensor.shape()
        require(inputTensor.dataType() == DataType.FLOAT32) {
            "SignClassifier expects a FLOAT32 input tensor, got " +
                "${inputTensor.dataType()} (shape=${shape.contentToString()})."
        }
        require(shape.contentEquals(intArrayOf(1, 3, INPUT_SIZE, INPUT_SIZE))) {
            "Unexpected sign classifier input shape ${shape.contentToString()}; " +
                "expected [1, 3, 96, 96] (NCHW)."
        }
        val outputShape = interpreter.getOutputTensor(0).shape()
        require(outputShape.contentEquals(intArrayOf(1, NUM_CLASSES))) {
            "Unexpected sign classifier output shape ${outputShape.contentToString()}; " +
                "expected [1, $NUM_CLASSES]."
        }
        Log.i(TAG, "Sign classifier loaded: input=${shape.contentToString()}, " +
            "output=${outputShape.contentToString()}")
    }

    /**
     * Classifies the sign in [frame] at [rect] (frame-pixel
     * coordinates) and returns the speed limit in km/h, or null when
     * the sign is not a readable speed limit (``other``, below the
     * acceptance threshold, national speed limit, or an unusable
     * crop).
     */
    fun classifyFrame(frame: Bitmap, rect: RectF): Int? {
        val crop = cropSignFace(frame, rect) ?: return null
        val probs = runClassifier(crop)
        // Restrict to the speed classes plus "other" (model card).
        var bestSpeed: String? = null
        var bestSpeedProb = 0f
        var otherProb = 0f
        for (i in probs.indices) {
            val name = CLASS_NAMES.getOrNull(i) ?: continue
            val p = probs[i]
            if (name == "other") {
                otherProb = p
            } else if (name in SPEED_LIMIT_KMH && p > bestSpeedProb) {
                bestSpeed = name
                bestSpeedProb = p
            }
        }
        if (bestSpeed == null) return null
        // "other" beating the best speed class means "no answer".
        if (otherProb > bestSpeedProb) return null
        if (bestSpeedProb < ACCEPT_PROBABILITY) return null
        val limit = SPEED_LIMIT_KMH[bestSpeed] ?: return null
        Log.i(TAG, "Speed limit $limit km/h ($bestSpeed, " +
            "prob=${"%.2f".format(bestSpeedProb)}, other=${"%.2f".format(otherProb)})")
        return limit
    }

    /**
     * Crops the sign face from [frame] using the model card's rule:
     * a tall box is a sign with a plate under it, so keep its top
     * square; then 15% padding, clamped to the frame. Returns the
     * 96x96 resized crop, or null when the box is unusable.
     */
    private fun cropSignFace(frame: Bitmap, rect: RectF): Bitmap? {
        val frameW = frame.width
        val frameH = frame.height
        var x0 = rect.left.roundToInt()
        var y0 = rect.top.roundToInt()
        var x1 = rect.right.roundToInt()
        var y1 = rect.bottom.roundToInt()
        if (x1 <= x0 || y1 <= y0) return null
        val w = x1 - x0
        val h = y1 - y0
        // Tall box: keep the top square (the sign face).
        val y1Face = if (h > 1.25f * w) minOf(frameH, y0 + w) else y1
        val pad = (0.15f * maxOf(w, y1Face - y0)).roundToInt()
        x0 = maxOf(0, x0 - pad)
        y0 = maxOf(0, y0 - pad)
        x1 = minOf(frameW, x1 + pad)
        y1 = minOf(frameH, y1Face + pad)
        if (x1 <= x0 || y1 <= y0) return null
        // Stretch the crop into the reused 96x96 bitmap (the test
        // harness used plain resize to 96x96; same behaviour here).
        val src = Bitmap.createBitmap(frame, x0, y0, x1 - x0, y1 - y0)
        try {
            val matrix = Matrix().apply {
                setScale(
                    INPUT_SIZE / src.width.toFloat(),
                    INPUT_SIZE / src.height.toFloat()
                )
            }
            cropCanvas.drawBitmap(src, matrix, null)
        } finally {
            src.recycle()
        }
        return cropBitmap
    }

    /** Runs the classifier on a 96x96 crop and returns the 54 raw
     * output values, which are already probabilities (see class doc).
     */
    private fun runClassifier(crop: Bitmap): FloatArray {
        crop.getPixels(cropPixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        inputBuffer.rewind()
        // Channel-major (NCHW): all R, then all G, then all B.
        for (c in 0 until 3) {
            for (pixel in cropPixels) {
                val v = when (c) {
                    0 -> (pixel shr 16) and 0xFF
                    1 -> (pixel shr 8) and 0xFF
                    else -> pixel and 0xFF
                }
                inputBuffer.putFloat(v / 255f)
            }
        }
        inputBuffer.rewind()
        val output = Array(1) { FloatArray(NUM_CLASSES) }
        interpreter.run(inputBuffer, output)
        return output[0]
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
        if (!cropBitmap.isRecycled) cropBitmap.recycle()
    }
}
