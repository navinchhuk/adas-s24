package com.adas.s24

import android.graphics.Bitmap
import android.graphics.PointF
import android.util.Log
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.hypot

/**
 * Lane detection with OpenCV (Maven Central artifact `org.opencv:opencv`).
 *
 * Pipeline per frame:
 * 1. RGBA -> grey, Gaussian blur, Canny edge detection.
 * 2. Trapezoid ROI mask over the bottom 45% of the frame (below the
 *    horizon / vanishing point) — the only region where lane paint lives.
 * 3. `HoughLinesP` to find line segments.
 * 4. Slope filter: segments with |slope| < 0.35 are discarded (they are
 *    horizontal artefacts: shadows, road joins, wipers). Negative slope =
 *    left lane, positive slope = right lane (image coordinates, y down).
 * 5. Length-weighted average slope/intercept per side, smoothed with an
 *    exponential moving average (EMA) across frames so the corridor does
 *    not flicker.
 * 6. Lateral drift: vehicle centre vs lane centre, normalised so +/-1.0
 *    means "at the lane edge".
 *
 * Call [OpenCVLoader.initDebug] once (done in MainActivity) before using
 * this class; [detect] is a no-op returning an empty result if OpenCV
 * failed to initialise.
 */
class LaneDetector {

    companion object {
        private const val TAG = "LaneDetector"

        /** Segments flatter than this are not lane lines. */
        const val MIN_SLOPE = 0.35f

        /** EMA weight for a fresh frame (0.3 = 30% new, 70% history). */
        const val EMA_ALPHA = 0.3f

        /** Frames a side may go unseen before its smoothed line is dropped. */
        const val MAX_STALE_FRAMES = 10

        private const val CANNY_LOW = 50.0
        private const val HOUGH_THRESHOLD = 50
        private const val HOUGH_MIN_LINE_LENGTH = 40.0
        private const val HOUGH_MAX_LINE_GAP = 50.0
    }

    /** One smoothed lane boundary, as two points in frame pixels. */
    data class LaneLine(
        val slope: Float,
        val intercept: Float,
        val top: PointF,
        val bottom: PointF
    )

    data class LaneResult(
        val left: LaneLine?,
        val right: LaneLine?,
        /** -1.0 (far left of lane centre) .. +1.0 (far right). 0 = centred. */
        val drift: Float,
        /** 0.0 = no lines, 0.5 = one side, 1.0 = both sides. */
        val confidence: Float,
        /** Horizon (ROI top) as a fraction of frame height. */
        val horizonY: Float
    )

    /** Vanishing-point / ROI-top height as a fraction of frame height. */
    var horizonYFraction: Float = 0.55f
        set(value) {
            field = value.coerceIn(0.40f, 0.70f)
        }

    /** Canny high threshold (low is fixed at 50). Tunable from the HUD. */
    var cannyHighThreshold: Double = 150.0
        set(value) {
            field = value.coerceIn(80.0, 250.0)
        }

    private val openCvReady: Boolean = try {
        OpenCVLoader.initDebug()
    } catch (e: Exception) {
        Log.e(TAG, "OpenCV init failed", e)
        false
    }

    // Reused Mats (one detector instance is used from a single thread).
    private val rgba = Mat()
    private val gray = Mat()
    private val blurred = Mat()
    private val edges = Mat()
    private val mask = Mat()
    private val maskedEdges = Mat()
    private val lines = Mat()

    // EMA state: (slope, intercept) per side, plus staleness counters.
    private var leftSmooth: Pair<Float, Float>? = null
    private var rightSmooth: Pair<Float, Float>? = null
    private var leftStaleFrames = 0
    private var rightStaleFrames = 0
    private var lastLaneWidthPx: Float = Float.NaN

    fun isReady(): Boolean = openCvReady

    /**
     * Runs the full lane pipeline on [frame] (RGBA_8888 bitmap from
     * CameraX) and returns smoothed lane lines plus lateral drift.
     */
    fun detect(frame: Bitmap): LaneResult {
        val w = frame.width
        val h = frame.height
        val horizonY = horizonYFraction * h
        if (!openCvReady || w < 8 || h < 8) {
            return LaneResult(null, null, 0f, 0f, horizonYFraction)
        }

        Utils.bitmapToMat(frame, rgba)
        Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
        Imgproc.GaussianBlur(gray, blurred, Size(5.0, 5.0), 0.0)
        Imgproc.Canny(blurred, edges, CANNY_LOW, cannyHighThreshold)

        // --- Trapezoid ROI over the bottom 45% of the frame --------------
        mask.create(edges.size(), CvType.CV_8UC1)
        mask.setTo(Scalar(0.0))
        val roi = MatOfPoint(
            Point(0.08 * w, h.toDouble()),
            Point(0.92 * w, h.toDouble()),
            Point(0.58 * w, horizonY.toDouble()),
            Point(0.42 * w, horizonY.toDouble())
        )
        Imgproc.fillPoly(mask, listOf(roi), Scalar(255.0))
        Core.bitwise_and(edges, mask, maskedEdges)

        // --- Hough line segments ------------------------------------------
        Imgproc.HoughLinesP(
            maskedEdges, lines, 1.0, Math.PI / 180.0,
            HOUGH_THRESHOLD, HOUGH_MIN_LINE_LENGTH, HOUGH_MAX_LINE_GAP
        )

        var leftSlopeSum = 0f
        var leftInterceptSum = 0f
        var leftWeightSum = 0f
        var rightSlopeSum = 0f
        var rightInterceptSum = 0f
        var rightWeightSum = 0f

        for (r in 0 until lines.rows()) {
            val seg = lines.get(r, 0) ?: continue
            val x1 = seg[0].toFloat()
            val y1 = seg[1].toFloat()
            val x2 = seg[2].toFloat()
            val y2 = seg[3].toFloat()
            val dx = x2 - x1
            if (abs(dx) < 1e-3f) continue
            val slope = (y2 - y1) / dx
            if (abs(slope) < MIN_SLOPE) continue // horizontal artefact
            val intercept = y1 - slope * x1
            val length = hypot(dx, y2 - y1)
            if (slope < -MIN_SLOPE) {
                leftSlopeSum += slope * length
                leftInterceptSum += intercept * length
                leftWeightSum += length
            } else if (slope > MIN_SLOPE) {
                rightSlopeSum += slope * length
                rightInterceptSum += intercept * length
                rightWeightSum += length
            }
        }

        // --- EMA smoothing per side ----------------------------------------
        leftSmooth = updateSide(
            leftSmooth, leftWeightSum, leftSlopeSum, leftInterceptSum,
            isLeft = true
        )
        rightSmooth = updateSide(
            rightSmooth, rightWeightSum, rightSlopeSum, rightInterceptSum,
            isLeft = false
        )

        val leftLine = leftSmooth?.let { (slope, intercept) ->
            toLaneLine(slope, intercept, h.toFloat(), horizonY, w.toFloat())
        }
        val rightLine = rightSmooth?.let { (slope, intercept) ->
            toLaneLine(slope, intercept, h.toFloat(), horizonY, w.toFloat())
        }

        // --- Lateral drift ---------------------------------------------------
        var laneWidth = lastLaneWidthPx
        if (leftLine != null && rightLine != null) {
            laneWidth = rightLine.bottom.x - leftLine.bottom.x
            if (laneWidth > 0f) lastLaneWidthPx = laneWidth
        }
        if (laneWidth.isNaN() || laneWidth <= 0f) laneWidth = 0.5f * w
        val laneCentreX = when {
            leftLine != null && rightLine != null ->
                (leftLine.bottom.x + rightLine.bottom.x) / 2f
            leftLine != null -> leftLine.bottom.x + laneWidth / 2f
            rightLine != null -> rightLine.bottom.x - laneWidth / 2f
            else -> w / 2f
        }
        val halfWidth = laneWidth / 2f
        val drift = if (halfWidth > 0f) {
            ((w / 2f) - laneCentreX) / halfWidth
        } else {
            0f
        }.coerceIn(-1f, 1f)

        val confidence = (if (leftLine != null) 0.5f else 0f) +
            (if (rightLine != null) 0.5f else 0f)

        return LaneResult(leftLine, rightLine, drift, confidence, horizonYFraction)
    }

    private fun updateSide(
        previous: Pair<Float, Float>?,
        weightSum: Float,
        slopeSum: Float,
        interceptSum: Float,
        isLeft: Boolean
    ): Pair<Float, Float>? {
        if (weightSum > 0f) {
            val fresh = Pair(slopeSum / weightSum, interceptSum / weightSum)
            if (isLeft) leftStaleFrames = 0 else rightStaleFrames = 0
            return if (previous == null) {
                fresh
            } else {
                Pair(
                    EMA_ALPHA * fresh.first + (1f - EMA_ALPHA) * previous.first,
                    EMA_ALPHA * fresh.second + (1f - EMA_ALPHA) * previous.second
                )
            }
        }
        // No fresh segments for this side: keep the smoothed line briefly.
        val stale = if (isLeft) ++leftStaleFrames else ++rightStaleFrames
        return if (stale > MAX_STALE_FRAMES) null else previous
    }

    private fun toLaneLine(
        slope: Float,
        intercept: Float,
        yBottom: Float,
        yTop: Float,
        frameWidth: Float
    ): LaneLine {
        // x = (y - intercept) / slope; clamp into the frame.
        val xBottom = ((yBottom - intercept) / slope).coerceIn(0f, frameWidth)
        val xTop = ((yTop - intercept) / slope).coerceIn(0f, frameWidth)
        return LaneLine(
            slope = slope,
            intercept = intercept,
            top = PointF(xTop, yTop),
            bottom = PointF(xBottom, yBottom)
        )
    }

    fun release() {
        for (mat in listOf(rgba, gray, blurred, edges, mask, maskedEdges, lines)) {
            try {
                mat.release()
            } catch (_: Exception) {
            }
        }
    }
}
