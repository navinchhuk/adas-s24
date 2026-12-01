package com.adas.s24

import android.graphics.Bitmap
import android.graphics.RectF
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
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Pedestrian-crossing (zebra stripes) detection with OpenCV — no ML model.
 *
 * Pipeline per frame:
 * 1. RGBA -> grey, Gaussian blur.
 * 2. Adaptive threshold (Gaussian, binary) over the bottom 55% of the
 *    frame — the road surface ahead — followed by a horizontal
 *    morphological close that merges fragments of the same stripe.
 * 3. External contours; keep solid, wide, short blobs (a zebra stripe is
 *    much wider than it is tall) and drop lane lines, shadows and noise.
 * 4. Sort the survivors top-to-bottom and keep the longest run of
 *    stripes with regular spacing and similar heights; require at least
 *    3 stripes to report a crossing.
 * 5. Distance from pinhole geometry: a zebra stripe is ~0.5 m wide along
 *    the driving direction, so
 *    `distance = 0.5 * focalPx / stripeHeightPx` using the nearest
 *    (lowest, tallest) stripe. The lateral centre offset is the mean
 *    stripe centre vs the frame centre, normalised to -1..1.
 * 6. EMA smoothing across frames (with a present/absent hysteresis) so
 *    the result does not flicker when individual stripes drop out.
 *
 * Works best in daylight on clearly marked crossings; faded paint, heavy
 * shadows, rain or night driving lower the score and the crossing simply
 * reports absent (`present = false`) — it never invents one.
 */
class CrosswalkDetector {

    companion object {
        private const val TAG = "CrosswalkDetector"

        /** ROI starts this far down the frame (bottom 55% is road). */
        const val ROI_TOP_FRACTION = 0.45f

        /** Minimum stripes in a regular run to report a crossing. */
        const val MIN_STRIPES = 3

        /** EMA weight for a fresh frame (0.35 = 35% new, 65% history). */
        const val EMA_ALPHA = 0.35f

        /** Smoothed confidence at/above this means "crossing present". */
        const val PRESENT_THRESHOLD = 0.5f

        /** Real zebra-stripe width along the driving direction (m). */
        const val STRIPE_WIDTH_M = 0.5f

        /** Galaxy S24 1x main lens, horizontal field of view (as in AdasSafetyEngine). */
        const val HFOV_DEGREES = 68.0

        private const val ADAPTIVE_C = 10.0
        private const val MORPH_KERNEL_W = 21.0
        private const val MORPH_KERNEL_H = 5.0
        private const val MIN_STRIPE_WIDTH_FRACTION = 0.10f
        private const val MIN_ASPECT_RATIO = 2.0f
        private const val MIN_SOLIDITY = 0.6f
        private const val MAX_GAP_CV = 0.45f
        private const val MAX_HEIGHT_RATIO = 2.5f
    }

    /** One smoothed crosswalk result, in frame-pixel coordinates. */
    data class CrosswalkResult(
        val present: Boolean,
        /** Smoothed 0..1 confidence (0 when nothing is seen). */
        val confidence: Float,
        /** Pinhole distance estimate (m); NaN when absent. */
        val distanceMeters: Float,
        /** -1.0 (crossing centre far left) .. +1.0 (far right). 0 = centred. */
        val centerOffset: Float,
        /** Stripe rectangles in frame pixels (for the HUD polygon). */
        val stripes: List<RectF>
    )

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
    private val binary = Mat()
    private val closed = Mat()
    private val hierarchy = Mat()
    private val closeKernel = Imgproc.getStructuringElement(
        Imgproc.MORPH_RECT, Size(MORPH_KERNEL_W, MORPH_KERNEL_H)
    )

    // EMA state.
    private var smoothConfidence = 0f
    private var smoothDistanceM = Float.NaN
    private var smoothOffset = 0f
    private var lastStripes: List<RectF> = emptyList()

    fun isReady(): Boolean = openCvReady

    /**
     * Runs the full crosswalk pipeline on [frame] (RGBA_8888 bitmap from
     * CameraX) and returns the smoothed result.
     */
    fun detect(frame: Bitmap): CrosswalkResult {
        val w = frame.width
        val h = frame.height
        if (!openCvReady || w < 8 || h < 8) {
            return CrosswalkResult(false, 0f, Float.NaN, 0f, emptyList())
        }

        Utils.bitmapToMat(frame, rgba)
        Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
        Imgproc.GaussianBlur(gray, blurred, Size(5.0, 5.0), 0.0)

        // --- Adaptive threshold over the bottom 55% of the frame ---------
        val roiTop = (ROI_TOP_FRACTION * h).toInt()
        val roi = blurred.submat(roiTop, h, 0, w)
        val blockSize = ((w / 25) or 1).coerceIn(21, 101).let {
            if (it % 2 == 0) it + 1 else it
        }
        Imgproc.adaptiveThreshold(
            roi, binary, 255.0,
            Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C, Imgproc.THRESH_BINARY,
            blockSize, ADAPTIVE_C
        )
        roi.release()
        Imgproc.morphologyEx(binary, closed, Imgproc.MORPH_CLOSE, closeKernel)

        // --- Contours -> stripe candidates --------------------------------
        // Note: `closed` holds only the ROI (rows roiTop..h), so contour
        // coordinates are ROI-local: add roiTop to get frame coordinates.
        val contours = ArrayList<MatOfPoint>()
        Imgproc.findContours(
            closed, contours, hierarchy,
            Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE
        )
        val candidates = ArrayList<RectF>(16)
        val roiArea = (w * (h - roiTop)).toFloat()
        try {
            for (contour in contours) {
                val rect = Imgproc.boundingRect(contour)
                val area = Imgproc.contourArea(contour)
                val rectArea = rect.width * rect.height
                if (rectArea <= 0) continue
                val solidity = area / rectArea
                val aspect = rect.width.toFloat() / rect.height.toFloat()
                // A zebra stripe: wide, short, solid, in the road ROI.
                if (rect.width < MIN_STRIPE_WIDTH_FRACTION * w) continue
                if (rect.height < 5 || rect.height > 0.14f * (h - roiTop)) continue
                if (aspect < MIN_ASPECT_RATIO) continue
                if (solidity < MIN_SOLIDITY) continue
                if (area < 0.001f * roiArea) continue
                candidates.add(
                    RectF(
                        rect.x.toFloat(), (rect.y + roiTop).toFloat(),
                        (rect.x + rect.width).toFloat(),
                        (rect.y + roiTop + rect.height).toFloat()
                    )
                )
            }
        } finally {
            for (contour in contours) contour.release()
        }

        // --- Longest regularly-spaced run of similar stripes -------------
        val run = longestRegularRun(candidates)
        val rawScore = scoreRun(run)
        val present = updateSmoothing(run, rawScore, w, h)

        return if (present) {
            CrosswalkResult(
                present = true,
                confidence = smoothConfidence,
                distanceMeters = smoothDistanceM,
                centerOffset = smoothOffset,
                stripes = lastStripes
            )
        } else {
            CrosswalkResult(
                present = false,
                confidence = smoothConfidence,
                distanceMeters = Float.NaN,
                centerOffset = 0f,
                stripes = emptyList()
            )
        }
    }

    /**
     * Sorts candidates top-to-bottom and returns the longest run whose
     * centre-to-centre gaps are regular (within 0.4x..2.2x of the median
     * gap) and whose heights are similar (max/min < 2.5x).
     */
    private fun longestRegularRun(candidates: List<RectF>): List<RectF> {
        if (candidates.size < MIN_STRIPES) return emptyList()
        val sorted = candidates.sortedBy { it.centerY() }
        val gaps = ArrayList<Float>(sorted.size - 1)
        for (i in 0 until sorted.size - 1) {
            gaps.add(sorted[i + 1].centerY() - sorted[i].centerY())
        }
        val medianGap = gaps.sorted()[gaps.size / 2]
        if (medianGap <= 0f) return emptyList()

        var bestStart = 0
        var bestLen = 0
        var runStart = 0
        for (i in gaps.indices) {
            val ok = gaps[i] in (0.4f * medianGap)..(2.2f * medianGap)
            if (!ok) {
                val len = i - runStart + 1
                if (len > bestLen) {
                    bestLen = len
                    bestStart = runStart
                }
                runStart = i + 1
            }
        }
        val lastLen = sorted.size - runStart
        if (lastLen > bestLen) {
            bestLen = lastLen
            bestStart = runStart
        }
        if (bestLen < MIN_STRIPES) return emptyList()
        val run = sorted.subList(bestStart, bestStart + bestLen)

        // Similar heights: drop outliers until max/min height < 2.5x.
        val heights = run.map { it.height() }.sorted()
        val minH = heights.first()
        val maxH = heights.last()
        if (maxH / minH.coerceAtLeast(1f) > MAX_HEIGHT_RATIO) {
            val medianH = heights[heights.size / 2]
            val filtered = run.filter {
                it.height() in (0.5f * medianH)..(2.0f * medianH)
            }
            if (filtered.size < MIN_STRIPES) return emptyList()
            return filtered
        }
        return run
    }

    /** Scores a stripe run: count first, then spacing/size regularity. */
    private fun scoreRun(run: List<RectF>): Float {
        if (run.size < MIN_STRIPES) return 0f
        val base = when {
            run.size >= 6 -> 0.95f
            run.size == 5 -> 0.85f
            run.size == 4 -> 0.70f
            else -> 0.55f
        }
        val gaps = (0 until run.size - 1).map {
            run[it + 1].centerY() - run[it].centerY()
        }
        val meanGap = gaps.average().toFloat()
        val variance = gaps.fold(0f) { acc, g -> acc + (g - meanGap) * (g - meanGap) } /
            gaps.size
        val cv = if (meanGap > 0f) sqrt(variance) / meanGap else 1f
        val regularity = (1f - 0.5f * cv.coerceIn(0f, 1f))
        val heights = run.map { it.height() }
        val heightRatio = heights.max() / heights.min().coerceAtLeast(1f)
        val sizeFactor = (1f - 0.25f * (heightRatio - 1f).coerceIn(0f, 1f))
        return (base * regularity * sizeFactor).coerceIn(0f, 1f)
    }

    /**
     * EMA-smooths confidence / distance / offset. Returns whether the
     * crossing is currently reported present (hysteresis via
     * [PRESENT_THRESHOLD]).
     */
    private fun updateSmoothing(
        run: List<RectF>,
        rawScore: Float,
        frameWidth: Int,
        frameHeight: Int
    ): Boolean {
        smoothConfidence =
            EMA_ALPHA * rawScore + (1f - EMA_ALPHA) * smoothConfidence
        if (run.size >= MIN_STRIPES && rawScore > 0f) {
            val focalPx = (frameWidth / 2f) /
                tan(Math.toRadians(HFOV_DEGREES / 2.0)).toFloat()
            // Nearest stripe = lowest in the frame (largest centre-y).
            val nearest = run.maxByOrNull { it.centerY() }!!
            val stripeHeightPx = nearest.height().coerceAtLeast(1f)
            val rawDistance = STRIPE_WIDTH_M * focalPx / stripeHeightPx
            smoothDistanceM = if (smoothDistanceM.isNaN()) {
                rawDistance
            } else {
                EMA_ALPHA * rawDistance + (1f - EMA_ALPHA) * smoothDistanceM
            }
            val rawOffset =
                (run.sumOf { it.centerX().toDouble() } / run.size -
                    frameWidth / 2.0).toFloat() / (frameWidth / 2f)
            smoothOffset = EMA_ALPHA * rawOffset.coerceIn(-1f, 1f) +
                (1f - EMA_ALPHA) * smoothOffset
            lastStripes = run.toList()
        }
        return smoothConfidence >= PRESENT_THRESHOLD
    }

    fun release() {
        for (mat in listOf(rgba, gray, blurred, binary, closed, hierarchy, closeKernel)) {
            try {
                mat.release()
            } catch (_: Exception) {
            }
        }
    }
}
