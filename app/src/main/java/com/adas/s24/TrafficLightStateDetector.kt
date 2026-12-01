package com.adas.s24

import android.graphics.Bitmap
import android.graphics.RectF
import android.util.Log
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min

/** The lit lamp of a traffic light, as classified from the camera frame. */
enum class TrafficLightState { RED, YELLOW, GREEN, UNKNOWN }

/**
 * Traffic-light state classifier — no ML model, pure OpenCV colour
 * analysis on the traffic-light boxes the COCO detector already found.
 *
 * Why a heuristic: the YOLO11n COCO model only reports a traffic
 * light's *presence* — it has no red/green classes and cannot tell a
 * lamp's colour. So for each detected light (class 9) this class crops
 * the box out of the current camera frame and looks at the HSV colour
 * inside it.
 *
 * Method per light:
 * 1. Crop the box (clamped to the frame, with a small inset so the box
 *    edge and background do not pollute the sample) and convert the
 *    crop to HSV.
 * 2. Build one binary mask per lamp colour over the whole crop (red:
 *    hue 0-10 or 170-179; yellow: 15-35; green: 35-85; all with high
 *    saturation and value, i.e. a *lit* lamp rather than dark housing).
 * 3. Split the crop into three horizontal bands — a vertical traffic
 *    light has red on top, yellow in the middle, green at the bottom —
 *    and score each colour by the *most-lit third* of its band: the
 *    crop is also split into three columns, and the score is the
 *    highest lit fraction among the three cells of that colour's band.
 *    Cell-max (rather than a whole-band average) matters because a
 *    wide box can hold two lights side by side, so one lamp may cover
 *    only a small slice of its band.
 * 4. The state is the colour with the strongest cell score, provided
 *    it reaches [MIN_LIT_FRACTION] of its cell *and* is at least twice
 *    the runner-up colour — otherwise UNKNOWN. A lit lamp typically
 *    fills 10-40% of its cell, while an unlit lamp is dark grey (low
 *    saturation/value) and scores near zero.
 *
 * The result is written into each detection's [ObjectDetector.Detection.lightState]
 * so the HUD and the safety engine can read it straight off the
 * detection list. Boxes too small to split into three bands, or lights
 * whose crop is mostly out of frame, stay UNKNOWN.
 *
 * Honest limits (also in the README): this is a colour heuristic, not
 * a classifier. Strong sun glare washing out the lamp, a light seen
 * from the side, a horizontal traffic light, or a red brake light /
 * red sign bleeding into the box can all fool it — when in doubt it
 * reports UNKNOWN rather than guessing. It never claims a colour it
 * did not measure.
 */
class TrafficLightStateDetector {

    companion object {
        private const val TAG = "TrafficLightStateDetector"

        /** Minimum lit fraction of a band cell to call that lamp on. */
        const val MIN_LIT_FRACTION = 0.08f

        /** Winner must beat the runner-up colour by this factor. */
        const val MIN_WIN_MARGIN = 2.0f

        /** Smallest crop worth analysing (px); smaller stays UNKNOWN. */
        const val MIN_CROP_HEIGHT_PX = 18
        const val MIN_CROP_WIDTH_PX = 8

        /** Inset applied to the box so edges/background stay out (10%). */
        const val BOX_INSET_FRACTION = 0.10f

        // HSV thresholds (OpenCV: H 0-179, S 0-255, V 0-255).
        // A lit lamp is strongly saturated and bright; unlit housing is
        // dark grey and scores ~0 on all of these.
        private val RED_LOW_1 = Scalar(0.0, 90.0, 90.0)
        private val RED_HIGH_1 = Scalar(10.0, 255.0, 255.0)
        private val RED_LOW_2 = Scalar(170.0, 90.0, 90.0)
        private val RED_HIGH_2 = Scalar(179.0, 255.0, 255.0)
        private val YELLOW_LOW = Scalar(15.0, 90.0, 90.0)
        private val YELLOW_HIGH = Scalar(35.0, 255.0, 255.0)
        private val GREEN_LOW = Scalar(35.0, 70.0, 70.0)
        private val GREEN_HIGH = Scalar(85.0, 255.0, 255.0)
    }

    private val openCvReady: Boolean = try {
        OpenCVLoader.initDebug()
    } catch (e: Exception) {
        Log.e(TAG, "OpenCV init failed", e)
        false
    }

    // Reused full-frame RGBA Mat (one detector instance, one thread).
    private val rgba = Mat()

    fun isReady(): Boolean = openCvReady

    /**
     * Classifies every traffic-light detection (class 9) in [detections]
     * against [frame] and writes the result into each detection's
     * `lightState`. Detections of other classes are untouched.
     */
    fun classify(frame: Bitmap, detections: List<ObjectDetector.Detection>) {
        val lights = detections.filter { it.classId == 9 }
        if (lights.isEmpty()) return
        if (!openCvReady || frame.width < 8 || frame.height < 8) {
            lights.forEach { it.lightState = TrafficLightState.UNKNOWN }
            return
        }
        Utils.bitmapToMat(frame, rgba)
        for (d in lights) {
            d.lightState = classifyOne(d.rect)
        }
    }

    /** HSV colour analysis of a single traffic-light box. */
    private fun classifyOne(rect: RectF): TrafficLightState {
        // Clamp the box to the frame and inset it slightly.
        val insetX = rect.width() * BOX_INSET_FRACTION
        val insetY = rect.height() * BOX_INSET_FRACTION
        val x0 = max(0, (rect.left + insetX).toInt())
        val y0 = max(0, (rect.top + insetY).toInt())
        val x1 = min(rgba.cols(), (rect.right - insetX).toInt())
        val y1 = min(rgba.rows(), (rect.bottom - insetY).toInt())
        val w = x1 - x0
        val h = y1 - y0
        if (w < MIN_CROP_WIDTH_PX || h < MIN_CROP_HEIGHT_PX) {
            return TrafficLightState.UNKNOWN
        }

        val crop = rgba.submat(y0, y1, x0, x1)
        val hsv = Mat()
        try {
            Imgproc.cvtColor(crop, hsv, Imgproc.COLOR_RGBA2RGB)
            Imgproc.cvtColor(hsv, hsv, Imgproc.COLOR_RGB2HSV)

            // One mask per lamp colour over the whole crop.
            val redMask = Mat()
            val yellowMask = Mat()
            val greenMask = Mat()
            try {
                val red1 = Mat()
                val red2 = Mat()
                try {
                    Core.inRange(hsv, RED_LOW_1, RED_HIGH_1, red1)
                    Core.inRange(hsv, RED_LOW_2, RED_HIGH_2, red2)
                    Core.bitwise_or(red1, red2, redMask)
                } finally {
                    red1.release()
                    red2.release()
                }
                Core.inRange(hsv, YELLOW_LOW, YELLOW_HIGH, yellowMask)
                Core.inRange(hsv, GREEN_LOW, GREEN_HIGH, greenMask)

                // Three bands: top = red lamp, middle = yellow, bottom
                // = green. Each colour is scored by the most-lit third
                // of its band (see class KDoc).
                val bandH = h / 3
                val redScore = maxCellScore(redMask, 0, bandH)
                val yellowScore = maxCellScore(yellowMask, bandH, 2 * bandH)
                val greenScore = maxCellScore(greenMask, 2 * bandH, h)

                val best = maxOf(redScore, yellowScore, greenScore)
                val second = listOf(redScore, yellowScore, greenScore)
                    .sortedDescending()[1]
                if (best < MIN_LIT_FRACTION) return TrafficLightState.UNKNOWN
                if (best < MIN_WIN_MARGIN * second) {
                    return TrafficLightState.UNKNOWN
                }
                return when (best) {
                    redScore -> TrafficLightState.RED
                    yellowScore -> TrafficLightState.YELLOW
                    else -> TrafficLightState.GREEN
                }
            } finally {
                redMask.release()
                yellowMask.release()
                greenMask.release()
            }
        } catch (e: Exception) {
            Log.w(TAG, "Light-state classification failed", e)
            return TrafficLightState.UNKNOWN
        } finally {
            crop.release()
            hsv.release()
        }
    }

    /**
     * Highest lit fraction among the three vertical cells of one band
     * row ([rowStart]..[rowEnd]) of [mask]. A lamp that fills only one
     * third of a wide box still scores strongly in its own cell.
     */
    private fun maxCellScore(mask: Mat, rowStart: Int, rowEnd: Int): Float {
        val w = mask.cols()
        val cellW = w / 3
        var best = 0f
        for (col in 0 until 3) {
            val x0 = col * cellW
            val x1 = if (col == 2) w else (col + 1) * cellW
            val cell = mask.submat(rowStart, rowEnd, x0, x1)
            try {
                val total = cell.rows() * cell.cols()
                if (total > 0) {
                    val frac = Core.countNonZero(cell).toFloat() / total
                    if (frac > best) best = frac
                }
            } finally {
                cell.release()
            }
        }
        return best
    }

    fun release() {
        try {
            rgba.release()
        } catch (_: Exception) {
        }
    }
}
