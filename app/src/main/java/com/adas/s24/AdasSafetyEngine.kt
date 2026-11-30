package com.adas.s24

import android.content.Context
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import kotlin.math.tan

/**
 * ADAS safety logic: forward-collision warning (FCW) with time-to-collision
 * (TTC), lane-departure warning (LDW), audible alerts and thermal throttling.
 *
 * ## Forward collision warning
 * The primary in-path vehicle is the closest vehicle-class detection whose
 * bounding-box centre falls inside the centre 30% horizontal corridor of
 * the frame (0.35..0.65 of width). Metric distance comes from pinhole
 * camera geometry calibrated for the Galaxy S24 1x main lens:
 *
 *     focalPx  = (imageWidthPx / 2) / tan(HFOV / 2),  HFOV = 68 deg
 *     distance = realWidthM * focalPx / boxWidthPx
 *
 * Closing velocity is the (EMA-smoothed) rate of change of that distance
 * across timestamped frames; TTC = distance / closingVelocity.
 * A **critical** alert fires when TTC < 2.0 s or distance < 8 m.
 * A **warning** fires when TTC < 4.0 s or distance < 15 m (HUD amber band).
 *
 * ## Lane departure warning
 * Fires when |lateral drift| > 0.28 sustained for 400 ms. (True steering
 * input is not available to the app, so "without rapid steering
 * correction" is approximated by the sustained-drift timer: a brief
 * excursion that corrects itself within 400 ms does not alert.)
 *
 * ## Audio
 * Low-latency [ToneGenerator] beeps on STREAM_MUSIC, throttled so a
 * continuous hazard does not become a continuous tone.
 *
 * ## Thermal safeguards
 * A [PowerManager.OnThermalStatusChangedListener] raises the frame-skip
 * divisor as the S24 heats up: THERMAL_STATUS_MODERATE -> process every
 * 2nd frame, SEVERE and above -> every 3rd frame. MainActivity consults
 * [shouldProcessFrame] before running inference.
 */
class AdasSafetyEngine(context: Context) {

    companion object {
        private const val TAG = "AdasSafetyEngine"

        /** Galaxy S24 1x main lens, horizontal field of view. */
        const val HFOV_DEGREES = 68.0

        /** Average vehicle width used when the class has no specific width. */
        const val DEFAULT_VEHICLE_WIDTH_M = 1.8f

        /** Critical alert thresholds. */
        const val TTC_CRITICAL_SECONDS = 2.0f
        const val HEADWAY_CRITICAL_METERS = 8.0f

        /** Warning (amber) thresholds. */
        const val TTC_WARNING_SECONDS = 4.0f
        const val HEADWAY_WARNING_METERS = 15.0f

        /** LDW drift threshold and the time it must be sustained. */
        const val LDW_DRIFT_THRESHOLD = 0.28f
        const val LDW_SUSTAIN_MS = 400L

        /** Centre 30% horizontal corridor that counts as "in path". */
        const val CORRIDOR_LEFT = 0.35f
        const val CORRIDOR_RIGHT = 0.65f

        /** Vehicle classes (COCO ids) that can be the FCW primary target. */
        val VEHICLE_CLASSES = setOf(1, 2, 3, 5, 7)

        /** Real-world widths (m) used for pinhole distance estimation. */
        val CLASS_WIDTH_METERS = mapOf(
            0 to 0.5f,   // person
            1 to 0.6f,   // bicycle
            2 to 1.8f,   // car
            3 to 0.7f,   // motorcycle
            5 to 2.5f,   // bus
            7 to 2.5f    // truck
        )

        private const val VELOCITY_EMA_ALPHA = 0.4f
        private const val MIN_CLOSING_VELOCITY_MS = 0.05f
        private const val CRITICAL_BEEP_INTERVAL_MS = 450L
        private const val WARNING_BEEP_INTERVAL_MS = 1200L
    }

    enum class AlertLevel { NONE, WARNING, CRITICAL }

    data class SafetyState(
        val detections: List<ObjectDetector.Detection>,
        val primaryVehicle: ObjectDetector.Detection?,
        val distanceMeters: Float,
        val ttcSeconds: Float,
        val closingVelocityMs: Float,
        val alertLevel: AlertLevel,
        val ldwActive: Boolean,
        val drift: Float,
        val thermalStatus: Int,
        val thermalLabel: String,
        /** Process 1 frame in N (1 = every frame). */
        val throttleDivisor: Int
    )

    private val powerManager =
        context.getSystemService(Context.POWER_SERVICE) as PowerManager

    private var toneGenerator: ToneGenerator? = null
    private var lastBeepMs = 0L
    private var lastAlertLevel = AlertLevel.NONE

    // TTC tracking state for the primary vehicle.
    private var lastPrimaryDistanceM: Float? = null
    private var lastPrimaryTimestampMs: Long = 0L
    private var closingVelocityEmaMs: Float = 0f

    // LDW persistence state.
    private var ldwSinceMs: Long = 0L

    @Volatile
    var thermalStatus: Int = PowerManager.THERMAL_STATUS_NONE
        private set

    @Volatile
    var throttleDivisor: Int = 1
        private set

    val thermalLabel: String
        get() = when (thermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> "Cool"
            PowerManager.THERMAL_STATUS_LIGHT -> "Light"
            PowerManager.THERMAL_STATUS_MODERATE -> "Moderate"
            PowerManager.THERMAL_STATUS_SEVERE -> "Severe"
            PowerManager.THERMAL_STATUS_CRITICAL -> "Critical"
            PowerManager.THERMAL_STATUS_EMERGENCY -> "Emergency"
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "Shutdown"
            else -> "Unknown"
        }

    private val thermalListener =
        PowerManager.OnThermalStatusChangedListener { status ->
            thermalStatus = status
            throttleDivisor = when {
                status >= PowerManager.THERMAL_STATUS_SEVERE -> 3
                status >= PowerManager.THERMAL_STATUS_MODERATE -> 2
                else -> 1
            }
            Log.w(
                TAG,
                "Thermal status=$status ($thermalLabel), " +
                    "throttle divisor=$throttleDivisor"
            )
        }

    init {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            try {
                powerManager.addThermalStatusListener(
                    context.mainExecutor, thermalListener
                )
            } catch (e: Exception) {
                Log.w(TAG, "Could not register thermal listener", e)
            }
        }
    }

    /** MainActivity calls this before running inference on a frame. */
    fun shouldProcessFrame(frameIndex: Long): Boolean =
        frameIndex % throttleDivisor == 0L

    /**
     * Runs one safety cycle. Mutates [detections] in place, filling
     * `distanceMeters` (and `ttcSeconds` on the primary vehicle).
     *
     * @param imageWidthPx width of the frame the boxes are measured in.
     * @param timestampMs  monotonic timestamp (SystemClock.elapsedRealtime()).
     */
    fun update(
        detections: List<ObjectDetector.Detection>,
        laneResult: LaneDetector.LaneResult,
        imageWidthPx: Int,
        timestampMs: Long
    ): SafetyState {
        val focalPx = (imageWidthPx / 2f) /
            tan(Math.toRadians(HFOV_DEGREES / 2.0)).toFloat()

        // --- Metric distance for every detection --------------------------
        for (d in detections) {
            val widthM = CLASS_WIDTH_METERS[d.classId] ?: DEFAULT_VEHICLE_WIDTH_M
            val boxWidthPx = d.rect.width().coerceAtLeast(1f)
            d.distanceMeters = widthM * focalPx / boxWidthPx
        }

        // --- Primary in-path vehicle ---------------------------------------
        val corridorLeft = CORRIDOR_LEFT * imageWidthPx
        val corridorRight = CORRIDOR_RIGHT * imageWidthPx
        val primary = detections
            .filter { it.classId in VEHICLE_CLASSES }
            .filter { it.rect.centerX() in corridorLeft..corridorRight }
            .minByOrNull { it.distanceMeters }

        // --- Closing velocity + TTC -----------------------------------------
        var ttc = Float.POSITIVE_INFINITY
        if (primary != null) {
            val dist = primary.distanceMeters
            val lastDist = lastPrimaryDistanceM
            if (lastDist != null && timestampMs > lastPrimaryTimestampMs) {
                val dtSec = (timestampMs - lastPrimaryTimestampMs) / 1000f
                val rawVelocity = (lastDist - dist) / dtSec // >0 = closing
                if (rawVelocity > -20f && rawVelocity < 40f) {
                    closingVelocityEmaMs = if (closingVelocityEmaMs == 0f) {
                        rawVelocity
                    } else {
                        VELOCITY_EMA_ALPHA * rawVelocity +
                            (1f - VELOCITY_EMA_ALPHA) * closingVelocityEmaMs
                    }
                }
            }
            lastPrimaryDistanceM = dist
            lastPrimaryTimestampMs = timestampMs
            if (closingVelocityEmaMs > MIN_CLOSING_VELOCITY_MS) {
                ttc = dist / closingVelocityEmaMs
            }
            primary.ttcSeconds = ttc
        } else {
            lastPrimaryDistanceM = null
            closingVelocityEmaMs = 0f
        }
        val distance = primary?.distanceMeters ?: Float.NaN

        // --- Lane departure (sustained drift) -------------------------------
        val drift = laneResult.drift
        val ldwActive = if (kotlin.math.abs(drift) > LDW_DRIFT_THRESHOLD) {
            if (ldwSinceMs == 0L) ldwSinceMs = timestampMs
            timestampMs - ldwSinceMs >= LDW_SUSTAIN_MS
        } else {
            ldwSinceMs = 0L
            false
        }

        // --- Alert level ------------------------------------------------------
        val alertLevel = when {
            primary != null &&
                (ttc < TTC_CRITICAL_SECONDS || distance < HEADWAY_CRITICAL_METERS) ->
                AlertLevel.CRITICAL
            primary != null &&
                (ttc < TTC_WARNING_SECONDS || distance < HEADWAY_WARNING_METERS) ->
                AlertLevel.WARNING
            ldwActive -> AlertLevel.WARNING
            else -> AlertLevel.NONE
        }
        maybeBeep(alertLevel)

        return SafetyState(
            detections = detections,
            primaryVehicle = primary,
            distanceMeters = distance,
            ttcSeconds = ttc,
            closingVelocityMs = closingVelocityEmaMs,
            alertLevel = alertLevel,
            ldwActive = ldwActive,
            drift = drift,
            thermalStatus = thermalStatus,
            thermalLabel = thermalLabel,
            throttleDivisor = throttleDivisor
        )
    }

    /** Throttled beeps: critical = short rapid beeps, warning = one beep. */
    private fun maybeBeep(level: AlertLevel) {
        if (level == AlertLevel.NONE) {
            lastAlertLevel = AlertLevel.NONE
            return
        }
        val now = SystemClock.elapsedRealtime()
        val interval = when (level) {
            AlertLevel.CRITICAL -> CRITICAL_BEEP_INTERVAL_MS
            else -> WARNING_BEEP_INTERVAL_MS
        }
        val escalated = level == AlertLevel.CRITICAL &&
            lastAlertLevel != AlertLevel.CRITICAL
        if (!escalated && now - lastBeepMs < interval) return
        lastBeepMs = now
        lastAlertLevel = level
        try {
            if (toneGenerator == null) {
                toneGenerator = ToneGenerator(AudioManager.STREAM_MUSIC, 100)
            }
            val durationMs = if (level == AlertLevel.CRITICAL) 300 else 150
            toneGenerator?.startTone(ToneGenerator.TONE_PROP_BEEP, durationMs)
        } catch (e: Exception) {
            Log.w(TAG, "ToneGenerator failed", e)
        }
    }

    fun release() {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                powerManager.removeThermalStatusListener(thermalListener)
            }
        } catch (_: Exception) {
        }
        try {
            toneGenerator?.release()
        } catch (_: Exception) {
        }
        toneGenerator = null
    }
}
