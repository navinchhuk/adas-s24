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
 * ## v2.0.0 — road-sign, traffic-light and crosswalk alerts
 * - STOP_SIGN_AHEAD: nearest stop sign within 25 m -> WARNING, "Stop
 *   sign ahead".
 * - TRAFFIC_LIGHT_AHEAD: nearest traffic light within 30 m -> INFO,
 *   "Traffic light ahead". Presence-only: the COCO-trained model cannot
 *   tell a traffic light's colour (no colour classification), so no
 *   red/green state is ever reported.
 * - CROSSWALK_AHEAD: OpenCV zebra crossing within 20 m -> WARNING,
 *   "Pedestrian crossing ahead — slow down".
 * All alerts are exposed in [SafetyState.alerts]; [SafetyState.alertLevel]
 * is the highest level among them (CRITICAL > WARNING > INFO > NONE).
 * INFO alerts never beep.
 *
 * ## v3.1.0 — traffic-light state and speed limits
 * - RED_LIGHT_AHEAD: nearest RED traffic light within 30 m -> WARNING,
 *   "Red light ahead". The state comes from [TrafficLightStateDetector]
 *   (OpenCV HSV colour analysis of the detected light's box). Green and
 *   yellow lights raise no alert; a light whose state is UNKNOWN keeps
 *   the v2 presence-only INFO alert.
 * - SPEED_LIMIT: an active speed limit (from the dedicated sign model,
 *   held by MainActivity) -> INFO, "Speed limit 50".
 * - OVER_SPEED_LIMIT: GPS speed more than 5 km/h over the active limit
 *   -> WARNING, "Over speed limit". Only when a limit is active and a
 *   GPS speed is available.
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

        /** v2.0.0 alert distances (nearest detection, pinhole estimate). */
        const val STOP_SIGN_DISTANCE_M = 25.0f
        const val TRAFFIC_LIGHT_DISTANCE_M = 30.0f
        const val CROSSWALK_DISTANCE_M = 20.0f

        /** v3.1.0: GPS speed this far (km/h) over the active limit warns. */
        const val OVER_SPEED_MARGIN_KMH = 5.0f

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
            7 to 2.5f,   // truck
            9 to 0.35f,  // traffic light (housing width)
            11 to 0.75f  // stop sign (octagon across)
        )

        private const val VELOCITY_EMA_ALPHA = 0.4f
        private const val MIN_CLOSING_VELOCITY_MS = 0.05f
        private const val CRITICAL_BEEP_INTERVAL_MS = 450L
        private const val WARNING_BEEP_INTERVAL_MS = 1200L
    }

    /** Overall severity; INFO (v2) never beeps and never colours the corridor red/amber. */
    enum class AlertLevel { NONE, INFO, WARNING, CRITICAL }

    /** What triggered an alert. */
    enum class AlertKind {
        FCW, LDW, STOP_SIGN_AHEAD, TRAFFIC_LIGHT_AHEAD, CROSSWALK_AHEAD,
        RED_LIGHT_AHEAD, SPEED_LIMIT, OVER_SPEED_LIMIT
    }

    /** One active alert, for the HUD banner / status pill. */
    data class ActiveAlert(
        val kind: AlertKind,
        val level: AlertLevel,
        val message: String,
        /** Pinhole distance estimate (m); NaN when not applicable. */
        val distanceMeters: Float
    )

    data class SafetyState(
        val detections: List<ObjectDetector.Detection>,
        val primaryVehicle: ObjectDetector.Detection?,
        val distanceMeters: Float,
        val ttcSeconds: Float,
        val closingVelocityMs: Float,
        val alertLevel: AlertLevel,
        /** All currently active alerts, highest severity first. */
        val alerts: List<ActiveAlert>,
        val ldwActive: Boolean,
        val drift: Float,
        val thermalStatus: Int,
        val thermalLabel: String,
        /** Process 1 frame in N (1 = every frame). */
        val throttleDivisor: Int,
        /** Active speed limit in km/h (v3.1.0), null when none is known. */
        val activeSpeedLimitKmh: Int?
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
     * @param crosswalk    v2 crosswalk result (null = detector unavailable).
     * @param speedLimitKmh active speed limit in km/h (v3.1.0, held by
     *   MainActivity from the sign model); null when none is known.
     * @param speedKmh     current GPS speed in km/h (v3.1.0); NaN when
     *   there is no GPS fix — over-speed needs both values.
     */
    fun update(
        detections: List<ObjectDetector.Detection>,
        laneResult: LaneDetector.LaneResult,
        imageWidthPx: Int,
        timestampMs: Long,
        crosswalk: CrosswalkDetector.CrosswalkResult? = null,
        speedLimitKmh: Int? = null,
        speedKmh: Float = Float.NaN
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

        // --- Alert level + active alerts -------------------------------------
        // FCW/LDW level first (unchanged v1 behaviour), then v2 alerts.
        val baseLevel = when {
            primary != null &&
                (ttc < TTC_CRITICAL_SECONDS || distance < HEADWAY_CRITICAL_METERS) ->
                AlertLevel.CRITICAL
            primary != null &&
                (ttc < TTC_WARNING_SECONDS || distance < HEADWAY_WARNING_METERS) ->
                AlertLevel.WARNING
            ldwActive -> AlertLevel.WARNING
            else -> AlertLevel.NONE
        }

        val alerts = ArrayList<ActiveAlert>()
        when (baseLevel) {
            AlertLevel.CRITICAL -> alerts.add(
                ActiveAlert(
                    AlertKind.FCW, AlertLevel.CRITICAL,
                    "Collision warning — brake!", distance
                )
            )
            AlertLevel.WARNING -> {
                if (primary != null) {
                    alerts.add(
                        ActiveAlert(
                            AlertKind.FCW, AlertLevel.WARNING,
                            "Vehicle ahead — slow down", distance
                        )
                    )
                }
                if (ldwActive) {
                    alerts.add(
                        ActiveAlert(
                            AlertKind.LDW, AlertLevel.WARNING,
                            "Lane departure — steer back", Float.NaN
                        )
                    )
                }
            }
            else -> {
                if (ldwActive) {
                    alerts.add(
                        ActiveAlert(
                            AlertKind.LDW, AlertLevel.WARNING,
                            "Lane departure — steer back", Float.NaN
                        )
                    )
                }
            }
        }

        // v2: nearest stop sign / traffic light (pinhole distances were
        // filled in above for every detection).
        val nearestStopSign = detections
            .filter { it.classId == 11 }
            .minByOrNull { it.distanceMeters }
            ?.distanceMeters ?: Float.NaN
        if (nearestStopSign.isFinite() && nearestStopSign <= STOP_SIGN_DISTANCE_M) {
            alerts.add(
                ActiveAlert(
                    AlertKind.STOP_SIGN_AHEAD, AlertLevel.WARNING,
                    "Stop sign ahead", nearestStopSign
                )
            )
        }
        // v3.1.0: traffic-light state (classified by
        // TrafficLightStateDetector from the light's box, before this
        // call). A RED light within range warns; a light whose state is
        // UNKNOWN keeps the v2 presence-only INFO alert; green and
        // yellow lights raise no alert.
        val lights = detections.filter { it.classId == 9 }
        val nearestRedLight = lights
            .filter { it.lightState == TrafficLightState.RED }
            .minByOrNull { it.distanceMeters }
            ?.distanceMeters ?: Float.NaN
        if (nearestRedLight.isFinite() &&
            nearestRedLight <= TRAFFIC_LIGHT_DISTANCE_M
        ) {
            alerts.add(
                ActiveAlert(
                    AlertKind.RED_LIGHT_AHEAD, AlertLevel.WARNING,
                    "Red light ahead", nearestRedLight
                )
            )
        } else {
            val nearestUnknownLight = lights
                .filter { it.lightState == TrafficLightState.UNKNOWN }
                .minByOrNull { it.distanceMeters }
                ?.distanceMeters ?: Float.NaN
            if (nearestUnknownLight.isFinite() &&
                nearestUnknownLight <= TRAFFIC_LIGHT_DISTANCE_M
            ) {
                alerts.add(
                    ActiveAlert(
                        AlertKind.TRAFFIC_LIGHT_AHEAD, AlertLevel.INFO,
                        "Traffic light ahead", nearestUnknownLight
                    )
                )
            }
        }
        if (crosswalk != null && crosswalk.present &&
            crosswalk.distanceMeters.isFinite() &&
            crosswalk.distanceMeters <= CROSSWALK_DISTANCE_M
        ) {
            alerts.add(
                ActiveAlert(
                    AlertKind.CROSSWALK_AHEAD, AlertLevel.WARNING,
                    "Pedestrian crossing ahead — slow down",
                    crosswalk.distanceMeters
                )
            )
        }

        // v3.1.0: speed limit. INFO while under the limit, WARNING once
        // GPS speed is more than the margin over it. Needs both an
        // active limit and a GPS fix; with either missing there is
        // simply no speed-limit alert.
        if (speedLimitKmh != null) {
            val overLimit = speedKmh.isFinite() &&
                speedKmh > speedLimitKmh + OVER_SPEED_MARGIN_KMH
            if (overLimit) {
                alerts.add(
                    ActiveAlert(
                        AlertKind.OVER_SPEED_LIMIT, AlertLevel.WARNING,
                        "Over speed limit", Float.NaN
                    )
                )
            } else {
                alerts.add(
                    ActiveAlert(
                        AlertKind.SPEED_LIMIT, AlertLevel.INFO,
                        "Speed limit $speedLimitKmh", Float.NaN
                    )
                )
            }
        }

        // Highest severity wins: CRITICAL > WARNING > INFO > NONE.
        val alertLevel = when {
            baseLevel == AlertLevel.CRITICAL -> AlertLevel.CRITICAL
            baseLevel == AlertLevel.WARNING ||
                alerts.any { it.level == AlertLevel.WARNING } ->
                AlertLevel.WARNING
            alerts.any { it.level == AlertLevel.INFO } -> AlertLevel.INFO
            else -> AlertLevel.NONE
        }
        val sortedAlerts = alerts.sortedByDescending { it.level.ordinal }
        maybeBeep(alertLevel)

        return SafetyState(
            detections = detections,
            primaryVehicle = primary,
            distanceMeters = distance,
            ttcSeconds = ttc,
            closingVelocityMs = closingVelocityEmaMs,
            alertLevel = alertLevel,
            alerts = sortedAlerts,
            ldwActive = ldwActive,
            drift = drift,
            thermalStatus = thermalStatus,
            thermalLabel = thermalLabel,
            throttleDivisor = throttleDivisor,
            activeSpeedLimitKmh = speedLimitKmh
        )
    }

    /** Throttled beeps: critical = short rapid beeps, warning = one beep. */
    private fun maybeBeep(level: AlertLevel) {
        if (level == AlertLevel.NONE || level == AlertLevel.INFO) {
            // INFO alerts are silent by design (presence-only, no action).
            lastAlertLevel = level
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
