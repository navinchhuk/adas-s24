package com.adas.s24

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.os.SystemClock
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import kotlin.math.max
import kotlin.math.min

/**
 * Hardware-accelerated HUD overlay drawn on top of the CameraX preview.
 *
 * v3.0.0 — Tesla-inspired redesign. Everything v2 drew is still here,
 * restyled for a dark, minimal, Tesla-like driving visualisation:
 *  - a large GPS speed readout (thin numerals, "KM/H" beneath) as the
 *    visual anchor, top-left; "--" until the first GPS fix;
 *  - lane rendering as thin elegant lines with a subtle glow, over a
 *    faint translucent corridor band with crisp edges — Tesla blue when
 *    clear, amber on warning, red on critical;
 *  - bounding boxes as thin (2dp) rounded-corner outlines with small
 *    clean label chips (class + distance), no heavy fills; per-class
 *    colours are muted to sit quietly on the dark theme;
 *  - an "ADAS" pill, top-right, styled like an autopilot state
 *    indicator: Tesla blue when the system is active and healthy,
 *    grey when degraded (thermal throttling), red on a critical alert,
 *    amber on a warning;
 *  - a single alert card — a clean dark card with a coloured left edge
 *    (blue info / amber caution / red critical) and one clear line of
 *    text — floating just above the calibration panel so it never
 *    overlaps the sliders. (v2 drew the same message twice, top and
 *    bottom; v3 keeps the one card.)
 *  - telemetry (FPS, inference ms, backend, thermal badge, crosswalk
 *    distance) is kept in full, but in smaller, quieter muted type
 *    under the speed readout, with no background box.
 *
 * v3.1.0 — traffic-light state and speed-limit display.
 *  - Traffic lights now show their state: the COCO detector still
 *    finds the light, and TrafficLightStateDetector (OpenCV HSV
 *    colour analysis of the light's box) reports RED / YELLOW /
 *    GREEN / UNKNOWN. The chip shows "Red light" etc. with a coloured
 *    dot; a RED light within 30 m raises a "Red light ahead" warning.
 *  - Speed-limit signs are shown as a round Tesla-style chip next to
 *    the speed readout (white circle, red ring, black number) and the
 *    speed numerals turn red when GPS speed is 5+ km/h over the
 *    active limit. The limit itself comes from the dedicated sign
 *    model (see README); until it lands, the chip simply stays hidden.
 *
 * v3.2.0 — traffic lights made unmissable. Driving-distance
 * lights score 0.20–0.24 on the shipped model, just under the old
 * 0.25 threshold, so class 9 now uses a 0.18 threshold (see
 * ObjectDetector). And a prominent traffic-light panel sits under
 * the telemetry: a vertical three-lamp icon with the active lamp
 * lit plus a bold "RED LIGHT" / "GREEN LIGHT" label for the
 * nearest detected light, hidden when no light is detected. The
 * small box chip alone was too easy to miss at driving distance.
 *
 * v4.0.0 — Tesla-style clean vehicle display, calmer warnings.
 * On a busy road every car used to get a box plus a "Car 12.3m
 * TTC 2.1s" chip, and the banner flickered as alerts competed.
 * Now each vehicle is one clean car glyph (rounded body + darker
 * cabin/roof, one quiet steel blue-grey for all ordinary vehicles,
 * no text on the cars) and only the primary in-path vehicle is
 * highlighted — amber on WARNING, red with a thin outline on
 * CRITICAL — and it alone gets a small "12 m · 2.1 s" chip.
 * Persons are a small quiet dot. Stop signs keep their red box +
 * "STOP" chip and traffic lights keep their box + state chip and
 * the panel. Alerts are presentation-smoothed: a new top alert
 * only takes over after persisting ~400 ms, and once shown it is
 * held for at least 1.5 s, so the banner and pill stop flickering.
 * Detection and safety logic are unchanged — this is display only.
 *
 * Still rendered, all scaled from camera-frame pixels to view pixels:
 *  - one clean vehicle glyph per vehicle (the primary in-path
 *    vehicle highlighted, with the only distance/TTC chip), a
 *    small dot per person, a red box + "STOP" chip per stop sign
 *    and a box + state chip per traffic light;
 *  - pedestrian-crossing stripes as a muted-green striped polygon;
 *  - a dashed horizon line at the calibrated vanishing-point height.
 *
 * All state is set from [update], which copies the data under a lock and
 * calls [postInvalidate]; drawing never touches the camera thread.
 */
class AdasHudOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    private data class OverlayState(
        val detections: List<ObjectDetector.Detection>,
        val primary: ObjectDetector.Detection?,
        val lane: LaneDetector.LaneResult?,
        val crosswalk: CrosswalkDetector.CrosswalkResult?,
        val alerts: List<AdasSafetyEngine.ActiveAlert>,
        val fps: Float,
        val inferenceMs: Long,
        val backendLabel: String,
        val thermalLabel: String,
        val throttleDivisor: Int,
        val alertLevel: AdasSafetyEngine.AlertLevel,
        val frameWidth: Int,
        val frameHeight: Int,
        /** GPS speed in km/h; NaN when there is no fix yet. */
        val speedKmh: Float,
        /** True while the calibration panel is open — the alert card
         * floats higher so it never overlaps the sliders. */
        val panelOpen: Boolean,
        /** Active speed limit in km/h (v3.1.0); null when none is known. */
        val speedLimitKmh: Int?,
        /** v4.0.0 — alert presentation after smoothing (see [update]):
         * the single alert currently shown on the banner, and the
         * level the pill, corridor and primary glyph use. */
        val displayAlert: AdasSafetyEngine.ActiveAlert?,
        val displayLevel: AdasSafetyEngine.AlertLevel
    )

    private val lock = Any()
    private var state: OverlayState? = null

    private val density = resources.displayMetrics.density

    // Tesla palette from res/values/colors.xml.
    private val teslaBlue = ContextCompat.getColor(context, R.color.tesla_blue)
    private val cautionAmber =
        ContextCompat.getColor(context, R.color.hud_caution_amber)
    private val criticalRed =
        ContextCompat.getColor(context, R.color.hud_critical_red)
    private val stateGray = ContextCompat.getColor(context, R.color.hud_state_gray)
    private val textPrimary =
        ContextCompat.getColor(context, R.color.hud_text_primary)
    private val textMuted = ContextCompat.getColor(context, R.color.hud_text_muted)
    private val crosswalkGreen =
        ContextCompat.getColor(context, R.color.crosswalk_green)
    private val labelBgColor = ContextCompat.getColor(context, R.color.hud_label_bg)
    private val bannerBgColor = ContextCompat.getColor(context, R.color.hud_banner_bg)
    private val corridorFillBlue =
        ContextCompat.getColor(context, R.color.hud_corridor_fill)

    /** Big thin speed numerals, Tesla-style. */
    private val speedPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = textPrimary
        textSize = 76f * density
        typeface = Typeface.create("sans-serif-light", Typeface.NORMAL)
    }
    private val speedUnitPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = textMuted
        textSize = 15f * density
        typeface = Typeface.create("sans-serif", Typeface.NORMAL)
        letterSpacing = 0.14f
    }
    /** Quiet telemetry type under the speed readout. */
    private val telemetryPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = textMuted
        textSize = 13.5f * density
        style = Paint.Style.FILL
    }
    private val labelTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 14f * density
        style = Paint.Style.FILL
    }
    private val pillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 15f * density
        style = Paint.Style.FILL
        isFakeBoldText = true
        textAlign = Paint.Align.CENTER
    }
    private val labelBgPaint = Paint().apply { color = labelBgColor }
    private val boxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 2f * density
    }
    /** v4.0.0 — Tesla-style vehicle glyphs (see drawVehicleGlyph).
     * One quiet steel blue-grey for every ordinary vehicle; amber /
     * red only for the highlighted primary vehicle. */
    private val glyphBodyColor = Color.rgb(139, 154, 178)
    private val glyphCabinColor = Color.rgb(96, 110, 132)
    private val glyphOutlineColor = Color.rgb(88, 102, 126)
    private val glyphBodyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val glyphCabinPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val glyphOutlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.25f * density
    }
    /** v4.0.0 — persons are a small quiet dot in the muted person
     * colour from ObjectDetector (same value as CLASS_COLORS[0]). */
    private val personDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(217, 154, 91)
        style = Paint.Style.FILL
    }
    private val lanePaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.5f * density
        strokeCap = Paint.Cap.ROUND
    }
    /** Wide, very faint pass under the lane lines: the subtle glow. */
    private val laneGlowPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 9f * density
        strokeCap = Paint.Cap.ROUND
        alpha = 36
    }
    private val corridorPaint = Paint().apply { style = Paint.Style.FILL }
    private val crosswalkFillPaint = Paint().apply {
        style = Paint.Style.FILL
        color = Color.argb(70, 111, 175, 123)
    }
    private val crosswalkStrokePaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 2f * density
        color = crosswalkGreen
    }
    private val horizonPaint = Paint().apply {
        color = Color.argb(110, 255, 255, 255)
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        pathEffect = android.graphics.DashPathEffect(floatArrayOf(14f, 10f), 0f)
    }
    private val bannerTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 19f * density
        style = Paint.Style.FILL
    }
    private val bannerBgPaint = Paint().apply {
        style = Paint.Style.FILL
        color = bannerBgColor
    }
    private val bannerEdgePaint = Paint().apply { style = Paint.Style.FILL }
    private val pillBgPaint = Paint().apply { style = Paint.Style.FILL }
    /** Round speed-limit sign chip (v3.1.0): white disc, red ring,
     * black number — like a real limit sign and Tesla's limit icon. */
    private val signWhitePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }
    private val signRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(200, 30, 30)
        style = Paint.Style.STROKE
        strokeWidth = 4f * density
    }
    private val signNumberPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.BLACK
        style = Paint.Style.FILL
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }
    /** Coloured dot drawn in a traffic-light chip (v3.1.0). */
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    /** Prominent traffic-light panel (v3.2.0): dark housing, three
     * lamps with the active one lit, bold state label. */
    private val panelBgPaint = Paint().apply {
        color = Color.argb(205, 18, 18, 22)
    }
    private val lampDimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(66, 66, 70)
        style = Paint.Style.FILL
    }
    private val lampGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val lampPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val panelLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 21f * density
        style = Paint.Style.FILL
        isFakeBoldText = true
    }
    private val panelDistPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = textMuted
        textSize = 14f * density
        style = Paint.Style.FILL
    }

    private val corridorPath = Path()
    private val labelRect = RectF()
    private val boxRect = RectF()
    private val glyphRect = RectF()
    private val cabinRect = RectF()
    private val pillRect = RectF()
    private val cardRect = RectF()
    private val edgeRect = RectF()

    /**
     * v4.0.0 — alert presentation smoothing. The engine can flip
     * between competing alerts every frame on a busy road; the
     * banner and pill used to show that flicker. A new top alert
     * only takes over after it has persisted for [ALERT_PERSIST_MS],
     * and once shown an alert is held for at least [ALERT_MIN_HOLD_MS]
     * before it can be replaced. This is presentation only: the
     * engine's safety decisions and beeps are untouched, so a
     * genuine critical alert is never delayed by more than the
     * 400 ms persistence check. Timing uses
     * [SystemClock.elapsedRealtime]. [update] runs on the main
     * thread and these fields are only touched there, so they need
     * no extra locking; [onDraw] reads the smoothed values through
     * the copied [OverlayState].
     */
    private companion object {
        private const val ALERT_PERSIST_MS = 400L
        private const val ALERT_MIN_HOLD_MS = 1500L
    }

    private var displayedAlert: AdasSafetyEngine.ActiveAlert? = null
    private var displayedLevel: AdasSafetyEngine.AlertLevel =
        AdasSafetyEngine.AlertLevel.NONE
    private var pendingAlert: AdasSafetyEngine.ActiveAlert? = null
    private var pendingLevel: AdasSafetyEngine.AlertLevel =
        AdasSafetyEngine.AlertLevel.NONE
    private var pendingSinceMs: Long = 0L
    private var displayedSinceMs: Long = 0L
    private var smoothingInitialised: Boolean = false

    /** Alerts are "the same" for smoothing when kind, level and
     * message match. The pinhole distance estimate jitters every
     * frame and must not count as a change, or no alert would ever
     * survive the persistence check. */
    private fun sameAlert(
        a: AdasSafetyEngine.ActiveAlert?,
        b: AdasSafetyEngine.ActiveAlert?
    ): Boolean {
        if (a == null || b == null) return a == null && b == null
        return a.kind == b.kind && a.level == b.level && a.message == b.message
    }

    init {
        // Hardware layer: the overlay is redrawn every frame.
        setLayerType(LAYER_TYPE_HARDWARE, null)
    }

    fun update(
        safetyState: AdasSafetyEngine.SafetyState,
        laneResult: LaneDetector.LaneResult,
        fps: Float,
        inferenceMs: Long,
        backendLabel: String,
        frameWidth: Int,
        frameHeight: Int,
        crosswalk: CrosswalkDetector.CrosswalkResult? = null,
        speedKmh: Float = Float.NaN,
        panelOpen: Boolean = false,
        speedLimitKmh: Int? = null
    ) {
        // v4.0.0 — smooth the alert presentation before copying the
        // state. The raw top alert is safetyState.alerts.firstOrNull()
        // with safetyState.alertLevel; the banner, pill, corridor and
        // primary glyph all read the smoothed pair instead.
        val now = SystemClock.elapsedRealtime()
        val rawAlert = safetyState.alerts.firstOrNull()
        val rawLevel = safetyState.alertLevel
        if (!smoothingInitialised) {
            // First frame: show what is there immediately so the HUD
            // is never blank on start-up; every later change goes
            // through the persistence + hold rules below.
            displayedAlert = rawAlert
            displayedLevel = rawLevel
            displayedSinceMs = now
            smoothingInitialised = true
        } else if (!sameAlert(rawAlert, displayedAlert) ||
            rawLevel != displayedLevel
        ) {
            if (!sameAlert(rawAlert, pendingAlert) ||
                rawLevel != pendingLevel
            ) {
                // A different candidate arrived: restart its
                // persistence clock. A flickering candidate therefore
                // never promotes; the held alert keeps showing.
                pendingAlert = rawAlert
                pendingLevel = rawLevel
                pendingSinceMs = now
            }
            val persisted = now - pendingSinceMs >= ALERT_PERSIST_MS
            val held = now - displayedSinceMs >= ALERT_MIN_HOLD_MS
            if (persisted && held) {
                displayedAlert = rawAlert
                displayedLevel = rawLevel
                displayedSinceMs = now
                pendingAlert = null
            }
        } else {
            pendingAlert = null
        }
        synchronized(lock) {
            state = OverlayState(
                detections = safetyState.detections.toList(),
                primary = safetyState.primaryVehicle,
                lane = laneResult,
                crosswalk = crosswalk,
                alerts = safetyState.alerts.toList(),
                fps = fps,
                inferenceMs = inferenceMs,
                backendLabel = backendLabel,
                thermalLabel = safetyState.thermalLabel,
                throttleDivisor = safetyState.throttleDivisor,
                alertLevel = safetyState.alertLevel,
                frameWidth = frameWidth,
                frameHeight = frameHeight,
                speedKmh = speedKmh,
                panelOpen = panelOpen,
                speedLimitKmh = speedLimitKmh,
                displayAlert = displayedAlert,
                displayLevel = displayedLevel
            )
        }
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val s = synchronized(lock) { state } ?: return
        if (s.frameWidth <= 0 || s.frameHeight <= 0) return
        val scaleX = width.toFloat() / s.frameWidth
        val scaleY = height.toFloat() / s.frameHeight

        drawLaneCorridor(canvas, s, scaleX, scaleY)
        drawCrosswalk(canvas, s, scaleX, scaleY)
        drawDetections(canvas, s, scaleX, scaleY)
        drawHorizon(canvas, s)
        drawSpeed(canvas, s)
        drawSpeedLimitChip(canvas, s)
        drawTelemetry(canvas, s)
        drawTrafficLightPanel(canvas, s)
        drawAdasPill(canvas, s)
        drawAlertCard(canvas, s)
    }

    /** Thin glowing lane lines over a faint corridor band. */
    private fun drawLaneCorridor(
        canvas: Canvas,
        s: OverlayState,
        scaleX: Float,
        scaleY: Float
    ) {
        val lane = s.lane ?: return
        // v4.0.0: the corridor follows the SMOOTHED level, like the
        // pill and banner, so it stops flashing with every frame.
        val lineColor = when (s.displayLevel) {
            AdasSafetyEngine.AlertLevel.CRITICAL -> criticalRed
            AdasSafetyEngine.AlertLevel.WARNING -> cautionAmber
            else -> teslaBlue
        }
        corridorPaint.color = when (s.displayLevel) {
            AdasSafetyEngine.AlertLevel.CRITICAL ->
                Color.argb(26, 229, 72, 77)
            AdasSafetyEngine.AlertLevel.WARNING ->
                Color.argb(26, 245, 165, 36)
            else -> corridorFillBlue
        }
        lanePaint.color = lineColor
        laneGlowPaint.color = lineColor

        val left = lane.left
        val right = lane.right
        if (left != null && right != null) {
            corridorPath.reset()
            corridorPath.moveTo(left.bottom.x * scaleX, left.bottom.y * scaleY)
            corridorPath.lineTo(left.top.x * scaleX, left.top.y * scaleY)
            corridorPath.lineTo(right.top.x * scaleX, right.top.y * scaleY)
            corridorPath.lineTo(right.bottom.x * scaleX, right.bottom.y * scaleY)
            corridorPath.close()
            canvas.drawPath(corridorPath, corridorPaint)
        }
        // Glow pass first, then the crisp thin line on top.
        for (paint in arrayOf(laneGlowPaint, lanePaint)) {
            left?.let {
                canvas.drawLine(
                    it.bottom.x * scaleX, it.bottom.y * scaleY,
                    it.top.x * scaleX, it.top.y * scaleY, paint
                )
            }
            right?.let {
                canvas.drawLine(
                    it.bottom.x * scaleX, it.bottom.y * scaleY,
                    it.top.x * scaleX, it.top.y * scaleY, paint
                )
            }
        }
    }

    /** Muted-green striped polygon across the road for a detected crossing. */
    private fun drawCrosswalk(
        canvas: Canvas,
        s: OverlayState,
        scaleX: Float,
        scaleY: Float
    ) {
        val crosswalk = s.crosswalk ?: return
        if (!crosswalk.present || crosswalk.stripes.isEmpty()) return
        for (stripe in crosswalk.stripes) {
            boxRect.set(
                stripe.left * scaleX,
                stripe.top * scaleY,
                stripe.right * scaleX,
                stripe.bottom * scaleY
            )
            canvas.drawRect(boxRect, crosswalkFillPaint)
            canvas.drawRect(boxRect, crosswalkStrokePaint)
        }
    }

    /**
     * v4.0.0 — Tesla-style vehicle display. Every vehicle is one
     * clean glyph, no text on the cars: a rounded car silhouette
     * (body + darker cabin/roof) in a single quiet steel blue-grey
     * for all ordinary vehicles, sized to the detection box. Only
     * the primary in-path vehicle is highlighted — amber on WARNING,
     * red with a thin outline on CRITICAL — and it alone gets a
     * small distance/TTC chip. Persons are a small quiet dot. Stop
     * signs keep their red box + "STOP" chip and traffic lights
     * keep their box + state chip (see below); those are the only
     * chips left on the road.
     */
    private fun drawDetections(
        canvas: Canvas,
        s: OverlayState,
        scaleX: Float,
        scaleY: Float
    ) {
        for (d in s.detections) {
            val isPrimary = d === s.primary
            boxRect.set(
                d.rect.left * scaleX,
                d.rect.top * scaleY,
                d.rect.right * scaleX,
                d.rect.bottom * scaleY
            )
            when (d.classId) {
                11 -> drawStopSign(canvas, d)
                9 -> drawTrafficLightBox(canvas, d)
                0 -> drawPersonMarker(canvas)
                1, 2, 3, 5, 7 -> drawVehicleGlyph(canvas, s, d, isPrimary)
                else -> Unit // ROAD_CLASSES only; nothing else reaches here.
            }
        }
    }

    /** Pinhole distance text, or "—" when it is not finite. */
    private fun distanceText(d: ObjectDetector.Detection): String =
        if (d.distanceMeters.isFinite()) "%.1fm".format(d.distanceMeters) else "—"

    /** TTC text, or "" when it is not finite. */
    private fun ttcText(d: ObjectDetector.Detection): String =
        if (d.ttcSeconds.isFinite()) " TTC %.1fs".format(d.ttcSeconds) else ""

    /**
     * Small dark chip with white text, anchored above [boxRect],
     * with an optional coloured dot leading the text (traffic
     * lights). Shared by the stop-sign chip, the traffic-light chip
     * and the primary vehicle's distance/TTC chip — the only three
     * chips left in v4.0.0.
     */
    private fun drawChip(canvas: Canvas, label: String, dotColor: Int?) {
        val dotOffset = if (dotColor != null) 16f * density else 0f
        val textWidth = labelTextPaint.measureText(label) + dotOffset
        val chipHeight = 24f * density
        val chipTop = max(0f, boxRect.top - chipHeight - 4f * density)
        labelRect.set(
            boxRect.left,
            chipTop,
            boxRect.left + textWidth + 14f * density,
            chipTop + chipHeight
        )
        canvas.drawRoundRect(labelRect, 8f * density, 8f * density, labelBgPaint)
        if (dotColor != null) {
            dotPaint.color = dotColor
            canvas.drawCircle(
                boxRect.left + 13f * density,
                chipTop + chipHeight / 2f,
                5f * density,
                dotPaint
            )
        }
        canvas.drawText(
            label,
            boxRect.left + 7f * density + dotOffset,
            chipTop + chipHeight * 0.68f,
            labelTextPaint
        )
    }

    /** Stop signs keep their unmissable red box + "STOP" chip. */
    private fun drawStopSign(canvas: Canvas, d: ObjectDetector.Detection) {
        boxPaint.color = ObjectDetector.colorFor(d.classId)
        canvas.drawRoundRect(boxRect, 6f * density, 6f * density, boxPaint)
        drawChip(canvas, "STOP — ${d.label} ${distanceText(d)}${ttcText(d)}", null)
    }

    /** Traffic lights keep their box + state chip (v3.1.0); the
     * prominent panel (v3.2.0) is drawn separately. */
    private fun drawTrafficLightBox(canvas: Canvas, d: ObjectDetector.Detection) {
        boxPaint.color = ObjectDetector.colorFor(d.classId)
        canvas.drawRoundRect(boxRect, 6f * density, 6f * density, boxPaint)
        val stateText = when (d.lightState) {
            TrafficLightState.RED -> "Red light"
            TrafficLightState.YELLOW -> "Yellow light"
            TrafficLightState.GREEN -> "Green light"
            TrafficLightState.UNKNOWN -> "Traffic light"
        }
        val dotColor = when (d.lightState) {
            TrafficLightState.RED -> criticalRed
            TrafficLightState.YELLOW -> cautionAmber
            TrafficLightState.GREEN -> crosswalkGreen
            TrafficLightState.UNKNOWN -> null
        }
        drawChip(
            canvas,
            "$stateText ${distanceText(d)}${ttcText(d)}",
            dotColor
        )
    }

    /** Persons are a small quiet dot at the centre of the box —
     * enough to see them, nothing to read. */
    private fun drawPersonMarker(canvas: Canvas) {
        val r = (min(boxRect.width(), boxRect.height()) * 0.14f)
            .coerceIn(4f * density, 9f * density)
        canvas.drawCircle(boxRect.centerX(), boxRect.centerY(), r, personDotPaint)
    }

    /**
     * One clean car glyph per vehicle: a rounded body with a darker
     * cabin/roof, centred on the detection box. Cars fill most of
     * the box; buses and trucks read longer through a long roof
     * band; motorcycles and bicycles are drawn narrower. The shape
     * is deliberately simple — body + cabin + thin outline — so it
     * stays readable on distant cars only a few dozen pixels wide.
     * Only the primary vehicle is coloured: amber on WARNING, red
     * with a thin red outline on CRITICAL, and it alone gets a
     * small "12 m · 2.1 s" chip above the glyph.
     */
    private fun drawVehicleGlyph(
        canvas: Canvas,
        s: OverlayState,
        d: ObjectDetector.Detection,
        isPrimary: Boolean
    ) {
        val boxW = boxRect.width()
        val boxH = boxRect.height()
        val cx = boxRect.centerX()
        val cy = boxRect.centerY()
        // Body width, cabin width, cabin height, cabin top offset —
        // all as fractions of the detection box.
        val (bodyWFrac, cabinWFrac, cabinHFrac, cabinTopFrac) =
            when (d.classId) {
                5, 7 -> floatArrayOf(0.96f, 0.80f, 0.62f, 0.08f)
                1, 3 -> floatArrayOf(0.52f, 0.66f, 0.40f, 0.10f)
                else -> floatArrayOf(0.94f, 0.62f, 0.42f, 0.10f)
            }
        val bodyW = boxW * bodyWFrac
        val bodyH = boxH * 0.96f
        val bodyR = min(bodyW, bodyH) * 0.20f
        glyphRect.set(
            cx - bodyW / 2f, cy - bodyH / 2f,
            cx + bodyW / 2f, cy + bodyH / 2f
        )
        val cabinW = bodyW * cabinWFrac
        val cabinH = bodyH * cabinHFrac
        val cabinR = min(cabinW, cabinH) * 0.28f
        cabinRect.set(
            cx - cabinW / 2f,
            glyphRect.top + bodyH * cabinTopFrac,
            cx + cabinW / 2f,
            glyphRect.top + bodyH * cabinTopFrac + cabinH
        )
        val (bodyColor, cabinColor) = when {
            isPrimary && s.displayLevel == AdasSafetyEngine.AlertLevel.CRITICAL ->
                criticalRed to Color.rgb(170, 40, 45)
            isPrimary && s.displayLevel == AdasSafetyEngine.AlertLevel.WARNING ->
                cautionAmber to Color.rgb(198, 128, 25)
            else -> glyphBodyColor to glyphCabinColor
        }
        glyphBodyPaint.color = bodyColor
        canvas.drawRoundRect(glyphRect, bodyR, bodyR, glyphBodyPaint)
        glyphCabinPaint.color = cabinColor
        canvas.drawRoundRect(cabinRect, cabinR, cabinR, glyphCabinPaint)
        if (isPrimary &&
            s.displayLevel == AdasSafetyEngine.AlertLevel.CRITICAL
        ) {
            glyphOutlinePaint.color = criticalRed
            glyphOutlinePaint.strokeWidth = 2.5f * density
        } else {
            glyphOutlinePaint.color = glyphOutlineColor
            glyphOutlinePaint.strokeWidth = 1.25f * density
        }
        canvas.drawRoundRect(glyphRect, bodyR, bodyR, glyphOutlinePaint)
        if (isPrimary) drawPrimaryChip(canvas, d)
    }

    /** The primary vehicle alone gets a distance/TTC chip. */
    private fun drawPrimaryChip(canvas: Canvas, d: ObjectDetector.Detection) {
        val parts = ArrayList<String>(2)
        if (d.distanceMeters.isFinite()) parts.add("%.0f m".format(d.distanceMeters))
        if (d.ttcSeconds.isFinite()) parts.add("%.1f s".format(d.ttcSeconds))
        if (parts.isEmpty()) return
        drawChip(canvas, parts.joinToString(" · "), null)
    }

    private fun drawHorizon(canvas: Canvas, s: OverlayState) {
        val lane = s.lane ?: return
        val y = lane.horizonY * height
        canvas.drawLine(0f, y, width.toFloat(), y, horizonPaint)
    }

    /**
     * The visual anchor, top-left: large thin speed numerals with
     * "KM/H" in small caps beneath. "--" until the first GPS fix.
     * The numerals turn red when GPS speed is 5+ km/h over the active
     * speed limit (v3.1.0), matching the safety engine's margin.
     */
    private fun drawSpeed(canvas: Canvas, s: OverlayState) {
        val text = if (s.speedKmh.isFinite()) {
            "%.0f".format(s.speedKmh)
        } else {
            "--"
        }
        val overLimit = s.speedLimitKmh != null && s.speedKmh.isFinite() &&
            s.speedKmh > s.speedLimitKmh + AdasSafetyEngine.OVER_SPEED_MARGIN_KMH
        speedPaint.color = if (overLimit) criticalRed else textPrimary
        val x = 16f * density
        val numberBaseline = 16f * density + 76f * density * 0.78f
        canvas.drawText(text, x, numberBaseline, speedPaint)
        canvas.drawText("KM/H", x, numberBaseline + 26f * density, speedUnitPaint)
    }

    /**
     * Round speed-limit sign (v3.1.0) to the right of the speed readout:
     * a white disc with a red ring and the limit in black, like a real
     * limit sign and Tesla's limit icon. Hidden when no limit is active
     * (the sign model has not seen one yet). The number shrinks for
     * three-digit limits so "120" still fits inside the ring.
     */
    private fun drawSpeedLimitChip(canvas: Canvas, s: OverlayState) {
        val limit = s.speedLimitKmh ?: return
        val speedText = if (s.speedKmh.isFinite()) {
            "%.0f".format(s.speedKmh)
        } else {
            "--"
        }
        val speedWidth = speedPaint.measureText(speedText)
        val radius = 27f * density
        val cx = 16f * density + speedWidth + 16f * density + radius
        val cy = 16f * density + 76f * density * 0.39f
        canvas.drawCircle(cx, cy, radius, signWhitePaint)
        canvas.drawCircle(cx, cy, radius - 2f * density, signRingPaint)
        signNumberPaint.textSize =
            (if (limit >= 100) 19f else 24f) * density
        canvas.drawText(
            limit.toString(),
            cx,
            cy + signNumberPaint.textSize * 0.35f,
            signNumberPaint
        )
    }

    /** Quiet telemetry under the speed readout — no background box. */
    private fun drawTelemetry(canvas: Canvas, s: OverlayState) {
        val throttle = if (s.throttleDivisor > 1) {
            " · THROTTLE 1/${s.throttleDivisor}"
        } else {
            ""
        }
        val lines = ArrayList<String>(3)
        lines.add("FPS %.1f · INF %d ms".format(s.fps, s.inferenceMs))
        lines.add("${s.backendLabel} · ${s.thermalLabel}$throttle")
        val crosswalk = s.crosswalk
        if (crosswalk != null && crosswalk.present &&
            crosswalk.distanceMeters.isFinite()
        ) {
            lines.add("CROSSWALK %.1fm".format(crosswalk.distanceMeters))
        }
        var y = 16f * density + 76f * density * 0.78f + 26f * density + 30f * density
        for (line in lines) {
            canvas.drawText(line, 16f * density, y, telemetryPaint)
            y += 21f * density
        }
    }

    /**
     * Prominent traffic-light panel (v3.2.0) for the NEAREST detected
     * light: a vertical three-lamp icon (red top, yellow middle,
     * green bottom — the active lamp lit, with a glow) plus a bold
     * state label and the distance. It sits top-left under the
     * telemetry block, clear of the speed readout, the ADAS pill,
     * the alert card and the bottom status line. Hidden entirely
     * when no light is detected, so it never shows a stale state;
     * a light whose state is UNKNOWN still shows the housing with
     * no lamp lit and a plain "TRAFFIC LIGHT" label, so the driver
     * at least sees that a light was detected.
     */
    private fun drawTrafficLightPanel(canvas: Canvas, s: OverlayState) {
        val light = s.detections
            .filter { it.classId == 9 }
            .minByOrNull {
                if (it.distanceMeters.isFinite()) it.distanceMeters
                else Float.MAX_VALUE
            } ?: return
        val litColor = when (light.lightState) {
            TrafficLightState.RED -> criticalRed
            TrafficLightState.YELLOW -> cautionAmber
            TrafficLightState.GREEN -> crosswalkGreen
            TrafficLightState.UNKNOWN -> null
        }
        val label = when (light.lightState) {
            TrafficLightState.RED -> "RED LIGHT"
            TrafficLightState.YELLOW -> "YELLOW LIGHT"
            TrafficLightState.GREEN -> "GREEN LIGHT"
            TrafficLightState.UNKNOWN -> "TRAFFIC LIGHT"
        }
        // Below the telemetry block: speed numerals (~76dp) + "KM/H"
        // + 30dp gap + up to three 21dp telemetry lines + 14dp gap.
        val top = (16f + 76f * 0.78f + 26f + 30f + 21f * 3f + 14f) * density
        val left = 16f * density
        val housingW = 40f * density
        val housingH = 92f * density
        canvas.drawRoundRect(
            left, top, left + housingW, top + housingH,
            10f * density, 10f * density, panelBgPaint
        )
        val cx = left + housingW / 2f
        val lampR = 10f * density
        val lamps = listOf(
            top + housingH * 0.20f to criticalRed,
            top + housingH * 0.50f to cautionAmber,
            top + housingH * 0.80f to crosswalkGreen
        )
        for ((cy, color) in lamps) {
            if (litColor != null && litColor == color) {
                lampGlowPaint.color = color
                lampGlowPaint.alpha = 70
                canvas.drawCircle(cx, cy, lampR + 6f * density, lampGlowPaint)
                lampPaint.color = color
                canvas.drawCircle(cx, cy, lampR, lampPaint)
            } else {
                canvas.drawCircle(cx, cy, lampR, lampDimPaint)
            }
        }
        val labelX = left + housingW + 12f * density
        panelLabelPaint.color = litColor ?: Color.WHITE
        canvas.drawText(label, labelX, top + housingH * 0.42f, panelLabelPaint)
        if (light.distanceMeters.isFinite()) {
            canvas.drawText(
                "%.0f m ahead".format(light.distanceMeters),
                labelX, top + housingH * 0.74f, panelDistPaint
            )
        }
    }

    /**
     * "ADAS" pill, top-right, like an autopilot state indicator:
     * Tesla blue when active and healthy, grey when degraded (thermal
     * throttling), amber on a warning, red on a critical alert.
     * v4.0.0: it follows the SMOOTHED level, so it stops flashing
     * when the engine flips between competing alerts.
     */
    private fun drawAdasPill(canvas: Canvas, s: OverlayState) {
        val bgColor = when {
            s.displayLevel == AdasSafetyEngine.AlertLevel.CRITICAL -> criticalRed
            s.displayLevel == AdasSafetyEngine.AlertLevel.WARNING -> cautionAmber
            s.throttleDivisor > 1 -> stateGray
            else -> teslaBlue
        }
        val text = "ADAS"
        val textWidth = pillTextPaint.measureText(text)
        val pillWidth = textWidth + 30f * density
        val pillHeight = 34f * density
        val right = width - 14f * density
        val top = 14f * density
        pillRect.set(right - pillWidth, top, right, top + pillHeight)
        pillBgPaint.color = bgColor
        canvas.drawRoundRect(pillRect, pillHeight / 2f, pillHeight / 2f, pillBgPaint)
        canvas.drawText(
            text,
            pillRect.centerX(),
            top + pillHeight * 0.68f,
            pillTextPaint
        )
    }

    /**
     * The single alert card: a clean dark card with a coloured left edge
     * (blue info / amber caution / red critical) and one clear line of
     * text. It floats just above the bottom edge — 240dp up when the
     * calibration panel is hidden, 300dp up while the panel is open —
     * and never overlaps the sliders.
     *
     * v4.0.0: the card shows the SMOOTHED alert (see [update]) — a
     * new alert only takes over after persisting ~400 ms, and once
     * shown it is held for at least 1.5 s — so the banner no longer
     * flickers between competing alerts on a busy road.
     */
    private fun drawAlertCard(canvas: Canvas, s: OverlayState) {
        val topAlert = s.displayAlert ?: return
        if (s.displayLevel == AdasSafetyEngine.AlertLevel.NONE) return
        val edgeColor = when (s.displayLevel) {
            AdasSafetyEngine.AlertLevel.CRITICAL -> criticalRed
            AdasSafetyEngine.AlertLevel.WARNING -> cautionAmber
            else -> teslaBlue
        }
        val cardWidth = width * 0.72f
        val cardHeight = 54f * density
        val cardLeft = (width - cardWidth) / 2f
        // Panel is ~250dp tall when open (sliders + Done); the card
        // floats above it. When hidden, 240dp clears the bottom corner
        // controls (status text, gear button).
        val cardBottom = height - (if (s.panelOpen) 300f else 240f) * density
        val cardTop = cardBottom - cardHeight
        cardRect.set(cardLeft, cardTop, cardLeft + cardWidth, cardBottom)
        canvas.drawRoundRect(cardRect, 12f * density, 12f * density, bannerBgPaint)

        // Coloured left edge, clipped to the card's rounded bounds.
        val edgeWidth = 5f * density
        val saveCount = canvas.save()
        canvas.clipRect(cardRect)
        edgeRect.set(cardLeft, cardTop, cardLeft + edgeWidth, cardBottom)
        bannerEdgePaint.color = edgeColor
        canvas.drawRect(edgeRect, bannerEdgePaint)
        canvas.restoreToCount(saveCount)

        canvas.drawText(
            topAlert.message,
            cardLeft + 22f * density,
            cardTop + cardHeight * 0.66f,
            bannerTextPaint
        )
    }
}
