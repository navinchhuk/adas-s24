package com.adas.s24

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import kotlin.math.max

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
 * Still rendered, all scaled from camera-frame pixels to view pixels:
 *  - one bounding box per detection with a "label 12.3m TTC 2.1s" chip
 *    (the primary in-path vehicle gets a red/amber box, others use
 *    their per-class colour);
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
        val speedLimitKmh: Int?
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
    private val pillRect = RectF()
    private val cardRect = RectF()
    private val edgeRect = RectF()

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
                speedLimitKmh = speedLimitKmh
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
        val lineColor = when (s.alertLevel) {
            AdasSafetyEngine.AlertLevel.CRITICAL -> criticalRed
            AdasSafetyEngine.AlertLevel.WARNING -> cautionAmber
            else -> teslaBlue
        }
        corridorPaint.color = when (s.alertLevel) {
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

    private fun drawDetections(
        canvas: Canvas,
        s: OverlayState,
        scaleX: Float,
        scaleY: Float
    ) {
        for (d in s.detections) {
            val isPrimary = d === s.primary
            boxPaint.color = when {
                isPrimary && s.alertLevel == AdasSafetyEngine.AlertLevel.CRITICAL ->
                    criticalRed
                isPrimary -> cautionAmber
                else -> ObjectDetector.colorFor(d.classId)
            }
            boxRect.set(
                d.rect.left * scaleX,
                d.rect.top * scaleY,
                d.rect.right * scaleX,
                d.rect.bottom * scaleY
            )
            canvas.drawRoundRect(boxRect, 6f * density, 6f * density, boxPaint)

            val distText = if (d.distanceMeters.isFinite()) {
                "%.1fm".format(d.distanceMeters)
            } else {
                "—"
            }
            val ttcText = if (d.ttcSeconds.isFinite()) {
                " TTC %.1fs".format(d.ttcSeconds)
            } else {
                ""
            }
            // Stop signs keep the unmissable STOP tag; traffic lights
            // show their classified state (v3.1.0) with a coloured dot;
            // everything else keeps the plain "Label 12.3m" chip.
            val label = when {
                d.classId == 11 -> "STOP — ${d.label} $distText$ttcText"
                d.classId == 9 && d.lightState != TrafficLightState.UNKNOWN -> {
                    val stateText = when (d.lightState) {
                        TrafficLightState.RED -> "Red light"
                        TrafficLightState.YELLOW -> "Yellow light"
                        TrafficLightState.GREEN -> "Green light"
                        TrafficLightState.UNKNOWN -> "Traffic light"
                    }
                    "$stateText $distText$ttcText"
                }
                else -> "${d.label} $distText$ttcText"
            }
            // A coloured dot leads the chip for a light with a known
            // state; the text shifts right to make room for it.
            val dotColor = when (d.lightState) {
                TrafficLightState.RED -> criticalRed
                TrafficLightState.YELLOW -> cautionAmber
                TrafficLightState.GREEN -> crosswalkGreen
                TrafficLightState.UNKNOWN -> null
            }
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
     */
    private fun drawAdasPill(canvas: Canvas, s: OverlayState) {
        val bgColor = when {
            s.alertLevel == AdasSafetyEngine.AlertLevel.CRITICAL -> criticalRed
            s.alertLevel == AdasSafetyEngine.AlertLevel.WARNING -> cautionAmber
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
     */
    private fun drawAlertCard(canvas: Canvas, s: OverlayState) {
        val topAlert = s.alerts.firstOrNull() ?: return
        if (s.alertLevel == AdasSafetyEngine.AlertLevel.NONE) return
        val edgeColor = when (s.alertLevel) {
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
