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
        val panelOpen: Boolean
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
        panelOpen: Boolean = false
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
                panelOpen = panelOpen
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
        drawTelemetry(canvas, s)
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
            // Stop signs keep the unmissable STOP tag; everything else
            // keeps the plain "Label 12.3m" chip.
            val label = if (d.classId == 11) {
                "STOP — ${d.label} $distText$ttcText"
            } else {
                "${d.label} $distText$ttcText"
            }
            val textWidth = labelTextPaint.measureText(label)
            val chipHeight = 24f * density
            val chipTop = max(0f, boxRect.top - chipHeight - 4f * density)
            labelRect.set(
                boxRect.left,
                chipTop,
                boxRect.left + textWidth + 14f * density,
                chipTop + chipHeight
            )
            canvas.drawRoundRect(labelRect, 8f * density, 8f * density, labelBgPaint)
            canvas.drawText(
                label,
                boxRect.left + 7f * density,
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
     */
    private fun drawSpeed(canvas: Canvas, s: OverlayState) {
        val text = if (s.speedKmh.isFinite()) {
            "%.0f".format(s.speedKmh)
        } else {
            "--"
        }
        val x = 16f * density
        val numberBaseline = 16f * density + 76f * density * 0.78f
        canvas.drawText(text, x, numberBaseline, speedPaint)
        canvas.drawText("KM/H", x, numberBaseline + 26f * density, speedUnitPaint)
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
