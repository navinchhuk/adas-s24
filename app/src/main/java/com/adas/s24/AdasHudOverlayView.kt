package com.adas.s24

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat
import kotlin.math.max

/**
 * Hardware-accelerated HUD overlay drawn on top of the CameraX preview.
 *
 * v2.0.0 refresh — everything from v1 is kept, plus:
 *  - per-class box colours from [ObjectDetector.colorFor] (car blue,
 *    person orange, bus/truck purple, traffic light amber, stop sign
 *    red); stop-sign boxes carry a "STOP" tag;
 *  - pedestrian-crossing stripes drawn as a green striped polygon
 *    across the road (from [CrosswalkDetector]);
 *  - a top-right status pill: OK (green) / INFO (blue) / CAUTION
 *    (amber) / CRITICAL (red);
 *  - a bottom alert banner above the calibration panel showing the
 *    highest-priority alert message in plain text;
 *  - larger, more readable distance/TTC tags (18sp, taller label chips).
 *
 * Still rendered, all scaled from camera-frame pixels to view pixels:
 *  - the lane corridor as a translucent polygon (green = clear,
 *    amber = warning, red = critical), plus the smoothed lane lines;
 *  - one bounding box per detection with a "label 12.3m TTC 2.1s" tag
 *    (the primary in-path vehicle gets a red/amber box, others use
 *    their per-class colour);
 *  - top-left telemetry: FPS, inference latency (ms), backend, thermal
 *    badge and throttle state (plus a crosswalk line when one is seen);
 *  - a centre alert banner when the safety engine reports a warning or
 *    a critical collision alert;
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
        val frameHeight: Int
    )

    private val lock = Any()
    private var state: OverlayState? = null

    private val density = resources.displayMetrics.density

    // Palette from res/values/colors.xml.
    private val okGreen = ContextCompat.getColor(context, R.color.hud_ok_green)
    private val cautionAmber = ContextCompat.getColor(context, R.color.hud_caution_amber)
    private val criticalRed = ContextCompat.getColor(context, R.color.hud_critical_red)
    private val infoBlue = ContextCompat.getColor(context, R.color.hud_info_blue)
    private val crosswalkGreen =
        ContextCompat.getColor(context, R.color.crosswalk_green)
    private val labelBgColor = ContextCompat.getColor(context, R.color.hud_label_bg)
    private val telemetryBgColor =
        ContextCompat.getColor(context, R.color.hud_telemetry_bg)
    private val bannerBgCritical =
        ContextCompat.getColor(context, R.color.hud_banner_bg_critical)
    private val bannerBgWarning =
        ContextCompat.getColor(context, R.color.hud_banner_bg_warning)
    private val bannerBgInfo =
        ContextCompat.getColor(context, R.color.hud_banner_bg_info)

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 18f * density
        style = Paint.Style.FILL
    }
    private val pillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 17f * density
        style = Paint.Style.FILL
        isFakeBoldText = true
        textAlign = Paint.Align.CENTER
    }
    private val labelBgPaint = Paint().apply { color = labelBgColor }
    private val telemetryBgPaint = Paint().apply { color = telemetryBgColor }
    private val boxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 3.5f * density
    }
    private val lanePaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 5f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val corridorPaint = Paint().apply { style = Paint.Style.FILL }
    private val crosswalkFillPaint = Paint().apply {
        style = Paint.Style.FILL
        color = Color.argb(110, 76, 175, 80)
    }
    private val crosswalkStrokePaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * density
        color = crosswalkGreen
    }
    private val horizonPaint = Paint().apply {
        color = Color.argb(160, 255, 255, 255)
        style = Paint.Style.STROKE
        strokeWidth = 2f * density
        pathEffect = android.graphics.DashPathEffect(floatArrayOf(18f, 14f), 0f)
    }
    private val bannerPaint = Paint().apply {
        color = Color.WHITE
        textSize = 30f * density
        style = Paint.Style.FILL
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }
    private val bannerBgPaint = Paint().apply { style = Paint.Style.FILL }
    private val bottomBannerTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 20f * density
        style = Paint.Style.FILL
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }
    private val pillBgPaint = Paint().apply { style = Paint.Style.FILL }

    private val corridorPath = Path()
    private val labelRect = RectF()
    private val boxRect = RectF()
    private val pillRect = RectF()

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
        crosswalk: CrosswalkDetector.CrosswalkResult? = null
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
                frameHeight = frameHeight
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
        drawTelemetry(canvas, s)
        drawStatusPill(canvas, s)
        drawAlertBanner(canvas, s)
        drawBottomBanner(canvas, s)
    }

    private fun drawLaneCorridor(
        canvas: Canvas,
        s: OverlayState,
        scaleX: Float,
        scaleY: Float
    ) {
        val lane = s.lane ?: return
        val (r, g, b) = when (s.alertLevel) {
            AdasSafetyEngine.AlertLevel.CRITICAL -> Triple(244, 67, 54)
            AdasSafetyEngine.AlertLevel.WARNING -> Triple(255, 152, 0)
            // INFO and NONE both read as "road clear".
            else -> Triple(76, 175, 80)
        }
        corridorPaint.color = Color.argb(70, r, g, b)
        lanePaint.color = Color.argb(230, r, g, b)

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
        left?.let {
            canvas.drawLine(
                it.bottom.x * scaleX, it.bottom.y * scaleY,
                it.top.x * scaleX, it.top.y * scaleY, lanePaint
            )
        }
        right?.let {
            canvas.drawLine(
                it.bottom.x * scaleX, it.bottom.y * scaleY,
                it.top.x * scaleX, it.top.y * scaleY, lanePaint
            )
        }
    }

    /** Green striped polygon across the road for a detected crossing. */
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
            canvas.drawRect(boxRect, boxPaint)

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
            // Stop signs get an unmissable STOP tag; traffic lights and
            // everything else keep the plain "Label 12.3m" tag.
            val label = if (d.classId == 11) {
                "STOP — ${d.label} $distText$ttcText"
            } else {
                "${d.label} $distText$ttcText"
            }
            val textWidth = textPaint.measureText(label)
            val labelTop = max(0f, boxRect.top - 34f * density)
            labelRect.set(
                boxRect.left,
                labelTop,
                boxRect.left + textWidth + 14f * density,
                labelTop + 30f * density
            )
            canvas.drawRect(labelRect, labelBgPaint)
            canvas.drawText(
                label,
                boxRect.left + 7f * density,
                labelTop + 22f * density,
                textPaint
            )
        }
    }

    private fun drawHorizon(canvas: Canvas, s: OverlayState) {
        val lane = s.lane ?: return
        val y = lane.horizonY * height
        canvas.drawLine(0f, y, width.toFloat(), y, horizonPaint)
    }

    private fun drawTelemetry(canvas: Canvas, s: OverlayState) {
        val throttle = if (s.throttleDivisor > 1) {
            " THROTTLE 1/${s.throttleDivisor}"
        } else {
            ""
        }
        val lines = ArrayList<String>(3)
        lines.add("FPS %.1f   INF %d ms".format(s.fps, s.inferenceMs))
        lines.add("${s.backendLabel}   THERMAL ${s.thermalLabel}$throttle")
        val crosswalk = s.crosswalk
        if (crosswalk != null && crosswalk.present &&
            crosswalk.distanceMeters.isFinite()
        ) {
            lines.add("CROSSWALK %.1fm".format(crosswalk.distanceMeters))
        }
        var y = 34f * density
        val maxWidth = lines.maxOf { textPaint.measureText(it) }
        canvas.drawRect(
            8f * density, 8f * density,
            8f * density + maxWidth + 16f * density,
            y + lines.size * 26f * density,
            telemetryBgPaint
        )
        for (line in lines) {
            canvas.drawText(line, 16f * density, y, textPaint)
            y += 26f * density
        }
    }

    /** Top-right status pill: OK / INFO / CAUTION / CRITICAL. */
    private fun drawStatusPill(canvas: Canvas, s: OverlayState) {
        val (text, bgColor) = when (s.alertLevel) {
            AdasSafetyEngine.AlertLevel.CRITICAL -> "CRITICAL" to criticalRed
            AdasSafetyEngine.AlertLevel.WARNING -> "CAUTION" to cautionAmber
            AdasSafetyEngine.AlertLevel.INFO -> "INFO" to infoBlue
            else -> "OK" to okGreen
        }
        val textWidth = pillTextPaint.measureText(text)
        val pillWidth = textWidth + 28f * density
        val pillHeight = 36f * density
        val right = width - 10f * density
        val top = 10f * density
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

    private fun drawAlertBanner(canvas: Canvas, s: OverlayState) {
        // Highest-priority alert message; falls back to the generic
        // collision/caution text when the alert list is empty.
        val topAlert = s.alerts.firstOrNull()
        val text = when (s.alertLevel) {
            AdasSafetyEngine.AlertLevel.CRITICAL ->
                topAlert?.message?.uppercase() ?: "!! COLLISION WARNING !!"
            AdasSafetyEngine.AlertLevel.WARNING ->
                topAlert?.message?.uppercase() ?: "CAUTION"
            AdasSafetyEngine.AlertLevel.INFO ->
                topAlert?.message?.uppercase() ?: "INFO"
            else -> return
        }
        val bgColor = when (s.alertLevel) {
            AdasSafetyEngine.AlertLevel.CRITICAL -> bannerBgCritical
            AdasSafetyEngine.AlertLevel.WARNING -> bannerBgWarning
            else -> bannerBgInfo
        }
        bannerBgPaint.color = bgColor
        val bannerTop = height * 0.10f
        val bannerHeight = 52f * density
        canvas.drawRect(0f, bannerTop, width.toFloat(), bannerTop + bannerHeight, bannerBgPaint)
        canvas.drawText(text, width / 2f, bannerTop + bannerHeight * 0.68f, bannerPaint)
    }

    /**
     * Bottom alert banner: the top alert's message in plain text, drawn
     * just above the calibration panel (which is ~200dp tall, so the
     * banner sits 240dp above the bottom edge).
     */
    private fun drawBottomBanner(canvas: Canvas, s: OverlayState) {
        val topAlert = s.alerts.firstOrNull() ?: return
        if (s.alertLevel == AdasSafetyEngine.AlertLevel.NONE) return
        val bgColor = when (s.alertLevel) {
            AdasSafetyEngine.AlertLevel.CRITICAL -> bannerBgCritical
            AdasSafetyEngine.AlertLevel.WARNING -> bannerBgWarning
            else -> bannerBgInfo
        }
        bannerBgPaint.color = bgColor
        val bannerHeight = 44f * density
        val bannerBottom = height - 240f * density
        val bannerTop = bannerBottom - bannerHeight
        canvas.drawRect(0f, bannerTop, width.toFloat(), bannerBottom, bannerBgPaint)
        canvas.drawText(
            topAlert.message,
            width / 2f,
            bannerTop + bannerHeight * 0.68f,
            bottomBannerTextPaint
        )
    }
}
