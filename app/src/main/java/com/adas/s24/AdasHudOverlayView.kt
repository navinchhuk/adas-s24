package com.adas.s24

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.max

/**
 * Hardware-accelerated HUD overlay drawn on top of the CameraX preview.
 *
 * Renders, all scaled from camera-frame pixels to view pixels:
 *  - the lane corridor as a translucent polygon (green = clear,
 *    amber = warning, red = critical), plus the smoothed lane lines;
 *  - one bounding box per detection with a "label 12.3m TTC 2.1s" tag
 *    (the primary in-path vehicle gets a red/amber box, others green);
 *  - top-left telemetry: FPS, inference latency (ms), backend, thermal
 *    badge and throttle state;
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

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 15f * density
        style = Paint.Style.FILL
    }
    private val labelBgPaint = Paint().apply { color = Color.argb(170, 0, 0, 0) }
    private val telemetryBgPaint = Paint().apply { color = Color.argb(150, 0, 0, 0) }
    private val boxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * density
    }
    private val lanePaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 5f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val corridorPaint = Paint().apply { style = Paint.Style.FILL }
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

    private val corridorPath = Path()
    private val labelRect = RectF()
    private val boxRect = RectF()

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
        frameHeight: Int
    ) {
        synchronized(lock) {
            state = OverlayState(
                detections = safetyState.detections.toList(),
                primary = safetyState.primaryVehicle,
                lane = laneResult,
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
        drawDetections(canvas, s, scaleX, scaleY)
        drawHorizon(canvas, s)
        drawTelemetry(canvas, s)
        drawAlertBanner(canvas, s)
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
                    Color.rgb(244, 67, 54)
                isPrimary -> Color.rgb(255, 152, 0)
                else -> Color.rgb(76, 175, 80)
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
            val label = "${d.label} $distText$ttcText"
            val textWidth = textPaint.measureText(label)
            val labelTop = max(0f, boxRect.top - 28f * density)
            labelRect.set(
                boxRect.left,
                labelTop,
                boxRect.left + textWidth + 12f * density,
                labelTop + 24f * density
            )
            canvas.drawRect(labelRect, labelBgPaint)
            canvas.drawText(
                label,
                boxRect.left + 6f * density,
                labelTop + 18f * density,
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
        val lines = listOf(
            "FPS %.1f   INF %d ms".format(s.fps, s.inferenceMs),
            "${s.backendLabel}   THERMAL ${s.thermalLabel}$throttle"
        )
        var y = 30f * density
        val maxWidth = lines.maxOf { textPaint.measureText(it) }
        canvas.drawRect(
            8f * density, 8f * density,
            8f * density + maxWidth + 16f * density,
            y + lines.size * 22f * density,
            telemetryBgPaint
        )
        for (line in lines) {
            canvas.drawText(line, 16f * density, y, textPaint)
            y += 22f * density
        }
    }

    private fun drawAlertBanner(canvas: Canvas, s: OverlayState) {
        val text = when (s.alertLevel) {
            AdasSafetyEngine.AlertLevel.CRITICAL -> "!! COLLISION WARNING !!"
            AdasSafetyEngine.AlertLevel.WARNING -> "CAUTION"
            else -> return
        }
        val bgColor = if (s.alertLevel == AdasSafetyEngine.AlertLevel.CRITICAL) {
            Color.argb(200, 183, 28, 28)
        } else {
            Color.argb(200, 255, 152, 0)
        }
        bannerBgPaint.color = bgColor
        val bannerTop = height * 0.10f
        val bannerHeight = 52f * density
        canvas.drawRect(0f, bannerTop, width.toFloat(), bannerTop + bannerHeight, bannerBgPaint)
        canvas.drawText(text, width / 2f, bannerTop + bannerHeight * 0.68f, bannerPaint)
    }
}
