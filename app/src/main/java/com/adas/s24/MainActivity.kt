package com.adas.s24

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.View
import android.view.WindowManager
import android.widget.SeekBar
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.adas.s24.databinding.ActivityMainBinding
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Main activity: binds CameraX Preview + ImageAnalysis, runs the LiteRT
 * object detector and the OpenCV lane detector concurrently on background
 * dispatchers, and pushes telemetry to [AdasHudOverlayView].
 *
 * Camera pipeline:
 *  - 1280x720, `STRATEGY_KEEP_ONLY_LATEST`, `OUTPUT_IMAGE_FORMAT_RGBA_8888`
 *    (no manual YUV->RGB conversion).
 *  - An [AtomicBoolean] frame gate drops incoming frames cleanly while an
 *    inference is still running (target budget: 33 ms / frame).
 *  - [AdasSafetyEngine.shouldProcessFrame] additionally skips frames when
 *    the device is thermally throttled.
 *
 * The phone is expected to be windshield-mounted in landscape; the
 * activity is locked to landscape in the manifest.
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "MainActivity"
        private const val CAMERA_WIDTH = 1280
        private const val CAMERA_HEIGHT = 720

        /** How long a seen speed limit stays active after the sign
         * leaves the frame (v3.1.0): 8 s. */
        private const val SIGN_HOLD_MS = 8000L
    }

    private lateinit var binding: ActivityMainBinding

    @Volatile
    private var detector: ObjectDetector? = null
    @Volatile
    private var signDetector: SignDetector? = null
    @Volatile
    private var signClassifier: SignClassifier? = null
    private lateinit var laneDetector: LaneDetector
    private lateinit var crosswalkDetector: CrosswalkDetector
    private lateinit var lightStateDetector: TrafficLightStateDetector
    private lateinit var safetyEngine: AdasSafetyEngine
    private lateinit var speedTracker: SpeedTracker

    private lateinit var cameraExecutor: ExecutorService
    private val inferenceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    /** True while one frame is being processed; new frames are dropped. */
    private val frameGate = AtomicBoolean(false)
    private val frameIndex = AtomicLong(0L)

    private var fpsEma = 0f
    private var lastProcessedMs = 0L

    /** True while the calibration panel is open (gear button toggles it). */
    private var hudPanelOpen = false

    /**
     * Active speed limit in km/h (v3.1.0 plumbing, live since v3.3.0)
     * and when a sign was last seen. Fed by the two-stage UK sign
     * pipeline ([SignDetector] + [SignClassifier]); the newest limit
     * is held for [SIGN_HOLD_MS] after the sign leaves the frame, so
     * the chip does not flicker away the moment the sign passes out
     * of view.
     */
    private var activeSpeedLimitKmh: Int? = null
    private var lastSignSeenMs = 0L

    /**
     * Camera + location in one request. Location is optional: if it is
     * denied the app still runs fully and the speed readout shows "--"
     * (see [SpeedTracker]); only a denied camera blocks the app.
     */
    private val permissionsLauncher =
        registerForActivityResult(
            ActivityResultContracts.RequestMultiplePermissions()
        ) { results ->
            val cameraGranted =
                results[Manifest.permission.CAMERA] == true
            val locationGranted =
                results[Manifest.permission.ACCESS_FINE_LOCATION] == true
            if (cameraGranted) {
                startCamera()
            } else {
                binding.statusText.text = getString(R.string.camera_permission_required)
                Toast.makeText(
                    this,
                    R.string.camera_permission_required,
                    Toast.LENGTH_LONG
                ).show()
            }
            if (locationGranted) {
                speedTracker.start()
            } else {
                Log.i(TAG, "Location denied — speed readout shows \"--\"")
                Toast.makeText(
                    this,
                    R.string.location_permission_denied,
                    Toast.LENGTH_LONG
                ).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        laneDetector = LaneDetector()
        crosswalkDetector = CrosswalkDetector()
        lightStateDetector = TrafficLightStateDetector()
        safetyEngine = AdasSafetyEngine(this)
        speedTracker = SpeedTracker(this)
        cameraExecutor = Executors.newSingleThreadExecutor()

        Log.i(
            TAG,
            "OpenCV ready=${laneDetector.isReady()}, " +
                "crosswalk ready=${crosswalkDetector.isReady()}, " +
                "light-state ready=${lightStateDetector.isReady()}"
        )
        if (!laneDetector.isReady()) {
            Toast.makeText(
                this,
                "OpenCV failed to initialise — lane detection disabled",
                Toast.LENGTH_LONG
            ).show()
        }

        setupCalibrationSliders()
        setupCalibrationPanel()

        // Initialise the detector off the main thread (model mmap + delegate).
        lifecycleScope.launch(Dispatchers.Default) {
            try {
                val det = ObjectDetector(this@MainActivity)
                detector = det
                withContext(Dispatchers.Main) {
                    binding.statusText.text = getString(
                        R.string.status_ready,
                        det.backendLabel,
                        if (laneDetector.isReady()) "OK" else "OFF"
                    )
                }
                Log.i(TAG, "ObjectDetector ready (${det.backendLabel})")
            } catch (e: Exception) {
                Log.e(TAG, "Failed to initialise ObjectDetector", e)
                withContext(Dispatchers.Main) {
                    binding.statusText.text = getString(R.string.status_detector_failed)
                }
            }
            // Sign pipeline (v3.3.0): independent of the main detector —
            // a failure here must never break object detection, so it is
            // initialised and guarded separately. If either model fails
            // to load, speed-limit recognition stays off and the rest of
            // the app runs as before.
            try {
                val sd = SignDetector(this@MainActivity)
                val sc = SignClassifier(this@MainActivity)
                signDetector = sd
                signClassifier = sc
                Log.i(
                    TAG,
                    "Sign pipeline ready (detector ${sd.backendLabel}, " +
                        "classifier CPU)"
                )
            } catch (e: Exception) {
                Log.e(TAG, "Sign models unavailable — speed limits off", e)
            }
        }

        // Camera is required; location (GPS speed) is optional — the
        // app runs fully without it and the speed readout shows "--".
        val missing = arrayOf(
            Manifest.permission.CAMERA,
            Manifest.permission.ACCESS_FINE_LOCATION
        ).filter {
            ContextCompat.checkSelfPermission(this, it) !=
                PackageManager.PERMISSION_GRANTED
        }
        if (missing.isEmpty()) {
            startCamera()
            speedTracker.start()
        } else {
            permissionsLauncher.launch(missing.toTypedArray())
        }
    }

    override fun onResume() {
        super.onResume()
        // GPS may have been enabled / permission granted while away.
        speedTracker.start()
    }

    override fun onPause() {
        super.onPause()
        speedTracker.stop()
    }

    /**
     * Calibration panel: hidden by default so it never blocks the camera
     * view. The gear button (bottom-right) opens it, Done closes it.
     * The sliders themselves are untouched — same behaviour as before.
     */
    private fun setupCalibrationPanel() {
        binding.settingsButton.setOnClickListener {
            setCalibrationPanelVisible(true)
        }
        binding.calibrationDoneButton.setOnClickListener {
            setCalibrationPanelVisible(false)
        }
    }

    private fun setCalibrationPanelVisible(visible: Boolean) {
        hudPanelOpen = visible
        binding.calibrationPanel.visibility =
            if (visible) View.VISIBLE else View.GONE
        // The gear button sits under the open panel, so hide it too.
        binding.settingsButton.visibility =
            if (visible) View.GONE else View.VISIBLE
    }

    /** Horizon (vanishing-point Y) and Canny-sensitivity calibration sliders. */
    private fun setupCalibrationSliders() {
        binding.horizonSeekBar.setOnSeekBarChangeListener(
            object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(
                    seekBar: SeekBar?, progress: Int, fromUser: Boolean
                ) {
                    laneDetector.horizonYFraction = progress / 100f
                    binding.horizonValue.text =
                        getString(R.string.horizon_value, progress / 100f)
                }

                override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit
                override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
            }
        )
        binding.sensitivitySeekBar.setOnSeekBarChangeListener(
            object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(
                    seekBar: SeekBar?, progress: Int, fromUser: Boolean
                ) {
                    laneDetector.cannyHighThreshold = progress.toDouble()
                    binding.sensitivityValue.text =
                        getString(R.string.sensitivity_value, progress)
                }

                override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit
                override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
            }
        )
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener(
            {
                val cameraProvider = cameraProviderFuture.get()

                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(binding.previewView.surfaceProvider)
                }

                val imageAnalysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(CAMERA_WIDTH, CAMERA_HEIGHT))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                    .also { analysis ->
                        analysis.setAnalyzer(cameraExecutor, ::analyzeFrame)
                    }

                try {
                    cameraProvider.unbindAll()
                    cameraProvider.bindToLifecycle(
                        this,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        imageAnalysis
                    )
                } catch (e: Exception) {
                    Log.e(TAG, "Camera binding failed", e)
                    binding.statusText.text = getString(R.string.status_camera_failed)
                }
            },
            ContextCompat.getMainExecutor(this)
        )
    }

    /**
     * CameraX analyser (runs on [cameraExecutor]). Copies the RGBA frame to
     * a [Bitmap], then hands inference to [inferenceScope]. The frame gate
     * drops the frame if the previous inference is still running, and the
     * thermal throttle skips frames when the device is hot.
     */
    private fun analyzeFrame(imageProxy: ImageProxy) {
        val frameIdx = frameIndex.incrementAndGet()
        if (!safetyEngine.shouldProcessFrame(frameIdx)) {
            imageProxy.close()
            return
        }
        if (!frameGate.compareAndSet(false, true)) {
            // Inference is still busy (> 33 ms budget) — drop cleanly.
            imageProxy.close()
            return
        }
        val det = detector
        if (det == null) {
            frameGate.set(false)
            imageProxy.close()
            return
        }

        val bitmap = imageProxyToBitmap(imageProxy)
        val rotation = imageProxy.imageInfo.rotationDegrees
        imageProxy.close()

        inferenceScope.launch {
            var rotated: Bitmap? = null
            try {
                rotated = rotateBitmapIfNeeded(bitmap, rotation)
                val (detections, inferenceMs) = det.detect(rotated)
                // Cheap OpenCV colour pass on the traffic-light boxes
                // found above (v3.1.0): fills each light's lightState.
                lightStateDetector.classify(rotated, detections)
                val laneResult = laneDetector.detect(rotated)
                val crosswalkResult = crosswalkDetector.detect(rotated)
                val now = SystemClock.elapsedRealtime()
                // Expire a stale speed limit: the newest sign is held
                // for a few seconds after it leaves the frame, then
                // the limit (and its HUD chip) clears.
                if (activeSpeedLimitKmh != null &&
                    now - lastSignSeenMs > SIGN_HOLD_MS
                ) {
                    activeSpeedLimitKmh = null
                }
                // Speed-limit pipeline (v3.3.0), every 2nd processed
                // frame: the UK sign detector is a second YOLO model,
                // so it runs at half rate and never blocks the main
                // detector — a slow sign pass only costs a dropped
                // frame via the frame gate. Largest box first: the
                // closest sign is the one being passed. A failure here
                // is swallowed so the rest of the pipeline keeps running.
                if (frameIdx % 2L == 0L) {
                    try {
                        val sd = signDetector
                        val sc = signClassifier
                        if (sd != null && sc != null) {
                            val (signDets, _) = sd.detect(rotated)
                            val candidates = signDets
                                .filter { it.group in SignDetector.CLASSIFY_GROUPS }
                                .sortedByDescending {
                                    it.rect.width() * it.rect.height()
                                }
                            for (sign in candidates) {
                                val limit = sc.classifyFrame(rotated, sign.rect)
                                if (limit != null) {
                                    activeSpeedLimitKmh = limit
                                    lastSignSeenMs = now
                                    break
                                }
                            }
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "Sign pipeline failed", e)
                    }
                }
                val safetyState = safetyEngine.update(
                    detections, laneResult, rotated.width, now, crosswalkResult,
                    speedLimitKmh = activeSpeedLimitKmh,
                    speedKmh = speedTracker.speedKmh
                )

                // FPS as an exponential moving average over processed frames.
                if (lastProcessedMs > 0L) {
                    val dt = (now - lastProcessedMs).coerceAtLeast(1L)
                    val instantFps = 1000f / dt
                    fpsEma = if (fpsEma <= 0f) instantFps
                    else 0.9f * fpsEma + 0.1f * instantFps
                }
                lastProcessedMs = now

                withContext(Dispatchers.Main) {
                    binding.hudOverlay.update(
                        safetyState = safetyState,
                        laneResult = laneResult,
                        fps = fpsEma,
                        inferenceMs = inferenceMs,
                        backendLabel = det.backendLabel,
                        frameWidth = rotated.width,
                        frameHeight = rotated.height,
                        crosswalk = crosswalkResult,
                        speedKmh = speedTracker.speedKmh,
                        panelOpen = hudPanelOpen,
                        speedLimitKmh = activeSpeedLimitKmh
                    )
                }
            } catch (e: Exception) {
                Log.e(TAG, "Frame processing failed", e)
            } finally {
                if (rotated != null && rotated !== bitmap && !rotated.isRecycled) {
                    rotated.recycle()
                }
                if (!bitmap.isRecycled) bitmap.recycle()
                frameGate.set(false)
            }
        }
    }

    /** Copies an RGBA_8888 [ImageProxy] plane into a Bitmap (stride-safe). */
    private fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap {
        val width = imageProxy.width
        val height = imageProxy.height
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val plane = imageProxy.planes[0]
        val buffer = plane.buffer
        if (plane.rowStride == width * 4) {
            buffer.rewind()
            bitmap.copyPixelsFromBuffer(buffer)
        } else {
            // Row stride has padding: copy row by row.
            val tmp = ByteBuffer.allocateDirect(width * height * 4)
            val row = ByteArray(width * 4)
            for (y in 0 until height) {
                buffer.position(y * plane.rowStride)
                buffer.get(row)
                tmp.put(row)
            }
            tmp.rewind()
            bitmap.copyPixelsFromBuffer(tmp)
        }
        return bitmap
    }

    private fun rotateBitmapIfNeeded(src: Bitmap, rotationDegrees: Int): Bitmap {
        if (rotationDegrees == 0) return src
        val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
    }

    override fun onDestroy() {
        super.onDestroy()
        inferenceScope.cancel()
        try {
            speedTracker.stop()
        } catch (_: Exception) {
        }
        try {
            detector?.close()
        } catch (_: Exception) {
        }
        try {
            signDetector?.close()
        } catch (_: Exception) {
        }
        try {
            signClassifier?.close()
        } catch (_: Exception) {
        }
        try {
            laneDetector.release()
        } catch (_: Exception) {
        }
        try {
            crosswalkDetector.release()
        } catch (_: Exception) {
        }
        try {
            lightStateDetector.release()
        } catch (_: Exception) {
        }
        try {
            safetyEngine.release()
        } catch (_: Exception) {
        }
        if (::cameraExecutor.isInitialized) cameraExecutor.shutdown()
    }
}
