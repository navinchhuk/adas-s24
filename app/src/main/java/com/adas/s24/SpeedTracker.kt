package com.adas.s24

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Bundle
import android.os.Looper
import android.util.Log
import androidx.core.content.ContextCompat

/**
 * GPS speed from the phone's [LocationManager], GPS provider only — no
 * new dependencies, no network location.
 *
 * `Location.speed` (m/s, from the GPS Doppler fix) is converted to km/h
 * and EMA-smoothed (alpha 0.3) so the HUD number does not jitter.
 * [speedKmh] is `Float.NaN` until the first fix with a valid speed, and
 * the HUD shows "--" in that case. Fixes without a speed
 * (`!hasSpeed()`) are ignored rather than zeroing the readout.
 *
 * Lifecycle: MainActivity calls [start] when the camera starts (after
 * the location permission is granted) and [stop] in `onPause` /
 * `onDestroy`. If `ACCESS_FINE_LOCATION` is denied, [start] returns
 * false and the app runs fully without speed — nothing else depends
 * on this class. A GPS fix needs a view of the sky; indoors, in a
 * tunnel or under a metal roof the value stays "--" until the fix
 * returns.
 */
class SpeedTracker(context: Context) {

    companion object {
        private const val TAG = "SpeedTracker"

        /** Minimum time between GPS updates (ms). */
        private const val MIN_TIME_MS = 1000L

        /** Minimum distance between GPS updates (m) — 0 = time-based only. */
        private const val MIN_DISTANCE_M = 0f

        /** EMA weight for a fresh speed sample (0.3 = 30% new, 70% history). */
        private const val EMA_ALPHA = 0.3f

        /** m/s -> km/h. */
        private const val MS_TO_KMH = 3.6f

        /** Speeds above this are GPS glitches, not driving (250 km/h). */
        private const val MAX_PLAUSIBLE_KMH = 250f
    }

    private val appContext = context.applicationContext
    private val locationManager =
        appContext.getSystemService(Context.LOCATION_SERVICE) as LocationManager

    /**
     * Smoothed speed in km/h; `Float.NaN` when there is no fix yet (or
     * the tracker was never started). Read from the main thread only.
     */
    @Volatile
    var speedKmh: Float = Float.NaN
        private set

    private var smoothedKmh = Float.NaN
    private var started = false

    private val listener = object : LocationListener {
        override fun onLocationChanged(location: Location) {
            if (!location.hasSpeed()) return
            val kmh = location.speed * MS_TO_KMH
            if (!kmh.isFinite() || kmh < 0f || kmh > MAX_PLAUSIBLE_KMH) return
            smoothedKmh = if (smoothedKmh.isNaN()) {
                kmh
            } else {
                EMA_ALPHA * kmh + (1f - EMA_ALPHA) * smoothedKmh
            }
            speedKmh = smoothedKmh
        }

        override fun onProviderEnabled(provider: String) = Unit
        override fun onProviderDisabled(provider: String) = Unit

        @Deprecated("Deprecated in the platform API; kept for the interface")
        override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) = Unit
    }

    /**
     * Starts GPS updates. Returns false (and does nothing) when the
     * location permission is missing, the GPS provider is disabled, or
     * updates could not be requested — the caller must not treat that
     * as fatal. Safe to call twice; the second call is a no-op.
     */
    fun start(): Boolean {
        if (started) return true
        if (ContextCompat.checkSelfPermission(
                appContext, Manifest.permission.ACCESS_FINE_LOCATION
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            Log.i(TAG, "Location permission not granted — speed readout off")
            return false
        }
        if (!locationManager.isProviderEnabled(LocationManager.GPS_PROVIDER)) {
            Log.i(TAG, "GPS provider disabled — speed readout off")
            return false
        }
        return try {
            locationManager.requestLocationUpdates(
                LocationManager.GPS_PROVIDER,
                MIN_TIME_MS,
                MIN_DISTANCE_M,
                listener,
                Looper.getMainLooper()
            )
            started = true
            Log.i(TAG, "GPS speed tracking started")
            true
        } catch (e: SecurityException) {
            Log.w(TAG, "Location permission revoked while starting", e)
            false
        } catch (e: Exception) {
            Log.w(TAG, "Could not start GPS updates", e)
            false
        }
    }

    /** Stops GPS updates. Safe to call when not started. */
    fun stop() {
        if (!started) return
        started = false
        try {
            locationManager.removeUpdates(listener)
        } catch (_: Exception) {
        }
        Log.i(TAG, "GPS speed tracking stopped")
    }
}
