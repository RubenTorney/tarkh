package dev.quanta.quanta_app

import android.Manifest
import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import android.view.WindowManager
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Android 10-17 compliant Foreground Service (`mediaProjection|microphone`) that owns:
 * - The live `MediaProjection` + `VirtualDisplay` + `ImageReader(RGBA_8888)` capture pipeline
 *   scaled cleanly to `maxSide = 1024` (preserving crisp text & S-Pen drawings at <2 MiB RGBA).
 * - Automatic rotation / resize handling (`onCapturedContentResize` on API 34+).
 * - Screen-tuned `LiveSceneStabilizer` (`delta >= 0.035`) detecting even a single pen stroke
 *   or document scroll while costing ~0.1% CPU on static screens.
 * - Optional draggable Swiss-monochrome `ScreenShareOverlay` (<= 20% screen height).
 */
class ScreenShareService : Service() {
    interface Listener {
        fun onStarted(width: Int, height: Int, overlayVisible: Boolean)
        fun onStartFailed(error: String)
        fun onSceneEvent(delta: Double, stabilized: Boolean)
        fun onStopped(reason: String)
        fun onOverlayReturnToApp()
        fun onOverlayMicOrInterrupt()
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val encodeExec = Executors.newSingleThreadExecutor()
    private val frameLock = Any()

    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var overlay: ScreenShareOverlay? = null

    private var latestBitmap: Bitmap? = null
    private var latestFrameTsMs: Long = 0L
    private var lastAnalyzedTsMs: Long = 0L
    private var startedAtMs: Long = 0L
    private var capWidth: Int = 540
    private var capHeight: Int = 1024
    private var capDensityDpi: Int = 320
    private var currentLang: String = "en"
    @Volatile private var active = false

    // Screen-tuned stabilizer: detects thin S-Pen drawing strokes or page scrolls (~3.5% pixel change)
    // and settles after 450 ms once the user lifts the pen or finishes scrolling.
    private val stabilizer = LiveSceneStabilizer(
        motionTriggerDelta = 0.03,
        baselineTriggerDelta = 0.04,
        calmStepDelta = 0.015,
        minSceneDeltaForEmit = 0.035,
        settleDurationMs = 450L,
        minEmitIntervalMs = 1500L,
    )

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            Log.i(TAG, "MediaProjection revoked/stopped externally")
            stopAndNotify("revoked")
        }

        override fun onCapturedContentResize(width: Int, height: Int) {
            if (!active || width <= 0 || height <= 0) return
            captureHandler?.post {
                if (!active) return@post
                rebuildVirtualDisplayForSize(width, height)
            }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                val reason = intent.getStringExtra(EXTRA_REASON) ?: "user"
                stopAndNotify(reason)
                return START_NOT_STICKY
            }
            ACTION_RETURN_TO_APP -> {
                bringTarkhToFront()
                return START_NOT_STICKY
            }
            ACTION_START -> {
                currentLang = (intent.getStringExtra(EXTRA_LANG) ?: "en").lowercase().take(2)
                val resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
                val resultData: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    intent.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
                } else {
                    @Suppress("DEPRECATION")
                    intent.getParcelableExtra(EXTRA_RESULT_DATA)
                }
                if (resultCode != Activity.RESULT_OK || resultData == null) {
                    listenerRef.get()?.onStartFailed("Screen capture permission was not granted.")
                    stopSelf()
                    return START_NOT_STICKY
                }
                startProjectionPipeline(resultCode, resultData)
                return START_NOT_STICKY
            }
            else -> {
                stopSelf()
                return START_NOT_STICKY
            }
        }
    }

    private fun startProjectionPipeline(resultCode: Int, resultData: Intent) {
        tearDownProjectionOnly()
        ensureChannel()
        val notif = buildNotification(
            if (currentLang == "fr") "Partage d’écran actif · Parlez à Tarkh"
            else "Screen sharing live · Speak to Tarkh",
        )
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                var fgsTypes = ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R &&
                    checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
                ) {
                    fgsTypes = fgsTypes or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
                }
                startForeground(NOTIF_ID, notif, fgsTypes)
            } else {
                startForeground(NOTIF_ID, notif)
            }
        } catch (err: Exception) {
            Log.e(TAG, "startForeground failed: ${err.message}", err)
            listenerRef.get()?.onStartFailed(err.message ?: "Foreground service denied")
            stopSelf()
            return
        }

        try {
            val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            val proj = mpm.getMediaProjection(resultCode, resultData)
            if (proj == null) {
                listenerRef.get()?.onStartFailed("MediaProjection unavailable")
                stopForegroundClean()
                return
            }

            val thread = HandlerThread("TarkhScreenShare").apply { start() }
            captureThread = thread
            val handler = Handler(thread.looper)
            captureHandler = handler

            // Android 14+ (targetSdk 34+) REQUIRES registering callback BEFORE createVirtualDisplay!
            proj.registerCallback(projectionCallback, handler)
            mediaProjection = proj

            val (rawW, rawH, dpi) = currentDisplaySizeAndDpi()
            capDensityDpi = dpi
            val (tw, th) = computeCaptureSize(rawW, rawH, MAX_CAPTURE_SIDE)
            capWidth = tw
            capHeight = th

            val reader = ImageReader.newInstance(tw, th, PixelFormat.RGBA_8888, 2)
            imageReader = reader
            synchronized(frameLock) {
                latestBitmap?.recycle()
                latestBitmap = null
                latestFrameTsMs = 0L
                lastAnalyzedTsMs = 0L
                startedAtMs = SystemClock.elapsedRealtime()
                stabilizer.reset(startedAtMs)
            }
            reader.setOnImageAvailableListener({ ir ->
                val img = try { ir.acquireLatestImage() } catch (_: Exception) { null } ?: return@setOnImageAvailableListener
                try {
                    processRgbaImage(img)
                } catch (_: Exception) {
                    // Best-effort live screen cache
                } finally {
                    try { img.close() } catch (_: Exception) {}
                }
            }, handler)

            virtualDisplay = proj.createVirtualDisplay(
                "TarkhLiveScreen",
                tw,
                th,
                dpi,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                reader.surface,
                null,
                handler,
            )

            active = true
            instanceRef.set(this)

            // Launch draggable floating overlay if user granted "Display over other apps"
            val canOverlay = Build.VERSION.SDK_INT < Build.VERSION_CODES.M || Settings.canDrawOverlays(this)
            if (canOverlay) {
                val ov = ScreenShareOverlay(
                    context = applicationContext,
                    onReturnToApp = {
                        bringTarkhToFront()
                        listenerRef.get()?.onOverlayReturnToApp()
                    },
                    onMicOrInterrupt = {
                        listenerRef.get()?.onOverlayMicOrInterrupt()
                    },
                    onStopSharing = {
                        stopAndNotify("overlay")
                    },
                )
                overlay = ov
                ov.show(currentLang)
            }

            listenerRef.get()?.onStarted(tw, th, canOverlay)
        } catch (err: Exception) {
            Log.e(TAG, "MediaProjection start failed: ${err.message}", err)
            tearDownProjectionOnly()
            stopForegroundClean()
            listenerRef.get()?.onStartFailed(err.message ?: "Screen share failed to start")
        }
    }

    private fun rebuildVirtualDisplayForSize(rawW: Int, rawH: Int) {
        val vd = virtualDisplay ?: return
        val handler = captureHandler ?: return
        val (tw, th) = computeCaptureSize(rawW, rawH, MAX_CAPTURE_SIDE)
        if (tw == capWidth && th == capHeight) return
        capWidth = tw
        capHeight = th
        val oldReader = imageReader
        val newReader = ImageReader.newInstance(tw, th, PixelFormat.RGBA_8888, 2)
        newReader.setOnImageAvailableListener({ ir ->
            val img = try { ir.acquireLatestImage() } catch (_: Exception) { null } ?: return@setOnImageAvailableListener
            try {
                processRgbaImage(img)
            } catch (_: Exception) {
            } finally {
                try { img.close() } catch (_: Exception) {}
            }
        }, handler)
        runCatching {
            vd.resize(tw, th, capDensityDpi)
            vd.surface = newReader.surface
            imageReader = newReader
            oldReader?.close()
            synchronized(frameLock) {
                stabilizer.reset(SystemClock.elapsedRealtime())
            }
        }.onFailure {
            runCatching { newReader.close() }
        }
    }

    private fun processRgbaImage(img: Image) {
        val w = img.width
        val h = img.height
        val plane = img.planes.firstOrNull() ?: return
        val buf = plane.buffer ?: return
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        if (w <= 0 || h <= 0 || pixelStride <= 0) return

        val rowPadding = rowStride - pixelStride * w
        val paddedW = w + rowPadding / pixelStride
        val rawBmp = Bitmap.createBitmap(paddedW, h, Bitmap.Config.ARGB_8888)
        rawBmp.copyPixelsFromBuffer(buf)
        val cleanBmp = if (paddedW != w) {
            val cropped = Bitmap.createBitmap(rawBmp, 0, 0, w, h)
            rawBmp.recycle()
            cropped
        } else {
            rawBmp
        }

        val now = SystemClock.elapsedRealtime()
        var eval: LiveSceneStabilizer.Evaluation? = null
        synchronized(frameLock) {
            latestBitmap?.recycle()
            latestBitmap = cleanBmp
            latestFrameTsMs = now
            // Ignore the initial 450 ms right after starting while Tarkh minimizes to background,
            // and throttle luma-grid diff analysis to <= 4 fps (~0.1% CPU).
            if (now - startedAtMs >= 450L && now - lastAnalyzedTsMs >= 250L) {
                lastAnalyzedTsMs = now
                val grid = sampleLumaGrid16x12(cleanBmp, overlay?.getNormalizedOverlayRect())
                eval = stabilizer.evaluate(grid, now)
            }
        }
        val ev = eval ?: return
        if (ev.stabilized || ev.sceneDelta >= 0.04) {
            listenerRef.get()?.onSceneEvent(ev.sceneDelta, ev.stabilized)
        }
    }

    private fun sampleLumaGrid16x12(bmp: Bitmap, overlayNorm: RectF?): IntArray {
        val w = bmp.width
        val h = bmp.height
        val gw = 16
        val gh = 12
        val grid = IntArray(gw * gh)
        var idx = 0
        for (gy in 0 until gh) {
            val ny = (gy + 0.5f) / gh
            val y = (ny * h).toInt().coerceIn(0, h - 1)
            for (gx in 0 until gw) {
                val nx = (gx + 0.5f) / gw
                if (overlayNorm != null &&
                    nx >= overlayNorm.left - 0.02f &&
                    nx <= overlayNorm.right + 0.02f &&
                    ny >= overlayNorm.top - 0.02f &&
                    ny <= overlayNorm.bottom + 0.02f
                ) {
                    // Exclude Tarkh's own floating overlay so live subtitle updates never look like app changes.
                    grid[idx++] = 0
                    continue
                }
                val x = (nx * w).toInt().coerceIn(0, w - 1)
                val px = bmp.getPixel(x, y)
                val r = (px shr 16) and 0xFF
                val g = (px shr 8) and 0xFF
                val b = px and 0xFF
                grid[idx++] = (77 * r + 150 * g + 29 * b) shr 8
            }
        }
        return grid
    }

    fun captureFrameAsync(maxDim: Int, quality: Int, callback: (ByteArray?) -> Unit) {
        if (!active) {
            mainHandler.post { callback(null) }
            return
        }
        val overlayNorm = overlay?.getNormalizedOverlayRect()
        val snapCopy: Bitmap? = synchronized(frameLock) {
            latestBitmap?.takeIf { !it.isRecycled }?.let { src ->
                runCatching { src.copy(Bitmap.Config.ARGB_8888, overlayNorm != null) }.getOrNull()
            }
        }
        if (snapCopy == null) {
            mainHandler.post { callback(null) }
            return
        }
        encodeExec.execute {
            var scaled: Bitmap? = null
            val bytes = try {
                if (overlayNorm != null) {
                    eraseNormalizedOverlay(snapCopy, overlayNorm)
                }
                val w = snapCopy.width
                val h = snapCopy.height
                val longSide = max(w, h)
                val targetBmp = if (longSide > maxDim && maxDim > 0) {
                    val scale = maxDim.toFloat() / longSide.toFloat()
                    val nw = max(2, ((w * scale).roundToInt()) and 1.inv())
                    val nh = max(2, ((h * scale).roundToInt()) and 1.inv())
                    Bitmap.createScaledBitmap(snapCopy, nw, nh, true).also { scaled = it }
                } else {
                    snapCopy
                }
                val out = ByteArrayOutputStream(65536)
                targetBmp.compress(Bitmap.CompressFormat.JPEG, quality.coerceIn(55, 95), out)
                val encoded = out.toByteArray()
                Log.i(
                    TAG,
                    "Captured screen frame ${targetBmp.width}x${targetBmp.height} (${encoded.size}B, overlayMasked=${overlayNorm != null})",
                )
                encoded
            } catch (_: Exception) {
                null
            } finally {
                if (scaled != null && scaled !== snapCopy) {
                    runCatching { scaled?.recycle() }
                }
                runCatching { snapCopy.recycle() }
            }
            mainHandler.post { callback(bytes) }
        }
    }

    internal fun updateOverlayAndNotification(
        phase: String,
        subtitle: String,
        userTranscript: String,
        muted: Boolean,
        audioLevel: Float,
        language: String?,
        searchStatus: String? = null,
        sources: List<ScreenShareOverlay.SourceLink> = emptyList(),
    ) {
        if (!language.isNullOrBlank()) {
            currentLang = language.lowercase().take(2)
        }
        overlay?.updateState(
            phase = phase,
            subtitle = subtitle,
            userTranscript = userTranscript,
            muted = muted,
            audioLevel = audioLevel,
            language = currentLang,
            searchStatus = searchStatus,
            sources = sources,
        )
    }

    fun setOverlayVisible(visible: Boolean) {
        overlay?.setVisible(visible)
    }

    private fun bringTarkhToFront() {
        runCatching {
            val intent = Intent(this, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_NEW_TASK or
                    Intent.FLAG_ACTIVITY_SINGLE_TOP or
                    Intent.FLAG_ACTIVITY_REORDER_TO_FRONT
            }
            startActivity(intent)
        }
    }

    private fun stopAndNotify(reason: String) {
        val wasActive = active
        tearDownProjectionOnly()
        stopForegroundClean()
        if (wasActive) {
            listenerRef.get()?.onStopped(reason)
        }
    }

    private fun tearDownProjectionOnly() {
        active = false
        if (instanceRef.get() === this) {
            instanceRef.set(null)
        }
        overlay?.hide()
        overlay = null
        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { imageReader?.close() }
        imageReader = null
        runCatching { mediaProjection?.unregisterCallback(projectionCallback) }
        runCatching { mediaProjection?.stop() }
        mediaProjection = null
        runCatching { captureThread?.quitSafely() }
        captureThread = null
        captureHandler = null
        synchronized(frameLock) {
            latestBitmap?.recycle()
            latestBitmap = null
            latestFrameTsMs = 0L
        }
    }

    private fun stopForegroundClean() {
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
        runCatching { stopSelf() }
    }

    override fun onTimeout(startId: Int) {
        stopAndNotify("timeout")
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        stopAndNotify("timeout")
    }

    override fun onDestroy() {
        val wasActive = active
        tearDownProjectionOnly()
        runCatching { encodeExec.shutdownNow() }
        if (wasActive) {
            listenerRef.get()?.onStopped("destroyed")
        }
        super.onDestroy()
    }

    private fun currentDisplaySizeAndDpi(): Triple<Int, Int, Int> {
        val dm = resources.displayMetrics
        val dpi = dm.densityDpi.coerceIn(160, 640)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val wm = getSystemService(WindowManager::class.java)
            val b = wm?.currentWindowMetrics?.bounds
            if (b != null && b.width() > 0 && b.height() > 0) {
                Triple(b.width(), b.height(), dpi)
            } else {
                Triple(dm.widthPixels, dm.heightPixels, dpi)
            }
        } else {
            Triple(dm.widthPixels, dm.heightPixels, dpi)
        }
    }

    private fun ensureChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val nm = getSystemService(NotificationManager::class.java) ?: return
        if (nm.getNotificationChannel(CHANNEL_ID) != null) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Tarkh Live Screen Share",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Active while sharing your Android screen live with Tarkh."
            setShowBadge(false)
            enableLights(false)
            enableVibration(false)
            setSound(null, null)
        }
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(body: String): Notification {
        val pendingFlags = PendingIntent.FLAG_UPDATE_CURRENT or
            (if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) PendingIntent.FLAG_IMMUTABLE else 0)
        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or
                Intent.FLAG_ACTIVITY_CLEAR_TOP or
                Intent.FLAG_ACTIVITY_NEW_TASK
        }
        val openPending = PendingIntent.getActivity(this, 10, openIntent, pendingFlags)

        val stopIntent = Intent(this, ScreenShareService::class.java).apply {
            action = ACTION_STOP
            putExtra(EXTRA_REASON, "notification")
        }
        val stopPending = PendingIntent.getService(this, 11, stopIntent, pendingFlags)

        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
        val fr = currentLang == "fr"
        val stopAction = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            Notification.Action.Builder(
                android.graphics.drawable.Icon.createWithResource(this, android.R.drawable.ic_menu_close_clear_cancel),
                if (fr) "Arrêter" else "Stop sharing",
                stopPending,
            ).build()
        } else {
            @Suppress("DEPRECATION")
            Notification.Action.Builder(
                android.R.drawable.ic_menu_close_clear_cancel,
                if (fr) "Arrêter" else "Stop sharing",
                stopPending,
            ).build()
        }
        return builder
            .setContentTitle(if (fr) "Tarkh Live · Partage d’écran" else "Tarkh Live · Screen Sharing")
            .setContentText(body)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setOngoing(true)
            .setVisibility(Notification.VISIBILITY_PUBLIC)
            .setContentIntent(openPending)
            .addAction(stopAction)
            .build()
    }

    companion object {
        private const val TAG = "TarkhScreenShare"
        private const val CHANNEL_ID = "tarkh_live_screen_share"
        private const val NOTIF_ID = 4115
        private const val MAX_CAPTURE_SIDE = 1024

        const val ACTION_START = "dev.quanta.quanta_app.ACTION_SCREEN_SHARE_START"
        const val ACTION_STOP = "dev.quanta.quanta_app.ACTION_SCREEN_SHARE_STOP"
        const val ACTION_RETURN_TO_APP = "dev.quanta.quanta_app.ACTION_SCREEN_SHARE_RETURN"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"
        const val EXTRA_LANG = "lang"
        const val EXTRA_REASON = "reason"

        private val instanceRef = AtomicReference<ScreenShareService?>(null)
        private val listenerRef = AtomicReference<Listener?>(null)

        fun setListener(listener: Listener?) {
            listenerRef.set(listener)
        }

        fun activeInstance(): ScreenShareService? = instanceRef.get()?.takeIf { it.active }

        fun isRunning(): Boolean = activeInstance() != null

        internal fun computeCaptureSize(rawW: Int, rawH: Int, maxSide: Int): Pair<Int, Int> {
            val safeW = max(2, rawW)
            val safeH = max(2, rawH)
            val longSide = max(safeW, safeH)
            if (longSide <= maxSide) {
                return (safeW and 1.inv()).coerceAtLeast(2) to (safeH and 1.inv()).coerceAtLeast(2)
            }
            val scale = maxSide.toFloat() / longSide.toFloat()
            val outW = ((safeW * scale).roundToInt() and 1.inv()).coerceAtLeast(2)
            val outH = ((safeH * scale).roundToInt() and 1.inv()).coerceAtLeast(2)
            return outW to outH
        }

        /**
         * Erases Tarkh's own floating overlay rectangle from a mutable captured screen bitmap
         * by filling the padded region with the median RGB color sampled along its outer border.
         * This prevents the VLM from ever reading its own previous subtitles or "Tap to return to Tarkh"
         * while keeping the overlay 100% visible and flicker-free to the user and screen recorders.
         */
        internal fun eraseNormalizedOverlay(bmp: Bitmap, overlayNorm: RectF) {
            if (!bmp.isMutable) return
            val w = bmp.width
            val h = bmp.height
            if (w <= 4 || h <= 4) return

            val padX = max(8, (w * 0.025f).roundToInt())
            val padY = max(10, (h * 0.015f).roundToInt())
            val left = (overlayNorm.left * w).roundToInt().minus(padX).coerceIn(0, w - 1)
            val top = (overlayNorm.top * h).roundToInt().minus(padY).coerceIn(0, h - 1)
            val right = (overlayNorm.right * w).roundToInt().plus(padX).coerceIn(left + 1, w)
            val bottom = (overlayNorm.bottom * h).roundToInt().plus(padY).coerceIn(top + 1, h)
            if (right - left <= 2 || bottom - top <= 2) return

            val rs = ArrayList<Int>(40)
            val gs = ArrayList<Int>(40)
            val bs = ArrayList<Int>(40)
            fun addSample(px: Int) {
                rs.add((px shr 16) and 0xFF)
                gs.add((px shr 8) and 0xFF)
                bs.add(px and 0xFF)
            }

            val spanX = max(1, right - left)
            val spanY = max(1, bottom - top)
            if (top >= 4) {
                val sy = (top - 3).coerceIn(0, h - 1)
                for (i in 0 until 12) {
                    val sx = (left + (spanX * (i + 0.5f) / 12f)).toInt().coerceIn(0, w - 1)
                    addSample(bmp.getPixel(sx, sy))
                }
            }
            if (bottom + 4 < h) {
                val sy = (bottom + 3).coerceIn(0, h - 1)
                for (i in 0 until 12) {
                    val sx = (left + (spanX * (i + 0.5f) / 12f)).toInt().coerceIn(0, w - 1)
                    addSample(bmp.getPixel(sx, sy))
                }
            }
            if (left >= 4) {
                val sx = (left - 3).coerceIn(0, w - 1)
                for (i in 0 until 6) {
                    val sy = (top + (spanY * (i + 0.5f) / 6f)).toInt().coerceIn(0, h - 1)
                    addSample(bmp.getPixel(sx, sy))
                }
            }
            if (right + 4 < w) {
                val sx = (right + 3).coerceIn(0, w - 1)
                for (i in 0 until 6) {
                    val sy = (top + (spanY * (i + 0.5f) / 6f)).toInt().coerceIn(0, h - 1)
                    addSample(bmp.getPixel(sx, sy))
                }
            }

            val fillColor = if (rs.isNotEmpty()) {
                rs.sort()
                gs.sort()
                bs.sort()
                val mid = rs.size / 2
                Color.rgb(rs[mid], gs[mid], bs[mid])
            } else {
                Color.BLACK
            }

            val canvas = Canvas(bmp)
            val paint = Paint().apply {
                style = Paint.Style.FILL
                color = fillColor
            }
            canvas.drawRect(left.toFloat(), top.toFloat(), right.toFloat(), bottom.toFloat(), paint)
        }

        fun start(context: Context, resultCode: Int, data: Intent, language: String) {
            val intent = Intent(context, ScreenShareService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_RESULT_CODE, resultCode)
                putExtra(EXTRA_RESULT_DATA, data)
                putExtra(EXTRA_LANG, language)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }

        fun stop(context: Context, reason: String = "user") {
            val inst = instanceRef.get()
            if (inst != null) {
                inst.stopAndNotify(reason)
            } else {
                runCatching {
                    val intent = Intent(context, ScreenShareService::class.java).apply {
                        action = ACTION_STOP
                        putExtra(EXTRA_REASON, reason)
                    }
                    context.stopService(intent)
                }
            }
        }
    }
}
