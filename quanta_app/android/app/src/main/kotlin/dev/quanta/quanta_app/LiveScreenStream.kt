package dev.quanta.quanta_app

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel

/**
 * Flutter MethodChannel controller (`dev.quanta/live_screen`) bridging Android's
 * system `MediaProjection` consent flow, `SYSTEM_ALERT_WINDOW` floating overlay,
 * and `ScreenShareService` to Tarkh Voice Live Screen Share.
 */
internal class LiveScreenStream(
    private val activity: Activity,
    messenger: BinaryMessenger,
    private val strings: NativeStrings,
) : ScreenShareService.Listener {
    private val channel = MethodChannel(messenger, "dev.quanta/live_screen")
    private val mainHandler = Handler(Looper.getMainLooper())

    private data class PendingStart(
        val minimizeToBackground: Boolean,
        val language: String,
        val result: MethodChannel.Result,
    )

    private var pendingCaptureConsent: PendingStart? = null
    private var pendingServiceStart: PendingStart? = null
    private var pendingOverlayPermResult: MethodChannel.Result? = null
    @Volatile private var suppressingAutoHideUntilMs: Long = 0L
    @Volatile private var disposed = false

    init {
        ScreenShareService.setListener(this)
        channel.setMethodCallHandler { call, result ->
            when (call.method) {
                "isSupported" -> result.success(true)
                "isActive" -> result.success(isActive())
                "canDrawOverlays" -> result.success(canDrawOverlays())
                "requestOverlayPermission" -> requestOverlayPermission(result)
                "start" -> {
                    val minimize = call.argument<Boolean>("minimizeToBackground") ?: true
                    val lang = call.argument<String>("language") ?: strings.langCode
                    requestScreenCapture(minimize, lang, result)
                }
                "minimizeApp" -> {
                    suppressingAutoHideUntilMs = SystemClock.elapsedRealtime() + 800L
                    ScreenShareService.activeInstance()?.setOverlayVisible(true)
                    runCatching { activity.moveTaskToBack(true) }
                    result.success(true)
                }
                "captureFrame" -> {
                    val maxDim = (call.argument<Int>("maxDim") ?: 784).coerceIn(336, 1280)
                    val quality = (call.argument<Int>("quality") ?: 88).coerceIn(55, 95)
                    val svc = ScreenShareService.activeInstance()
                    if (svc == null) {
                        result.success(null)
                    } else {
                        svc.captureFrameAsync(maxDim, quality) { bytes ->
                            result.success(bytes)
                        }
                    }
                }
                "updateOverlay" -> {
                    val phase = call.argument<String>("phase") ?: "listening"
                    val subtitle = call.argument<String>("subtitle") ?: ""
                    val userTranscript = call.argument<String>("userTranscript") ?: ""
                    val muted = call.argument<Boolean>("muted") ?: false
                    val audioLevel = (call.argument<Number>("audioLevel")?.toFloat() ?: 0f).coerceIn(0f, 1f)
                    val lang = call.argument<String>("language")
                    val searchStatus = call.argument<String>("searchStatus")
                    val rawSources = call.argument<List<*>>("sources").orEmpty()
                    val parsedSources = rawSources.mapNotNull { item ->
                        val m = item as? Map<*, *> ?: return@mapNotNull null
                        val url = (m["url"] as? String)?.trim().orEmpty()
                        val domain = (m["domain"] as? String)?.trim().orEmpty()
                        if (url.isEmpty() || domain.isEmpty()) return@mapNotNull null
                        ScreenShareOverlay.SourceLink(
                            index = (m["index"] as? String)?.trim().orEmpty().ifEmpty { "•" },
                            domain = domain,
                            title = (m["title"] as? String)?.trim().orEmpty(),
                            url = url,
                        )
                    }.take(4)
                    ScreenShareService.activeInstance()?.updateOverlayAndNotification(
                        phase = phase,
                        subtitle = subtitle,
                        userTranscript = userTranscript,
                        muted = muted,
                        audioLevel = audioLevel,
                        language = lang,
                        searchStatus = searchStatus,
                        sources = parsedSources,
                    )
                    result.success(null)
                }
                "stop" -> {
                    val reason = call.argument<String>("reason") ?: "user"
                    pendingCaptureConsent = null
                    pendingServiceStart = null
                    ScreenShareService.stop(activity.applicationContext, reason)
                    result.success(null)
                }
                else -> result.notImplemented()
            }
        }
    }

    fun isActive(): Boolean = ScreenShareService.isRunning()

    private fun canDrawOverlays(): Boolean {
        return Build.VERSION.SDK_INT < Build.VERSION_CODES.M || Settings.canDrawOverlays(activity)
    }

    private fun requestOverlayPermission(result: MethodChannel.Result) {
        if (canDrawOverlays()) {
            result.success(true)
            return
        }
        pendingOverlayPermResult?.success(false)
        pendingOverlayPermResult = result
        runCatching {
            val intent = Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:${activity.packageName}"),
            )
            @Suppress("DEPRECATION")
            activity.startActivityForResult(intent, OVERLAY_PERM_REQUEST)
        }.onFailure {
            pendingOverlayPermResult = null
            result.success(false)
        }
    }

    private fun requestScreenCapture(
        minimizeToBackground: Boolean,
        language: String,
        result: MethodChannel.Result,
    ) {
        if (disposed) {
            result.error("disposed", "Screen share controller disposed", null)
            return
        }
        val activeSvc = ScreenShareService.activeInstance()
        if (activeSvc != null) {
            if (minimizeToBackground) {
                runCatching { activity.moveTaskToBack(true) }
            }
            result.success(
                mapOf(
                    "active" to true,
                    "overlayVisible" to canDrawOverlays(),
                ),
            )
            return
        }
        pendingCaptureConsent?.result?.error("cancelled", "Superseded by newer screen share request", null)
        pendingCaptureConsent = PendingStart(minimizeToBackground, language, result)
        try {
            val mpm = activity.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            @Suppress("DEPRECATION")
            activity.startActivityForResult(mpm.createScreenCaptureIntent(), SCREEN_CAPTURE_REQUEST)
        } catch (err: Exception) {
            pendingCaptureConsent = null
            result.error(
                "unavailable",
                err.message ?: strings.text(
                    "Screen sharing is unavailable on this device.",
                    "Le partage d’écran est indisponible sur cet appareil.",
                ),
                null,
            )
        }
    }

    fun handleActivityResult(requestCode: Int, resultCode: Int, data: Intent?): Boolean {
        if (requestCode == OVERLAY_PERM_REQUEST) {
            val pending = pendingOverlayPermResult
            pendingOverlayPermResult = null
            pending?.success(canDrawOverlays())
            return true
        }
        if (requestCode != SCREEN_CAPTURE_REQUEST) return false
        val pending = pendingCaptureConsent
        pendingCaptureConsent = null
        if (pending == null) return true

        if (resultCode != Activity.RESULT_OK || data == null) {
            pending.result.error(
                "permission",
                strings.text(
                    "Screen share permission cancelled.",
                    "Partage d’écran annulé.",
                ),
                null,
            )
            return true
        }

        pendingServiceStart = pending
        ScreenShareService.setListener(this)
        ScreenShareService.start(activity.applicationContext, resultCode, data, pending.language)
        return true
    }

    fun onActivityResumed() {
        val pending = pendingOverlayPermResult
        if (pending != null) {
            pendingOverlayPermResult = null
            pending.success(canDrawOverlays())
        }
        // Hide the floating overlay while the user is directly inside Tarkh so it never
        // covers Tarkh's own Voice dock; it reappears automatically when Tarkh minimizes.
        if (SystemClock.elapsedRealtime() > suppressingAutoHideUntilMs) {
            ScreenShareService.activeInstance()?.setOverlayVisible(false)
        }
    }

    fun onActivityStopped() {
        if (!disposed) {
            ScreenShareService.activeInstance()?.setOverlayVisible(true)
        }
    }

    override fun onStarted(width: Int, height: Int, overlayVisible: Boolean) {
        mainHandler.post {
            val pending = pendingServiceStart
            pendingServiceStart = null
            if (pending != null) {
                pending.result.success(
                    mapOf(
                        "active" to true,
                        "width" to width,
                        "height" to height,
                        "overlayVisible" to overlayVisible,
                    ),
                )
                if (pending.minimizeToBackground && !disposed) {
                    suppressingAutoHideUntilMs = SystemClock.elapsedRealtime() + 900L
                    // Brief delay lets Flutter settle the active state before sliding Tarkh to background.
                    mainHandler.postDelayed({
                        if (!disposed && ScreenShareService.isRunning()) {
                            ScreenShareService.activeInstance()?.setOverlayVisible(true)
                            runCatching { activity.moveTaskToBack(true) }
                        }
                    }, 180L)
                }
            }
        }
    }

    override fun onStartFailed(error: String) {
        mainHandler.post {
            val pending = pendingServiceStart
            pendingServiceStart = null
            pending?.result?.error("start_failed", error, null)
        }
    }

    override fun onSceneEvent(delta: Double, stabilized: Boolean) {
        mainHandler.post {
            if (disposed) return@post
            runCatching {
                channel.invokeMethod(
                    if (stabilized) "sceneStabilized" else "sceneChange",
                    mapOf("delta" to delta, "stabilized" to stabilized),
                )
            }
        }
    }

    override fun onStopped(reason: String) {
        mainHandler.post {
            val pending = pendingServiceStart
            pendingServiceStart = null
            pending?.result?.error("stopped", "Screen sharing stopped ($reason)", null)
            if (disposed) return@post
            runCatching {
                channel.invokeMethod("stopped", mapOf("reason" to reason))
            }
        }
    }

    override fun onOverlayReturnToApp() {
        mainHandler.post {
            if (disposed) return@post
            runCatching { channel.invokeMethod("overlayReturnToApp", null) }
        }
    }

    override fun onOverlayMicOrInterrupt() {
        mainHandler.post {
            if (disposed) return@post
            runCatching { channel.invokeMethod("overlayMicOrInterrupt", null) }
        }
    }

    fun dispose() {
        disposed = true
        pendingCaptureConsent = null
        pendingServiceStart = null
        pendingOverlayPermResult = null
        ScreenShareService.setListener(null)
        ScreenShareService.stop(activity.applicationContext, "dispose")
        channel.setMethodCallHandler(null)
    }

    companion object {
        const val SCREEN_CAPTURE_REQUEST = AndroidRequestCodes.SCREEN_CAPTURE_REQUEST
        const val OVERLAY_PERM_REQUEST = AndroidRequestCodes.OVERLAY_PERM_REQUEST
    }
}
