package dev.quanta.quanta_app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.StatFs
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Dedicated Android Foreground Service for multi-GB model bundle downloads.
 *
 * Keeps `PARTIAL_WAKE_LOCK` + `WifiManager.WifiLock` active for the duration of the transfer
 * and renders a live progress notification (model name, %, MB/s, ETA, and a 1-tap Cancel action)
 * so 5–9 GiB downloads survive screen-off, app backgrounding, and Activity recreation cleanly.
 */
class ModelDownloadService : Service() {
    private val strings = NativeStrings()
    private val executor = Executors.newSingleThreadExecutor()
    private var cpuWakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var lastWakeLockRefreshMs: Long = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    private fun acquireLocks() {
        runCatching {
            val pm = applicationContext.getSystemService(PowerManager::class.java)
            val wl = cpuWakeLock ?: pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "tarkh:model_download")
                ?.apply { setReferenceCounted(false) }
                ?.also { cpuWakeLock = it }
            if (wl != null) {
                wl.acquire(WAKELOCK_WINDOW_MS)
                lastWakeLockRefreshMs = System.currentTimeMillis()
            }
        }
        runCatching {
            val wm = applicationContext.getSystemService(WifiManager::class.java)
            @Suppress("DEPRECATION")
            val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                WifiManager.WIFI_MODE_FULL_LOW_LATENCY
            } else {
                WifiManager.WIFI_MODE_FULL_HIGH_PERF
            }
            val wfl = wifiLock ?: wm?.createWifiLock(mode, "tarkh:model_download_wifi")
                ?.apply { setReferenceCounted(false) }
                ?.also { wifiLock = it }
            if (wfl != null && !wfl.isHeld) {
                wfl.acquire()
            }
        }
    }

    private fun refreshWakeLockIfNeeded(nowMs: Long) {
        if (nowMs - lastWakeLockRefreshMs < WAKELOCK_REFRESH_INTERVAL_MS) return
        val wl = cpuWakeLock ?: return
        runCatching {
            // cpuWakeLock is non-reference-counted, so re-acquiring safely extends its timeout
            // without accumulating extra references; releaseLocks() always releases it once.
            wl.acquire(WAKELOCK_WINDOW_MS)
            lastWakeLockRefreshMs = nowMs
        }
    }

    private fun releaseLocks() {
        cpuWakeLock?.let { lock ->
            if (lock.isHeld) runCatching { lock.release() }
        }
        wifiLock?.let { lock ->
            if (lock.isHeld) runCatching { lock.release() }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_CANCEL -> {
                cancelActive()
                return START_NOT_STICKY
            }
            ACTION_START -> {
                val job = pendingJob.getAndSet(null)
                if (job == null) {
                    if (!active.get()) {
                        stopSelf(startId)
                    }
                    return START_NOT_STICKY
                }
                strings.setLanguage(job.languageCode)
                ensureChannel()
                val initialNotif = buildNotification(
                    modelName = job.modelName,
                    percent = 0,
                    indeterminate = true,
                    speedBps = null,
                    etaSeconds = null,
                    activeSource = null,
                )
                runCatching {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        startForeground(
                            NOTIF_ID,
                            initialNotif,
                            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
                        )
                    } else {
                        startForeground(NOTIF_ID, initialNotif)
                    }
                }
                acquireLocks()
                executor.execute { runJob(job, startId) }
                return START_NOT_STICKY
            }
            else -> {
                if (!active.get()) stopSelf(startId)
                return START_NOT_STICKY
            }
        }
    }

    private fun isVpnTransportActive(): Boolean = runCatching {
        val cm = applicationContext.getSystemService(ConnectivityManager::class.java)
            ?: return@runCatching false
        val activeCaps = cm.activeNetwork?.let { cm.getNetworkCapabilities(it) }
        if (activeCaps?.hasTransport(NetworkCapabilities.TRANSPORT_VPN) == true) {
            return@runCatching true
        }
        @Suppress("DEPRECATION")
        cm.allNetworks.any { net ->
            cm.getNetworkCapabilities(net)?.hasTransport(NetworkCapabilities.TRANSPORT_VPN) == true
        }
    }.getOrDefault(false)

    private fun runJob(job: DownloadJob, startId: Int) {
        val downloader = ResumableDownloader(
            strings = strings,
            freeBytesProvider = { dir ->
                runCatching { StatFs(dir.apply { mkdirs() }.path).availableBytes }.getOrDefault(0L)
            },
            isVpnActive = ::isVpnTransportActive,
            downloadSource = job.downloadSource,
            preferChinaMirrors = job.preferChinaMirrors,
        )
        activeDownloader.set(downloader)
        var lastNotifUpdateMs = 0L
        try {
            val outcome = downloader.downloadBundle(
                destDir = job.destDir,
                modelId = job.modelId,
                modelName = job.modelName,
                items = job.items,
                cancelled = cancelFlag,
                preservePartOnCancel = timedOutFlag,
            ) { event ->
                activeFileName = event.fileName
                activeSource = event.activeSource
                activeBytes.set(event.fileBytes)
                activeTotal.set(event.fileTotal)
                lastProgress.set(if (event.active) event else null)
                dispatchProgress(event)

                val now = System.currentTimeMillis()
                if (event.active) {
                    refreshWakeLockIfNeeded(now)
                }
                if (event.active && (now - lastNotifUpdateMs >= 500L || event.overallFraction >= 0.99)) {
                    lastNotifUpdateMs = now
                    val pct = (event.overallFraction * 100.0).toInt().coerceIn(0, 100)
                    updateNotification(
                        buildNotification(
                            modelName = job.modelName,
                            percent = pct,
                            indeterminate = event.fileTotal <= 0L && event.overallFraction <= 0.0,
                            speedBps = event.bytesPerSecond,
                            etaSeconds = event.etaSeconds,
                            activeSource = event.activeSource,
                        ),
                    )
                }
            }
            activeError = null
            lastProgress.set(null)
            recordTerminalState(
                applicationContext,
                TerminalDownloadState(
                    status = "completed",
                    modelId = job.modelId,
                    modelName = job.modelName,
                    totalBytes = outcome.totalBytes,
                    activeSource = outcome.activeSource ?: activeSource,
                ),
            )
            job.onSuccess(outcome)
        } catch (t: Throwable) {
            val wasTimedOut = timedOutFlag.get()
            val wasCancelled = !wasTimedOut && (cancelFlag.get() || t is DownloadCancelledException)
            val friendly = when {
                wasTimedOut -> FriendlyDownloadException(
                    "service_timeout",
                    strings.text(
                        "Download paused by Android background limit. Tap to resume where it left off.",
                        "Téléchargement mis en pause par la limite Android. Touchez pour reprendre où il s’est arrêté.",
                    ),
                )
                wasCancelled -> FriendlyDownloadException(
                    "cancelled",
                    strings.text("Download canceled.", "Téléchargement annulé."),
                )
                t is FriendlyDownloadException -> t
                else -> downloader.translateThrowable(t)
            }
            activeError = if (wasCancelled) null else friendly.message
            lastProgress.set(null)
            val terminalStatus = if (wasCancelled) "cancelled" else "failed"
            recordTerminalState(
                applicationContext,
                TerminalDownloadState(
                    status = terminalStatus,
                    modelId = job.modelId,
                    modelName = job.modelName,
                    error = if (wasCancelled) null else friendly.message,
                    activeSource = activeSource,
                ),
            )
            dispatchProgress(
                DownloadProgressEvent(
                    active = false,
                    modelId = job.modelId,
                    modelName = job.modelName,
                    fileIndex = 1,
                    fileCount = job.items.size,
                    fileName = activeFileName,
                    fileBytes = activeBytes.get(),
                    fileTotal = activeTotal.get(),
                    overallFraction = 0.0,
                    error = if (wasCancelled) null else friendly.message,
                    activeSource = activeSource,
                    status = terminalStatus,
                ),
            )
            job.onFailure(friendly.code, friendly.message)
        } finally {
            activeDownloader.compareAndSet(downloader, null)
            active.set(false)
            timedOutFlag.set(false)
            releaseLocks()
            runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
            stopSelf(startId)
        }
    }

    private fun handleServiceTimeout(startId: Int) {
        timedOutFlag.set(true)
        cancelFlag.set(true)
        activeDownloader.get()?.abortActiveConnection()
        if (!active.get()) {
            timedOutFlag.set(false)
            releaseLocks()
            runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
            stopSelf(startId)
        }
        // When a job is active, abortActiveConnection() unwinds runJob() immediately so its
        // catch/finally records the paused terminal state, resets active=false, releases locks,
        // stops foreground, and calls stopSelf(startId) without killing executor prematurely.
    }

    override fun onTimeout(startId: Int) {
        handleServiceTimeout(startId)
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        handleServiceTimeout(startId)
    }

    override fun onDestroy() {
        cancelFlag.set(true)
        activeDownloader.getAndSet(null)?.abortActiveConnection()
        active.set(false)
        timedOutFlag.set(false)
        releaseLocks()
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
        runCatching { executor.shutdown() }
        super.onDestroy()
    }

    private fun ensureChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val nm = getSystemService(NotificationManager::class.java) ?: return
        if (nm.getNotificationChannel(CHANNEL_ID) != null) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            strings.text("Model downloads", "Téléchargements de modèles"),
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = strings.text(
                "Shows live progress for Tarkh offline model downloads.",
                "Affiche la progression en direct des téléchargements de modèles Tarkh.",
            )
            setShowBadge(false)
            enableLights(false)
            enableVibration(false)
            setSound(null, null)
        }
        nm.createNotificationChannel(channel)
    }

    private fun updateNotification(notification: Notification) {
        runCatching {
            val nm = getSystemService(NotificationManager::class.java) ?: return
            nm.notify(NOTIF_ID, notification)
        }
    }

    private fun buildNotification(
        modelName: String,
        percent: Int,
        indeterminate: Boolean,
        speedBps: Double?,
        etaSeconds: Int?,
        activeSource: String? = null,
    ): Notification {
        val pendingFlags = PendingIntent.FLAG_UPDATE_CURRENT or
            (if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) PendingIntent.FLAG_IMMUTABLE else 0)
        val launchIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val contentPending = PendingIntent.getActivity(this, 0, launchIntent, pendingFlags)

        val cancelIntent = Intent(this, ModelDownloadService::class.java).apply {
            action = ACTION_CANCEL
        }
        val cancelPending = PendingIntent.getService(this, 1, cancelIntent, pendingFlags)

        val sourceLabel = DownloadSource.displayNameForCode(activeSource)
        val details = buildList {
            add("$percent%")
            if (speedBps != null && speedBps > 0.0) {
                add(formatSpeed(speedBps))
            }
            if (etaSeconds != null && etaSeconds >= 0) {
                add(formatEta(etaSeconds))
            }
            if (sourceLabel.isNotEmpty()) {
                add(sourceLabel)
            }
        }.joinToString(" · ")

        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
        val cancelAction = Notification.Action.Builder(
            android.R.drawable.ic_menu_close_clear_cancel,
            strings.text("Cancel", "Annuler"),
            cancelPending,
        ).build()

        return builder
            .setContentTitle(
                strings.text("Downloading $modelName", "Téléchargement · $modelName"),
            )
            .setContentText(details)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(100, percent, indeterminate)
            .setContentIntent(contentPending)
            .addAction(cancelAction)
            .build()
    }

    private fun formatSpeed(bytesPerSecond: Double): String {
        val mbps = bytesPerSecond / (1024.0 * 1024.0)
        return if (mbps < 1.0) {
            "${(bytesPerSecond / 1024.0).toInt()} KB/s"
        } else {
            String.format(Locale.US, "%.1f MB/s", mbps)
        }
    }

    private fun formatEta(seconds: Int): String {
        if (seconds < 60) return "${seconds}s"
        val mins = seconds / 60
        val remSec = seconds % 60
        if (mins < 60) return if (remSec > 0) "${mins}m ${remSec}s" else "${mins}m"
        val hrs = mins / 60
        val remMin = mins % 60
        return "${hrs}h ${remMin}m"
    }

    internal data class DownloadJob(
        val destDir: File,
        val modelId: String,
        val modelName: String,
        val languageCode: String,
        val items: List<DownloadFileSpec>,
        val downloadSource: DownloadSource = DownloadSource.AUTO,
        val preferChinaMirrors: Boolean = false,
        val onSuccess: (BundleDownloadOutcome) -> Unit,
        val onFailure: (code: String, message: String) -> Unit,
    )

    internal data class StartResult(
        val started: Boolean,
        val errorCode: String? = null,
        val errorMessage: String? = null,
    )

    internal data class TerminalDownloadState(
        val status: String, // "completed" | "failed" | "cancelled"
        val modelId: String,
        val modelName: String,
        val error: String? = null,
        val totalBytes: Long = 0L,
        val activeSource: String? = null,
        val timestampMs: Long = System.currentTimeMillis(),
    ) {
        fun toMap(): Map<String, Any?> = mapOf(
            "status" to status,
            "modelId" to modelId,
            "modelName" to modelName,
            "error" to error,
            "totalBytes" to totalBytes,
            "activeSource" to activeSource,
            "timestampMs" to timestampMs,
        )

        fun toJsonString(): String = JSONObject()
            .put("status", status)
            .put("modelId", modelId)
            .put("modelName", modelName)
            .put("error", error ?: "")
            .put("totalBytes", totalBytes)
            .put("activeSource", activeSource ?: "")
            .put("timestampMs", timestampMs)
            .toString()

        companion object {
            fun fromJsonString(raw: String?): TerminalDownloadState? {
                val txt = raw?.trim().orEmpty()
                if (txt.isEmpty()) return null
                return runCatching {
                    val obj = JSONObject(txt)
                    val status = obj.optString("status", "").trim()
                    if (status !in setOf("completed", "failed", "cancelled")) return null
                    TerminalDownloadState(
                        status = status,
                        modelId = obj.optString("modelId", ""),
                        modelName = obj.optString("modelName", ""),
                        error = obj.optString("error", "").trim().takeIf { it.isNotEmpty() },
                        totalBytes = obj.optLong("totalBytes", 0L),
                        activeSource = obj.optString("activeSource", "").trim().takeIf { it.isNotEmpty() },
                        timestampMs = obj.optLong("timestampMs", 0L),
                    )
                }.getOrNull()
            }
        }
    }

    companion object {
        private const val CHANNEL_ID = "tarkh_model_downloads"
        private const val NOTIF_ID = 4110
        private const val ACTION_START = "dev.quanta.quanta_app.ACTION_DOWNLOAD_START"
        private const val ACTION_CANCEL = "dev.quanta.quanta_app.ACTION_DOWNLOAD_CANCEL"
        private const val PREFS_NAME = "tarkh_download_state"
        private const val KEY_TERMINAL_STATE = "terminal_state"
        private const val TERMINAL_TTL_MS = 10L * 60L * 1000L
        private const val WAKELOCK_WINDOW_MS = 2L * 60L * 60L * 1000L
        private const val WAKELOCK_REFRESH_INTERVAL_MS = 30L * 60L * 1000L

        private val active = AtomicBoolean(false)
        private val cancelFlag = AtomicBoolean(false)
        private val timedOutFlag = AtomicBoolean(false)
        private val pendingJob = AtomicReference<DownloadJob?>(null)
        private val activeDownloader = AtomicReference<ResumableDownloader?>(null)
        private val progressListener = AtomicReference<((DownloadProgressEvent) -> Unit)?>(null)
        private val lastProgress = AtomicReference<DownloadProgressEvent?>(null)
        private val terminalState = AtomicReference<TerminalDownloadState?>(null)
        @Volatile private var activeFileName: String = ""
        @Volatile private var activeSource: String? = null
        private val activeBytes = AtomicLong(0L)
        private val activeTotal = AtomicLong(0L)
        @Volatile private var activeError: String? = null

        fun isActive(): Boolean = active.get()
        fun currentFileName(): String = activeFileName
        fun currentActiveSource(): String? = activeSource
        fun currentBytes(): Long = activeBytes.get()
        fun currentTotal(): Long = activeTotal.get()
        fun lastError(): String? = activeError
        internal fun currentProgress(): DownloadProgressEvent? = lastProgress.get()

        private fun recordTerminalState(context: Context?, state: TerminalDownloadState) {
            terminalState.set(state)
            if (context != null) {
                runCatching {
                    context.applicationContext
                        .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                        .edit()
                        .putString(KEY_TERMINAL_STATE, state.toJsonString())
                        .apply()
                }
            }
        }

        internal fun clearTerminalState(context: Context?) {
            terminalState.set(null)
            if (context != null) {
                runCatching {
                    context.applicationContext
                        .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                        .edit()
                        .remove(KEY_TERMINAL_STATE)
                        .apply()
                }
            }
        }

        internal fun consumeTerminalState(context: Context?): TerminalDownloadState? {
            if (active.get()) return null
            val inMem = terminalState.getAndSet(null)
            val persisted = if (context != null) {
                runCatching {
                    val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                    val raw = prefs.getString(KEY_TERMINAL_STATE, null)
                    if (raw != null) {
                        prefs.edit().remove(KEY_TERMINAL_STATE).apply()
                    }
                    TerminalDownloadState.fromJsonString(raw)
                }.getOrNull()
            } else null
            val picked = inMem ?: persisted ?: return null
            if (picked.timestampMs > 0L && System.currentTimeMillis() - picked.timestampMs > TERMINAL_TTL_MS) {
                return null
            }
            return picked
        }

        internal fun setProgressListener(listener: ((DownloadProgressEvent) -> Unit)?) {
            progressListener.set(listener)
            val snap = lastProgress.get()
            if (listener != null && snap != null && snap.active) {
                listener(snap)
            }
        }

        private fun dispatchProgress(event: DownloadProgressEvent) {
            progressListener.get()?.invoke(event)
        }

        internal fun startBundleDownload(
            context: Context,
            destDir: File,
            modelId: String,
            modelName: String,
            languageCode: String,
            items: List<DownloadFileSpec>,
            downloadSource: DownloadSource = DownloadSourceStore.get(context),
            preferChinaMirrors: Boolean = DownloadSourceResolver.prefersChinaMirrors(languageCode),
            onSuccess: (BundleDownloadOutcome) -> Unit,
            onFailure: (code: String, message: String) -> Unit,
        ): StartResult {
            if (!active.compareAndSet(false, true)) {
                val busyStrings = NativeStrings().apply { setLanguage(languageCode) }
                val current = activeFileName
                return StartResult(
                    started = false,
                    errorCode = "busy",
                    errorMessage = busyStrings.text(
                        "A download is already in progress ($current).",
                        "Un téléchargement est déjà en cours ($current).",
                    ),
                )
            }
            cancelFlag.set(false)
            timedOutFlag.set(false)
            clearTerminalState(context)
            activeFileName = items.firstOrNull()?.safeName.orEmpty()
            activeSource = DownloadSourceResolver.priorityOrder(downloadSource, preferChinaMirrors).first().code
            activeBytes.set(0L)
            activeTotal.set(0L)
            activeError = null
            val resolvedName = modelName.ifBlank { activeFileName }
            pendingJob.set(
                DownloadJob(
                    destDir = destDir,
                    modelId = modelId,
                    modelName = resolvedName,
                    languageCode = languageCode,
                    items = items,
                    downloadSource = downloadSource,
                    preferChinaMirrors = preferChinaMirrors,
                    onSuccess = onSuccess,
                    onFailure = onFailure,
                ),
            )
            val intent = Intent(context.applicationContext, ModelDownloadService::class.java).apply {
                action = ACTION_START
            }
            return try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    context.applicationContext.startForegroundService(intent)
                } else {
                    context.applicationContext.startService(intent)
                }
                StartResult(started = true)
            } catch (t: Throwable) {
                pendingJob.set(null)
                active.set(false)
                val failStrings = NativeStrings().apply { setLanguage(languageCode) }
                val msg = failStrings.text(
                    "Could not start background download service. Reopen Tarkh and retry.",
                    "Impossible de démarrer le service de téléchargement en arrière-plan. Rouvrez Tarkh et réessayez.",
                )
                activeError = msg
                recordTerminalState(
                    context,
                    TerminalDownloadState(
                        status = "failed",
                        modelId = modelId,
                        modelName = resolvedName,
                        error = msg,
                    ),
                )
                StartResult(
                    started = false,
                    errorCode = "service_error",
                    errorMessage = msg,
                )
            }
        }

        fun cancelActive(): Boolean {
            val wasActive = active.get()
            timedOutFlag.set(false)
            cancelFlag.set(true)
            activeDownloader.get()?.abortActiveConnection()
            return wasActive
        }
    }
}
