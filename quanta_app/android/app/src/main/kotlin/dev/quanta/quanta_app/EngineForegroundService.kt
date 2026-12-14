package dev.quanta.quanta_app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager

/**
 * Low-noise foreground service that elevates Tarkh + its native libquanta_core.so child
 * to foreground priority (low oom_score_adj) while a local model is loaded.
 *
 * Holds only PARTIAL_WAKE_LOCK while the engine is active so inference stays smooth when
 * serving over USB-C / Bluetooth and lets Android's lmkd reclaim idle background apps cleanly
 * when Tarkh reserves anonymous RAM (--ram-reserve-mib). Wi-Fi radio locks are managed strictly
 * by [RemoteBridge] ONLY when the user opts into Wi-Fi LAN sharing (0 mW overhead when OFF).
 */
class EngineForegroundService : Service() {
    private var cpuWakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    private fun acquireLocks() {
        runCatching {
            val pm = applicationContext.getSystemService(PowerManager::class.java)
            val wl = cpuWakeLock ?: pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "tarkh:engine_fg")
                ?.apply { setReferenceCounted(false) }
                ?.also { cpuWakeLock = it }
            if (wl != null && !wl.isHeld) {
                wl.acquire(4L * 60L * 60L * 1000L) // 4h safety cap, released immediately on stop/destroy
            }
        }
    }

    private fun releaseLocks() {
        cpuWakeLock?.let { lock ->
            if (lock.isHeld) runCatching { lock.release() }
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            releaseLocks()
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }
        val title = intent?.getStringExtra(EXTRA_TITLE) ?: "Tarkh"
        val body = intent?.getStringExtra(EXTRA_BODY) ?: "Local model active"
        val stopLabel = intent?.getStringExtra(EXTRA_STOP_LABEL) ?: "Stop server"
        ensureChannel()
        val notification = buildNotification(title, body, stopLabel)
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(NOTIF_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
            } else {
                startForeground(NOTIF_ID, notification)
            }
        }
        acquireLocks()
        return START_NOT_STICKY
    }

    override fun onTimeout(startId: Int) {
        releaseLocks()
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
        stopSelf(startId)
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        releaseLocks()
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
        stopSelf(startId)
    }

    override fun onDestroy() {
        releaseLocks()
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
        super.onDestroy()
    }

    private fun ensureChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val nm = getSystemService(NotificationManager::class.java) ?: return
        if (nm.getNotificationChannel(CHANNEL_ID) != null) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Tarkh Engine Priority",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Keeps Tarkh local AI inference protected from OS memory eviction."
            setShowBadge(false)
            enableLights(false)
            enableVibration(false)
            setSound(null, null)
        }
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(title: String, body: String, stopLabel: String): Notification {
        val launchIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val stopConfirmIntent = Intent(this, MainActivity::class.java).apply {
            action = ACTION_CONFIRM_STOP_SERVER
            putExtra(EXTRA_CONFIRM_STOP_SERVER, true)
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_NEW_TASK
        }
        val pendingFlags = PendingIntent.FLAG_UPDATE_CURRENT or
            (if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) PendingIntent.FLAG_IMMUTABLE else 0)
        val pending = PendingIntent.getActivity(this, 0, launchIntent, pendingFlags)
        val stopConfirmPending = PendingIntent.getActivity(this, 1, stopConfirmIntent, pendingFlags)
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
        val stopAction = Notification.Action.Builder(
            android.R.drawable.ic_lock_power_off,
            stopLabel,
            stopConfirmPending,
        ).build()
        return builder
            .setContentTitle(title)
            .setContentText(body)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setOngoing(true)
            .setVisibility(Notification.VISIBILITY_PUBLIC)
            .setContentIntent(pending)
            .addAction(stopAction)
            .build()
    }

    companion object {
        private const val CHANNEL_ID = "tarkh_engine_priority"
        private const val NOTIF_ID = 4109
        private const val ACTION_START = "dev.quanta.quanta_app.ACTION_ENGINE_START"
        private const val ACTION_STOP = "dev.quanta.quanta_app.ACTION_ENGINE_STOP"
        const val ACTION_CONFIRM_STOP_SERVER = "dev.quanta.quanta_app.ACTION_CONFIRM_STOP_SERVER"
        const val EXTRA_CONFIRM_STOP_SERVER = "confirm_stop_server"
        private const val EXTRA_TITLE = "title"
        private const val EXTRA_BODY = "body"
        private const val EXTRA_STOP_LABEL = "stop_label"

        fun start(context: Context, title: String, body: String, stopLabel: String = "Stop server") {
            runCatching {
                val intent = Intent(context, EngineForegroundService::class.java).apply {
                    action = ACTION_START
                    putExtra(EXTRA_TITLE, title)
                    putExtra(EXTRA_BODY, body)
                    putExtra(EXTRA_STOP_LABEL, stopLabel)
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    context.startForegroundService(intent)
                } else {
                    context.startService(intent)
                }
            }
        }

        fun stop(context: Context) {
            runCatching {
                val intent = Intent(context, EngineForegroundService::class.java).apply {
                    action = ACTION_STOP
                }
                context.stopService(intent)
            }
        }
    }
}
