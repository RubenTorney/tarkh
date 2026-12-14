package dev.quanta.quanta_app

import android.Manifest
import android.annotation.SuppressLint
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothGatt
import android.bluetooth.BluetoothGattCharacteristic
import android.bluetooth.BluetoothGattServer
import android.bluetooth.BluetoothGattServerCallback
import android.bluetooth.BluetoothGattService
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothServerSocket
import android.bluetooth.BluetoothSocket
import android.bluetooth.le.AdvertiseCallback
import android.bluetooth.le.AdvertiseData
import android.bluetooth.le.AdvertiseSettings
import android.bluetooth.le.BluetoothLeAdvertiser
import android.content.Context
import android.content.pm.PackageManager
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.ParcelUuid
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.EOFException
import java.io.File
import java.io.IOException
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.net.URLDecoder
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import org.json.JSONArray
import org.json.JSONObject

/**
 * Zero-reload wireless compute bridge for Tarkh (`quanta_core` remains bound safely on 127.0.0.1:<enginePort>
 * with Bearer API-key authentication enforced on every request).
 *
 * Exposes two optional wireless transports so the user can unplug USB-C for 25W–45W fast charging:
 *  1. Wi-Fi LAN TCP relay: binds strictly to the device's private LAN IPv4 (RFC1918 / hotspot), never cellular,
 *     with TCP_NODELAY for sub-millisecond SSE streaming + mDNS/NSD `_tarkh._tcp` auto-discovery.
 *  2. Bluetooth RFCOMM/SPP multiplexed relay (`TKBT` v1 framed streams): supports concurrent HTTP/SSE connections
 *     over a single encrypted paired Bluetooth RFCOMM socket with zero Wi-Fi or USB-C needed.
 */
internal class RemoteBridge(
    private val context: Context?,
    private val strings: NativeStrings,
    private val pairedStore: PairedClientStore = SharedPreferencesPairedClientStore(requireNotNull(context)),
    private val clockMs: () -> Long = System::currentTimeMillis,
    private val deviceNameProvider: () -> String = { Build.MODEL ?: "Android" },
    private val sessionsDirProvider: () -> File = {
        File(requireNotNull(context).noBackupFilesDir, "chats")
    },
    private val preferredUsbPort: Int = 8080,
    private val maxPairRequestsPerMinute: Int = 5,
) {
    constructor(context: Context, strings: NativeStrings) : this(
        context = context,
        strings = strings,
        pairedStore = SharedPreferencesPairedClientStore(context),
    )

    companion object {
        // Standard Bluetooth SIG Serial Port Profile UUID (creates COMx on Windows, /dev/cu.* on macOS,
        // and works natively with Linux BlueZ 5 ProfileManager1 without --compat / sdptool).
        val BT_STANDARD_SPP_UUID: UUID = UUID.fromString("00001101-0000-1000-8000-00805F9B34FB")
        // Legacy custom Tarkh SPP UUID (kept active alongside standard SPP for backward compatibility).
        val BT_SPP_UUID: UUID = UUID.fromString("7a8e4c20-5f11-4b9a-9e21-8c3d4f6a1b90")
        val BT_BLE_SERVICE_UUID: UUID = UUID.fromString("7a8e4c21-5f11-4b9a-9e21-8c3d4f6a1b90")
        val BT_BLE_PSM_CHAR_UUID: UUID = UUID.fromString("7a8e4c22-5f11-4b9a-9e21-8c3d4f6a1b90")
        const val BT_STANDARD_SPP_NAME = "Tarkh Serial Bridge"
        const val BT_SERVICE_NAME = "Tarkh Compute API"
        const val NSD_TYPE = "_tarkh._tcp."

        internal const val FRAME_OPEN: Byte = 1
        internal const val FRAME_DATA: Byte = 2
        internal const val FRAME_CLOSE: Byte = 3
        internal const val FRAME_PING: Byte = 4
        internal const val FRAME_PONG: Byte = 5
        internal const val FRAME_HALF_CLOSE: Byte = 6
        internal const val MAX_FRAME_LEN = 65536
        internal const val BT_WRITE_QUEUE_CAPACITY = 128
        internal const val BT_KEEPALIVE_PING_MS = 20_000L
        internal const val BT_IDLE_TIMEOUT_MS = 55_000L
        internal const val PAIR_REQUEST_TTL_MS = 60_000L
        internal const val PAIR_RATE_WINDOW_MS = 60_000L
        // Wi-Fi server exposure is disabled in v2.0 (USB-C with 1-Tap Pairing + Bluetooth only).
        internal const val WIFI_SHARING_ENABLED = false
        private val LOCAL_ORIGIN_REGEX = Regex(
            "^https?://(127\\.0\\.0\\.1|localhost|\\[::1\\])(:\\d+)?$",
            RegexOption.IGNORE_CASE,
        )
    }

    private class PendingPairing(
        val requestId: String,
        val clientName: String,
        val rawCode: String,
        val displayCode: String,
        var expiresAtMs: Long,
        var status: String = "pending",
        var oneTimeToken: String? = null,
        var tokenDelivered: Boolean = false,
    )

    private sealed class BtWriteOp {
        class Data(val bytes: ByteArray) : BtWriteOp()
        object HalfClose : BtWriteOp()
        object Close : BtWriteOp()
    }

    private class BtStreamEntry(
        val writeQueue: LinkedBlockingQueue<BtWriteOp> = LinkedBlockingQueue(BT_WRITE_QUEUE_CAPACITY),
        val closed: AtomicBoolean = AtomicBoolean(false),
    ) {
        @Volatile var socket: Socket? = null
        fun closeNow() {
            if (closed.compareAndSet(false, true)) {
                runCatching { socket?.close() }
                writeQueue.clear()
                writeQueue.offer(BtWriteOp.Close)
            }
        }
    }

    private val lock = Any()
    private val pool = Executors.newCachedThreadPool()
    private val scheduler = Executors.newSingleThreadScheduledExecutor()

    @Volatile private var enginePort: Int = 0
    @Volatile private var engineModelAlias: String = "quanta-local"
    @Volatile private var engineApiKey: String = ""

    // Continuity / Handoff control plane state
    private val autoUnloadOnExit = AtomicBoolean(false)
    private val handoffActive = AtomicBoolean(false)
    private val hadConnectedClient = AtomicBoolean(false)
    private val handoffSeq = AtomicLong(0)
    @Volatile private var handoffPayloadJson: String? = null
    @Volatile private var handoffTargetName: String? = null
    @Volatile private var lastConnectedClientName: String? = null
    @Volatile private var handoffTimestampMs: Long = 0L
    @Volatile private var pendingUnloadTask: ScheduledFuture<*>? = null
    @Volatile private var onRemoteShutdown: ((String) -> Unit)? = null
    @Volatile private var onContinuityChanged: ((Map<String, Any?>) -> Unit)? = null
    @Volatile private var onPairingRequest: ((Map<String, Any?>) -> Unit)? = null
    @Volatile private var isEngineAlive: (() -> Boolean)? = null
    @Volatile private var onListModels: (() -> String)? = null
    @Volatile private var onLoadModel: ((String, Int, String) -> Map<String, Any?>)? = null
    @Volatile private var onDownloadModel: ((String, String) -> Map<String, Any?>)? = null
    @Volatile private var onCancelDownload: (() -> Boolean)? = null
    @Volatile private var onApiBusyChanged: ((Boolean) -> Unit)? = null
    private val activeApiRequests = AtomicInteger(0)
    private val apiBusyNotified = AtomicBoolean(false)
    @Volatile private var pendingApiIdleTask: ScheduledFuture<*>? = null

    private fun beginApiActivity() {
        activeApiRequests.incrementAndGet()
        synchronized(lock) {
            pendingApiIdleTask?.cancel(false)
            pendingApiIdleTask = null
        }
        if (apiBusyNotified.compareAndSet(false, true)) {
            runCatching { onApiBusyChanged?.invoke(true) }
        }
    }

    private fun endApiActivity() {
        val rem = activeApiRequests.updateAndGet { cur -> (cur - 1).coerceAtLeast(0) }
        if (rem == 0) {
            synchronized(lock) {
                pendingApiIdleTask?.cancel(false)
                pendingApiIdleTask = scheduler.schedule({
                    if (activeApiRequests.get() == 0 && apiBusyNotified.compareAndSet(true, false)) {
                        runCatching { onApiBusyChanged?.invoke(false) }
                    }
                }, 45L, TimeUnit.SECONDS)
            }
        }
    }

    private val pairingLock = Any()
    private val pendingPairings = LinkedHashMap<String, PendingPairing>()
    private val pairRequestWindowMs = ArrayDeque<Long>()

    private class SseClient(
        val id: Long,
        val socket: Socket,
        val out: java.io.OutputStream,
    ) {
        val writeLock = Any()
        fun sendEvent(event: String, jsonData: String): Boolean = synchronized(writeLock) {
            return runCatching {
                val msg = "event: $event\ndata: $jsonData\n\n".toByteArray(Charsets.UTF_8)
                out.write(msg)
                out.flush()
                true
            }.getOrDefault(false)
        }
        fun sendComment(comment: String): Boolean = synchronized(writeLock) {
            return runCatching {
                out.write(": $comment\n\n".toByteArray(Charsets.UTF_8))
                out.flush()
                true
            }.getOrDefault(false)
        }
    }

    private val sseSeq = AtomicLong(0)
    private val sseClients = CopyOnWriteArrayList<SseClient>()
    private val sessionFileLock = Any()
    private val sessionsFile by lazy {
        File(sessionsDirProvider().apply { mkdirs() }, "peer_web_sessions.json")
    }

    // Lightweight loopback USB-C proxy on 127.0.0.1:8080 (fallback if busy) so `adb -d forward tcp:8080 tcp:8080`
    // serves BOTH /v1/*, the zero-install TarkhWebApp (/), /tarkh/* Continuity, and non-blocking /health mid-generation.
    @Volatile private var usbServer: ServerSocket? = null
    @Volatile private var usbPort: Int = 0

    // Internal loopback mux so Bluetooth/BLE L2CAP streams also reach /tarkh/*, /health & Web UI!
    @Volatile private var btMuxServer: ServerSocket? = null
    @Volatile private var btMuxPort: Int = 0

    // Wi-Fi LAN relay state (opt-in only; WifiLock acquired ONLY while wifiRunning == true)
    private val wifiRunning = AtomicBoolean(false)
    @Volatile private var wifiServer: ServerSocket? = null
    @Volatile private var wifiHost: String? = null
    @Volatile private var wifiPort: Int = 0
    @Volatile private var wifiError: String? = null
    @Volatile private var nsdListener: NsdManager.RegistrationListener? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private val wifiActiveClients = AtomicInteger(0)

    // Bluetooth RFCOMM (Standard SIG SPP + Legacy Custom SPP) + BLE L2CAP CoC relay state
    private val btRunning = AtomicBoolean(false)
    @Volatile private var btStandardServer: BluetoothServerSocket? = null
    @Volatile private var btServer: BluetoothServerSocket? = null
    @Volatile private var btL2capServer: BluetoothServerSocket? = null
    @Volatile private var btBlePsm: Int = 0
    @Volatile private var btGattServer: BluetoothGattServer? = null
    @Volatile private var btAdvertiser: BluetoothLeAdvertiser? = null
    @Volatile private var btAdvertiseCallback: AdvertiseCallback? = null
    private val btActiveSockets = ConcurrentHashMap<BluetoothSocket, String>()
    @Volatile private var btPeerName: String? = null
    @Volatile private var btError: String? = null

    fun setCallbacks(
        onShutdown: ((String) -> Unit)?,
        onChanged: ((Map<String, Any?>) -> Unit)? = null,
        engineAlive: (() -> Boolean)? = null,
        listModels: (() -> String)? = null,
        loadModel: ((String, Int, String) -> Map<String, Any?>)? = null,
        downloadModel: ((String, String) -> Map<String, Any?>)? = null,
        cancelDownload: (() -> Boolean)? = null,
        pairingRequest: ((Map<String, Any?>) -> Unit)? = null,
        apiBusyChanged: ((Boolean) -> Unit)? = null,
    ) {
        onRemoteShutdown = onShutdown
        onContinuityChanged = onChanged
        if (engineAlive != null) isEngineAlive = engineAlive
        if (listModels != null) onListModels = listModels
        if (loadModel != null) onLoadModel = loadModel
        if (downloadModel != null) onDownloadModel = downloadModel
        if (cancelDownload != null) onCancelDownload = cancelDownload
        if (pairingRequest != null) onPairingRequest = pairingRequest
        if (apiBusyChanged != null) onApiBusyChanged = apiBusyChanged
    }

    fun respondPairingRequest(
        requestId: String,
        approved: Boolean,
        code: String? = null,
    ): Map<String, Any?> {
        val now = clockMs()
        val outcome: Map<String, Any?> = synchronized(pairingLock) {
            pruneExpiredPairingsLocked(now)
            val entry = pendingPairings[requestId]
            if (entry == null || entry.status != "pending" || now > entry.expiresAtMs) {
                if (entry != null && entry.status == "pending") {
                    entry.status = "expired"
                }
                mapOf("ok" to false, "status" to "expired", "requestId" to requestId)
            } else if (!approved) {
                entry.status = "denied"
                entry.oneTimeToken = null
                mapOf("ok" to true, "status" to "denied", "requestId" to requestId)
            } else {
                val normalizedCode = code?.replace("-", "")?.replace(" ", "")?.trim().orEmpty()
                val codeMatches = normalizedCode.isNotEmpty() &&
                    MessageDigest.isEqual(
                        entry.rawCode.toByteArray(Charsets.UTF_8),
                        normalizedCode.toByteArray(Charsets.UTF_8),
                    )
                if (!codeMatches) {
                    mapOf("ok" to false, "status" to "code_mismatch", "requestId" to requestId)
                } else {
                    val token = TokenCrypto.generatePairedToken()
                    val tokenHash = TokenCrypto.sha256Hex(token)
                    pairedStore.add(
                        PairedClientRecord(
                            id = requestId,
                            clientName = entry.clientName,
                            createdAtMs = now,
                            tokenHash = tokenHash,
                            lastUsedAtMs = now,
                        ),
                    )
                    entry.oneTimeToken = token
                    entry.tokenDelivered = false
                    entry.status = "approved"
                    entry.expiresAtMs = now + PAIR_REQUEST_TTL_MS
                    mapOf(
                        "ok" to true,
                        "status" to "approved",
                        "requestId" to requestId,
                        "clientName" to entry.clientName,
                    )
                }
            }
        }
        onContinuityChanged?.invoke(status())
        return outcome
    }

    fun listPairedClients(): List<Map<String, Any>> =
        pairedStore.list().map { it.toPublicMap() }

    fun revokePairedClient(id: String): Map<String, Any?> {
        val trimmed = id.trim()
        synchronized(pairingLock) {
            if (trimmed.isNotEmpty()) {
                pairedStore.remove(trimmed)
                pendingPairings[trimmed]?.let { entry ->
                    entry.oneTimeToken = null
                    if (entry.status == "pending" || entry.status == "approved") {
                        entry.status = "denied"
                    }
                }
            }
        }
        val st = status()
        onContinuityChanged?.invoke(st)
        return st
    }

    fun revokeAllPairedClients(): Map<String, Any?> {
        synchronized(pairingLock) {
            pairedStore.clearAll()
            for (entry in pendingPairings.values) {
                entry.oneTimeToken = null
                if (entry.status == "pending" || entry.status == "approved") {
                    entry.status = "denied"
                }
            }
            pendingPairings.clear()
        }
        val st = status()
        onContinuityChanged?.invoke(st)
        return st
    }

    private fun pruneExpiredPairingsLocked(now: Long) {
        val iter = pendingPairings.entries.iterator()
        while (iter.hasNext()) {
            val e = iter.next().value
            if (now > e.expiresAtMs) {
                e.oneTimeToken = null
                if (e.status == "pending") {
                    e.status = "expired"
                }
                // Keep recently expired/denied entries for 60s so polling clients see exact status.
                if (now > e.expiresAtMs + PAIR_REQUEST_TTL_MS) {
                    iter.remove()
                }
            }
        }
    }

    fun ensureUsbReady(): Int = synchronized(lock) { ensureUsbProxyLocked() }

    fun updateTarget(port: Int, modelAlias: String, apiKey: String = engineApiKey) {
        synchronized(lock) {
            enginePort = port
            engineModelAlias = modelAlias
            if (apiKey.isNotEmpty()) engineApiKey = apiKey
            ensureUsbProxyLocked()
        }
        broadcastSse(
            "ready",
            JSONObject()
                .put("deviceName", deviceNameProvider())
                .put("model", modelAlias)
                .put("running", port > 0)
                .put("autoUnloadOnExit", autoUnloadOnExit.get())
                .toString(),
        )
    }

    fun updateApiKey(apiKey: String) {
        engineApiKey = apiKey
    }

    fun setBluetoothError(error: String?): Map<String, Any?> = synchronized(lock) {
        btError = error
        statusLocked()
    }

    fun setAutoUnloadOnExit(enabled: Boolean): Map<String, Any?> {
        autoUnloadOnExit.set(enabled)
        if (!enabled) cancelPendingUnload()
        broadcastSse(
            "config",
            JSONObject().put("autoUnloadOnExit", enabled).toString(),
        )
        return status()
    }

    fun triggerHandoff(
        title: String,
        messagesJson: String,
        targetName: String?,
        autoUnload: Boolean,
    ): Map<String, Any?> {
        autoUnloadOnExit.set(autoUnload)
        cancelPendingUnload()
        val seq = handoffSeq.incrementAndGet()
        val now = clockMs()
        handoffTimestampMs = now
        handoffTargetName = targetName?.trim()?.takeIf { it.isNotEmpty() }
        handoffActive.set(true)
        val parsedMsgs = runCatching { JSONArray(messagesJson) }.getOrElse { JSONArray() }
        val payload = JSONObject()
            .put("seq", seq)
            .put("direction", "right-to-left")
            .put("deviceName", deviceNameProvider())
            .put("model", engineModelAlias)
            .put("title", title)
            .put("targetName", handoffTargetName ?: "")
            .put("autoUnloadOnExit", autoUnload)
            .put("ts", now)
            .put("messages", parsedMsgs)
            .toString()
        handoffPayloadJson = payload
        broadcastSse("handoff", payload)
        val st = status()
        onContinuityChanged?.invoke(st)
        return st
    }

    fun reclaimHandoff(): Map<String, Any?> {
        handoffActive.set(false)
        hadConnectedClient.set(false)
        handoffTargetName = null
        cancelPendingUnload()
        broadcastSse("reclaimed", JSONObject().put("deviceName", deviceNameProvider()).toString())
        val st = status()
        onContinuityChanged?.invoke(st)
        return st
    }

    private fun broadcastSse(event: String, jsonData: String) {
        for (client in sseClients) {
            if (!client.sendEvent(event, jsonData)) {
                sseClients.remove(client)
                runCatching { client.socket.close() }
            }
        }
    }

    private fun cancelPendingUnload() {
        synchronized(lock) {
            pendingUnloadTask?.cancel(false)
            pendingUnloadTask = null
        }
    }

    private fun scheduleGraceUnload(reason: String, delaySeconds: Long = 12L) {
        if (!autoUnloadOnExit.get()) return
        synchronized(lock) {
            pendingUnloadTask?.cancel(false)
            pendingUnloadTask = scheduler.schedule({
                if (autoUnloadOnExit.get() && sseClients.isEmpty()) {
                    handoffActive.set(false)
                    onRemoteShutdown?.invoke(reason)
                }
            }, delaySeconds, TimeUnit.SECONDS)
        }
    }

    private fun ensureUsbProxyLocked(): Int {
        if (usbServer?.isClosed == false && usbPort > 0) return usbPort
        val loopback = InetAddress.getByName("127.0.0.1")
        val srv = if (preferredUsbPort <= 0) {
            ServerSocket().apply {
                reuseAddress = true
                bind(InetSocketAddress(loopback, 0), 32)
            }
        } else {
            runCatching {
                ServerSocket().apply {
                    reuseAddress = true
                    bind(InetSocketAddress(loopback, preferredUsbPort), 32)
                }
            }.getOrElse {
                runCatching {
                    ServerSocket().apply {
                        reuseAddress = true
                        bind(InetSocketAddress(loopback, preferredUsbPort + 1), 32)
                    }
                }.getOrElse {
                    ServerSocket().apply {
                        reuseAddress = true
                        bind(InetSocketAddress(loopback, 0), 32)
                    }
                }
            }
        }
        usbServer = srv
        usbPort = srv.localPort
        pool.execute {
            while (!srv.isClosed) {
                val c = try {
                    srv.accept()
                } catch (_: IOException) {
                    break
                }
                pool.execute { proxyTcpClient(c, countAsWifi = false, isUsbLoopback = true) }
            }
        }
        return usbPort
    }

    private fun ensureBtMuxLocked(): Int {
        // Keep Bluetooth mux strictly separate from usbServer so Bluetooth/BLE ALWAYS enforces Bearer API key auth!
        if (btMuxServer?.isClosed == false && btMuxPort > 0) return btMuxPort
        val mux = ServerSocket().apply {
            reuseAddress = true
            bind(InetSocketAddress(InetAddress.getByName("127.0.0.1"), 0), 32)
        }
        btMuxServer = mux
        btMuxPort = mux.localPort
        pool.execute {
            while (!mux.isClosed) {
                val c = try {
                    mux.accept()
                } catch (_: IOException) {
                    break
                }
                pool.execute { proxyTcpClient(c, countAsWifi = false, isUsbLoopback = false) }
            }
        }
        return btMuxPort
    }

    fun hasBluetoothPermission(): Boolean {
        val ctx = context ?: return false
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return true
        return ctx.checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT) ==
            PackageManager.PERMISSION_GRANTED
    }

    fun hasBluetoothAdvertisePermission(): Boolean {
        val ctx = context ?: return false
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return true
        return ctx.checkSelfPermission(Manifest.permission.BLUETOOTH_ADVERTISE) ==
            PackageManager.PERMISSION_GRANTED
    }

    fun detectLanIpv4(): String? {
        val candidates = mutableListOf<Pair<Int, String>>()
        val ifaces = runCatching { NetworkInterface.getNetworkInterfaces() }.getOrNull() ?: return null
        while (ifaces.hasMoreElements()) {
            val iface = ifaces.nextElement()
            val up = runCatching { iface.isUp && !iface.isLoopback && !iface.isPointToPoint }.getOrDefault(false)
            if (!up) continue
            val name = iface.name.lowercase()
            // Skip cellular, VPN, WireGuard/Tailscale, and CLAT/ePDG tunnels so we never bind outside home box LAN.
            if (name.startsWith("rmnet") || name.startsWith("v4-rmnet") || name.startsWith("ccmni") ||
                name.startsWith("pdp") || name.startsWith("tun") || name.startsWith("ppp") ||
                name.startsWith("dummy") || name.startsWith("wg") || name.startsWith("tailscale") ||
                name.startsWith("epdg") || name.startsWith("clat") || name == "lo"
            ) {
                continue
            }
            val priority = when {
                name.startsWith("wlan") -> 0
                name.startsWith("ap") || name.startsWith("swlan") -> 1
                name.startsWith("eth") -> 2
                else -> 3
            }
            val addrs = iface.inetAddresses
            while (addrs.hasMoreElements()) {
                val addr = addrs.nextElement()
                if (addr is Inet4Address && !addr.isLoopbackAddress && isPrivateIpv4(addr)) {
                    candidates.add(priority to (addr.hostAddress ?: continue))
                }
            }
        }
        return candidates.minByOrNull { it.first }?.second
    }

    private fun isPrivateIpv4(addr: Inet4Address): Boolean {
        val b = addr.address
        val b0 = b[0].toInt() and 0xFF
        val b1 = b[1].toInt() and 0xFF
        return b0 == 10 ||
            (b0 == 172 && b1 in 16..31) ||
            (b0 == 192 && b1 == 168)
    }

    private fun acquireWifiLockLocked() {
        val ctx = context ?: return
        runCatching {
            val wm = ctx.applicationContext.getSystemService(WifiManager::class.java) ?: return
            @Suppress("DEPRECATION")
            val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                WifiManager.WIFI_MODE_FULL_LOW_LATENCY
            } else {
                WifiManager.WIFI_MODE_FULL_HIGH_PERF
            }
            val lockRef = wifiLock ?: wm.createWifiLock(mode, "tarkh:wifi_lan_optin")
                ?.apply { setReferenceCounted(false) }
                ?.also { wifiLock = it }
            if (lockRef != null && !lockRef.isHeld) {
                lockRef.acquire()
            }
        }
    }

    private fun releaseWifiLockLocked() {
        wifiLock?.let { lockRef ->
            if (lockRef.isHeld) runCatching { lockRef.release() }
        }
    }

    fun setWifiEnabled(enabled: Boolean): Map<String, Any?> {
        synchronized(lock) {
            if (!enabled || !WIFI_SHARING_ENABLED) {
                stopWifiLocked()
                wifiError = if (enabled && !WIFI_SHARING_ENABLED) {
                    strings.text(
                        "Wi-Fi sharing is temporarily disabled. Use USB-C or Bluetooth.",
                        "Le partage Wi-Fi est désactivé pour le moment. Utilisez USB-C ou Bluetooth.",
                    )
                } else {
                    null
                }
                return statusLocked()
            }
            if (wifiRunning.get() && wifiServer?.isClosed == false) {
                return statusLocked()
            }
            stopWifiLocked()
            wifiError = null
            val lanIp = detectLanIpv4()
            if (lanIp == null) {
                wifiError = strings.text(
                    "Connect to your Wi-Fi router / box (or Phone Hotspot) first.",
                    "Connectez-vous d’abord au Wi-Fi de votre box (ou activez le partage de connexion).",
                )
                return statusLocked()
            }
            val bindAddr = InetAddress.getByName(lanIp)
            val server = runCatching {
                ServerSocket().apply {
                    reuseAddress = true
                    bind(InetSocketAddress(bindAddr, 8080), 32)
                }
            }.getOrElse {
                runCatching {
                    ServerSocket().apply {
                        reuseAddress = true
                        bind(InetSocketAddress(bindAddr, 8081), 32)
                    }
                }.getOrElse {
                    ServerSocket().apply {
                        reuseAddress = true
                        bind(InetSocketAddress(bindAddr, 0), 32)
                    }
                }
            }
            wifiServer = server
            wifiHost = lanIp
            wifiPort = server.localPort
            wifiRunning.set(true)
            acquireWifiLockLocked()
            registerMdnsLocked(server.localPort)
            pool.execute { acceptWifiLoop(server) }
            return statusLocked()
        }
    }

    private fun registerMdnsLocked(port: Int) {
        unregisterMdnsLocked()
        val ctx = context ?: return
        runCatching {
            val nsd = ctx.getSystemService(NsdManager::class.java) ?: return
            val info = NsdServiceInfo().apply {
                serviceName = "Tarkh-${deviceNameProvider().replace(" ", "-")}"
                serviceType = NSD_TYPE
                setPort(port)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP) {
                    setAttribute("api", "/v1")
                    setAttribute("model", engineModelAlias.take(32))
                }
            }
            val listener = object : NsdManager.RegistrationListener {
                override fun onServiceRegistered(serviceInfo: NsdServiceInfo) {}
                override fun onRegistrationFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {}
                override fun onServiceUnregistered(serviceInfo: NsdServiceInfo) {}
                override fun onUnregistrationFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {}
            }
            nsd.registerService(info, NsdManager.PROTOCOL_DNS_SD, listener)
            nsdListener = listener
        }
    }

    private fun unregisterMdnsLocked() {
        val listener = nsdListener ?: return
        nsdListener = null
        val ctx = context ?: return
        runCatching {
            ctx.getSystemService(NsdManager::class.java)?.unregisterService(listener)
        }
    }

    private fun acceptWifiLoop(server: ServerSocket) {
        while (wifiRunning.get() && !server.isClosed) {
            val client = try {
                server.accept()
            } catch (_: IOException) {
                break
            }
            // Enforce private IPv4 LAN client addresses only (reject IPv6 / non-RFC1918 WAN peers).
            val remote = client.inetAddress
            if (remote !is Inet4Address || (!remote.isLoopbackAddress && !isPrivateIpv4(remote))) {
                runCatching { client.close() }
                continue
            }
            pool.execute { proxyTcpClient(client) }
        }
    }

    private fun allowedLocalOrigin(origin: String?): String? {
        val trimmed = origin?.trim().orEmpty()
        if (trimmed.isEmpty()) return null
        return if (LOCAL_ORIGIN_REGEX.matches(trimmed)) trimmed else null
    }

    private fun isTokenAuthorized(provided: String): Boolean {
        if (provided.isBlank()) return false
        val expected = engineApiKey
        if (expected.isNotEmpty() &&
            MessageDigest.isEqual(
                expected.toByteArray(Charsets.UTF_8),
                provided.toByteArray(Charsets.UTF_8),
            )
        ) {
            return true
        }
        return pairedStore.matchesToken(provided, clockMs())
    }

    private fun extractBearerToken(headers: Map<String, String>): String {
        val auth = headers["authorization"].orEmpty().trim()
        return if (auth.startsWith("Bearer ", ignoreCase = true)) {
            auth.substring(7).trim()
        } else {
            ""
        }
    }

    private fun proxyTcpClient(
        client: Socket,
        countAsWifi: Boolean = true,
        isUsbLoopback: Boolean = false,
    ) {
        if (countAsWifi) wifiActiveClients.incrementAndGet()
        val isLoopback = isUsbLoopback && client.inetAddress.isLoopbackAddress
        var upstream: Socket? = null
        try {
            client.tcpNoDelay = true
            val clientIn = BufferedInputStream(client.getInputStream(), 16384)
            val firstLine = readAsciiLine(clientIn, 8192) ?: return
            val parts = firstLine.split(' ')
            if (parts.size >= 2) {
                val method = parts[0].uppercase()
                val rawTarget = parts[1]
                val path = rawTarget.substringBefore('?')
                if (method == "OPTIONS") {
                    val (reqHeaders, _) = readHttpHeadersAndBody(clientIn, maxBodyBytes = 0)
                    val origin = reqHeaders["origin"]
                    val corsOrigin = if (path.startsWith("/tarkh/pair/")) null else allowedLocalOrigin(origin)
                    writeHttpResponse(
                        client.getOutputStream(),
                        "204 No Content",
                        "text/plain",
                        ByteArray(0),
                        corsOrigin = corsOrigin,
                    )
                    return
                }
                if (maybeServeWebApp(firstLine, clientIn, client.getOutputStream())) {
                    return
                }
                if (method == "GET" && path == "/health") {
                    val (reqHeaders, _) = readHttpHeadersAndBody(clientIn, maxBodyBytes = 0)
                    val corsOrigin = allowedLocalOrigin(reqHeaders["origin"])
                    val alive = (isEngineAlive?.invoke() ?: true) && enginePort > 0
                    if (alive) {
                        val payload = JSONObject()
                            .put("status", "ok")
                            .put("engine", "tarkh")
                            .toString()
                        writeJsonResponse(client.getOutputStream(), "200 OK", payload, corsOrigin = corsOrigin)
                    } else {
                        writeJsonResponse(
                            client.getOutputStream(),
                            "503 Service Unavailable",
                            """{"status":"stopped"}""",
                            corsOrigin = corsOrigin,
                        )
                    }
                    return
                }
                if (path.startsWith("/tarkh/")) {
                    handleTarkhControlRequest(method, rawTarget, clientIn, client, isLoopback)
                    return
                }
            }

            // Enforce Bearer authentication on ALL forwarded routes (/v1/*, /props, etc.)
            // on EVERY transport including USB-C loopback — zero unauthenticated access!
            val headerBlock = StringBuilder(firstLine).append("\r\n")
            val incomingHeaders = mutableMapOf<String, String>()
            while (true) {
                val line = readAsciiLine(clientIn, 8192) ?: break
                if (line.isEmpty()) break
                val colon = line.indexOf(':')
                val lowerName = if (colon > 0) line.substring(0, colon).trim().lowercase() else ""
                if (colon > 0) {
                    incomingHeaders[lowerName] = line.substring(colon + 1).trim()
                }
                if (lowerName == "connection" || lowerName == "keep-alive" || lowerName == "proxy-connection" || lowerName == "authorization") {
                    continue
                }
                headerBlock.append(line).append("\r\n")
            }
            val corsOrigin = allowedLocalOrigin(incomingHeaders["origin"])
            val providedToken = extractBearerToken(incomingHeaders)
            if (!isTokenAuthorized(providedToken)) {
                writeJsonResponse(
                    client.getOutputStream(),
                    "401 Unauthorized",
                    """{"error":{"message":"Unauthorized. Pair this client or provide a valid Bearer token.","type":"authentication_error"}}""",
                    corsOrigin = corsOrigin,
                )
                return
            }
            // Client is authenticated (either via engineApiKey or an approved per-PC paired token).
            // Translate to the local quanta_core LLAMA_API_KEY when forwarding upstream.
            if (engineApiKey.isNotEmpty()) {
                headerBlock.append("Authorization: Bearer ").append(engineApiKey).append("\r\n")
            }
            headerBlock.append("Connection: close\r\n\r\n")

            val targetPort = enginePort
            if (targetPort <= 0) {
                writeJsonResponse(
                    client.getOutputStream(),
                    "503 Service Unavailable",
                    """{"error":{"message":"No model loaded on phone yet.","type":"engine_stopped"}}""",
                    corsOrigin = corsOrigin,
                )
                return
            }

            upstream = try {
                Socket().apply {
                    tcpNoDelay = true
                    connect(InetSocketAddress("127.0.0.1", targetPort), 3000)
                }
            } catch (_: IOException) {
                writeJsonResponse(
                    client.getOutputStream(),
                    "503 Service Unavailable",
                    """{"error":{"message":"Engine is starting or unavailable.","type":"engine_unavailable"}}""",
                    corsOrigin = corsOrigin,
                )
                return
            }
            val up = upstream
            beginApiActivity()
            try {
                val upOut = up.getOutputStream()
                upOut.write(headerBlock.toString().toByteArray(Charsets.ISO_8859_1))
                upOut.flush()
                val t1 = pool.submit { copyStream(clientIn, upOut, up) }
                proxyUpstreamResponseWithCors(
                    up.getInputStream(),
                    client.getOutputStream(),
                    client,
                    corsOrigin = corsOrigin,
                )
                // Upstream closed after sending full response (Connection: close).
                // Do NOT block indefinitely on t1.get(): HTTP/1.1 clients rarely half-close
                // their write side before reading EOF, which previously hung Bluetooth streams!
                runCatching { client.close() }
                runCatching { t1.get(250, TimeUnit.MILLISECONDS) }
                t1.cancel(true)
            } finally {
                endApiActivity()
            }
        } catch (_: Exception) {
            // Normal EOF / disconnect
        } finally {
            runCatching { upstream?.close() }
            runCatching { client.close() }
            if (countAsWifi) {
                wifiActiveClients.updateAndGet { cur -> (cur - 1).coerceAtLeast(0) }
            }
        }
    }

    private fun proxyUpstreamResponseWithCors(
        rawIn: java.io.InputStream,
        dstOut: java.io.OutputStream,
        dstSock: Socket,
        corsOrigin: String? = null,
    ) {
        val upIn = BufferedInputStream(rawIn, 16384)
        val statusLine = readAsciiLine(upIn, 8192) ?: return
        if (!statusLine.startsWith("HTTP/")) {
            dstOut.write((statusLine + "\r\n").toByteArray(Charsets.ISO_8859_1))
            dstOut.flush()
            copyStream(upIn, dstOut, dstSock)
            return
        }
        val respHeaders = StringBuilder(statusLine).append("\r\n")
        while (true) {
            val line = readAsciiLine(upIn, 8192) ?: break
            if (line.isEmpty()) break
            val colon = line.indexOf(':')
            if (colon > 0) {
                val hName = line.substring(0, colon).trim().lowercase()
                if (hName == "access-control-allow-origin" ||
                    hName == "access-control-allow-headers" ||
                    hName == "access-control-allow-methods"
                ) {
                    continue
                }
            }
            respHeaders.append(line).append("\r\n")
        }
        if (corsOrigin != null) {
            respHeaders.append("Access-Control-Allow-Origin: ").append(corsOrigin).append("\r\n")
            respHeaders.append("Vary: Origin\r\n")
            respHeaders.append("Access-Control-Allow-Headers: Authorization, Content-Type\r\n")
            respHeaders.append("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n")
        }
        respHeaders.append("\r\n")
        dstOut.write(respHeaders.toString().toByteArray(Charsets.ISO_8859_1))
        dstOut.flush()
        copyStream(upIn, dstOut, dstSock)
    }

    private fun readHttpHeadersAndBody(
        inp: BufferedInputStream,
        maxBodyBytes: Int = 2 * 1024 * 1024,
    ): Pair<Map<String, String>, ByteArray> {
        val headers = mutableMapOf<String, String>()
        while (true) {
            val line = readAsciiLine(inp, 4096) ?: break
            if (line.isEmpty()) break
            val idx = line.indexOf(':')
            if (idx > 0) {
                headers[line.substring(0, idx).trim().lowercase()] = line.substring(idx + 1).trim()
            }
        }
        val contentLen = (headers["content-length"]?.toIntOrNull() ?: 0).coerceIn(0, maxBodyBytes)
        if (contentLen <= 0) return headers to ByteArray(0)
        val body = ByteArray(contentLen)
        var off = 0
        while (off < contentLen) {
            val n = inp.read(body, off, contentLen - off)
            if (n <= 0) break
            off += n
        }
        return headers to if (off == contentLen) body else body.copyOf(off)
    }

    private fun extractQueryParam(rawTarget: String, key: String): String? {
        val q = rawTarget.substringAfter('?', "")
        if (q.isEmpty()) return null
        for (pair in q.split('&')) {
            val eq = pair.indexOf('=')
            val k = if (eq >= 0) pair.substring(0, eq) else pair
            if (k == key) {
                val v = if (eq >= 0) pair.substring(eq + 1) else ""
                return runCatching { URLDecoder.decode(v, "UTF-8") }.getOrDefault(v)
            }
        }
        return null
    }

    private fun isControlAuthorized(
        headers: Map<String, String>,
        rawTarget: String,
        allowQueryKey: Boolean = false,
    ): Boolean {
        val bearer = extractBearerToken(headers)
        if (bearer.isNotEmpty()) return isTokenAuthorized(bearer)
        if (allowQueryKey) {
            val queryKey = extractQueryParam(rawTarget, "key").orEmpty().trim()
            if (queryKey.isNotEmpty()) return isTokenAuthorized(queryKey)
        }
        return false
    }

    private fun writeHttpResponse(
        out: java.io.OutputStream,
        status: String,
        contentType: String,
        body: ByteArray,
        corsOrigin: String? = null,
    ) {
        val sb = StringBuilder()
            .append("HTTP/1.1 ").append(status).append("\r\n")
            .append("Content-Type: ").append(contentType).append("\r\n")
            .append("Content-Length: ").append(body.size).append("\r\n")
            .append("Cache-Control: no-store\r\n")
        if (corsOrigin != null) {
            sb.append("Access-Control-Allow-Origin: ").append(corsOrigin).append("\r\n")
            sb.append("Vary: Origin\r\n")
            sb.append("Access-Control-Allow-Headers: Authorization, Content-Type\r\n")
            sb.append("Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n")
        }
        sb.append("Connection: close\r\n\r\n")
        out.write(sb.toString().toByteArray(Charsets.US_ASCII))
        if (body.isNotEmpty()) out.write(body)
        out.flush()
    }

    private fun writeJsonResponse(
        out: java.io.OutputStream,
        status: String,
        json: String,
        corsOrigin: String? = null,
    ) {
        writeHttpResponse(
            out,
            status,
            "application/json; charset=utf-8",
            json.toByteArray(Charsets.UTF_8),
            corsOrigin = corsOrigin,
        )
    }

    private fun handlePairRequest(
        method: String,
        headers: Map<String, String>,
        bodyBytes: ByteArray,
        out: java.io.OutputStream,
        isLoopback: Boolean,
    ) {
        if (!isLoopback) {
            writeJsonResponse(out, "403 Forbidden", """{"error":"loopback_only"}""")
            return
        }
        if (method != "POST") {
            writeJsonResponse(out, "405 Method Not Allowed", """{"error":"method_not_allowed"}""")
            return
        }
        val origin = headers["origin"]?.trim().orEmpty()
        if (origin.isNotEmpty() && allowedLocalOrigin(origin) == null) {
            writeJsonResponse(out, "403 Forbidden", """{"error":"forbidden_origin"}""")
            return
        }
        val now = clockMs()
        val parsed = runCatching { JSONObject(String(bodyBytes, Charsets.UTF_8)) }.getOrNull()
        val rawName = parsed?.optString("client_name", "")
            ?.replace(Regex("[\\p{Cntrl}]"), "")
            ?.trim()
            .orEmpty()
        val clientName = rawName.ifEmpty { "Desktop Client" }.take(48)

        var conflictRetryAfterSec = 0L
        var rateLimited = false
        val created: PendingPairing? = synchronized(pairingLock) {
            pruneExpiredPairingsLocked(now)
            val activePending = pendingPairings.values.firstOrNull {
                it.status == "pending" && now <= it.expiresAtMs
            }
            if (activePending != null) {
                conflictRetryAfterSec = ((activePending.expiresAtMs - now + 999L) / 1000L).coerceAtLeast(1L)
                null
            } else {
                while (pairRequestWindowMs.isNotEmpty() && now - pairRequestWindowMs.first() >= PAIR_RATE_WINDOW_MS) {
                    pairRequestWindowMs.removeFirst()
                }
                if (pairRequestWindowMs.size >= maxPairRequestsPerMinute) {
                    rateLimited = true
                    null
                } else {
                    pairRequestWindowMs.addLast(now)
                    val requestId = TokenCrypto.generateRequestId()
                    val (rawCode, displayCode) = TokenCrypto.generateSixDigitCode()
                    val entry = PendingPairing(
                        requestId = requestId,
                        clientName = clientName,
                        rawCode = rawCode,
                        displayCode = displayCode,
                        expiresAtMs = now + PAIR_REQUEST_TTL_MS,
                    )
                    pendingPairings[requestId] = entry
                    entry
                }
            }
        }
        if (conflictRetryAfterSec > 0L) {
            writeJsonResponse(
                out,
                "409 Conflict",
                """{"error":"pairing_busy","retry_after":$conflictRetryAfterSec}""",
            )
            return
        }
        if (rateLimited || created == null) {
            writeJsonResponse(
                out,
                "429 Too Many Requests",
                """{"error":"rate_limited","retry_after":60}""",
            )
            return
        }
        val eventPayload = mapOf<String, Any?>(
            "requestId" to created.requestId,
            "clientName" to created.clientName,
            "code" to created.rawCode,
            "displayCode" to created.displayCode,
            "expiresAtMs" to created.expiresAtMs,
            "expiresInSeconds" to (PAIR_REQUEST_TTL_MS / 1000L).toInt(),
        )
        runCatching { onPairingRequest?.invoke(eventPayload) }
        val resp = JSONObject()
            .put("request_id", created.requestId)
            .put("client_name", created.clientName)
            .put("code", created.displayCode)
            .put("raw_code", created.rawCode)
            .put("status", "pending")
            .put("expires_in", (PAIR_REQUEST_TTL_MS / 1000L).toInt())
            .toString()
        writeJsonResponse(out, "200 OK", resp)
    }

    private fun handlePairStatus(
        method: String,
        rawTarget: String,
        headers: Map<String, String>,
        out: java.io.OutputStream,
        isLoopback: Boolean,
    ) {
        if (!isLoopback) {
            writeJsonResponse(out, "403 Forbidden", """{"error":"loopback_only"}""")
            return
        }
        if (method != "GET") {
            writeJsonResponse(out, "405 Method Not Allowed", """{"error":"method_not_allowed"}""")
            return
        }
        val origin = headers["origin"]?.trim().orEmpty()
        if (origin.isNotEmpty() && allowedLocalOrigin(origin) == null) {
            writeJsonResponse(out, "403 Forbidden", """{"error":"forbidden_origin"}""")
            return
        }
        val requestId = extractQueryParam(rawTarget, "id")?.trim().orEmpty()
        if (requestId.isEmpty()) {
            writeJsonResponse(out, "400 Bad Request", """{"error":"missing_id"}""")
            return
        }
        val now = clockMs()
        val respJson: String = synchronized(pairingLock) {
            pruneExpiredPairingsLocked(now)
            val entry = pendingPairings[requestId]
            if (entry == null) {
                JSONObject().put("status", "expired").toString()
            } else {
                when (entry.status) {
                    "pending" -> {
                        if (now > entry.expiresAtMs) {
                            entry.status = "expired"
                            JSONObject().put("status", "expired").toString()
                        } else {
                            JSONObject().put("status", "pending").toString()
                        }
                    }
                    "approved" -> {
                        val tok = entry.oneTimeToken
                        if (tok != null) {
                            entry.oneTimeToken = null
                            entry.tokenDelivered = true
                            JSONObject()
                                .put("status", "approved")
                                .put("token", tok)
                                .toString()
                        } else {
                            JSONObject().put("status", "approved").toString()
                        }
                    }
                    "denied" -> JSONObject().put("status", "denied").toString()
                    else -> JSONObject().put("status", "expired").toString()
                }
            }
        }
        writeJsonResponse(out, "200 OK", respJson)
    }

    private fun handleTarkhControlRequest(
        method: String,
        rawTarget: String,
        inp: BufferedInputStream,
        client: Socket,
        isLoopback: Boolean = false,
    ) {
        val out = client.getOutputStream()
        val path = rawTarget.substringBefore('?')
        val (headers, bodyBytes) = readHttpHeadersAndBody(inp)
        val corsOrigin = if (path.startsWith("/tarkh/pair/")) null else allowedLocalOrigin(headers["origin"])

        if (method == "OPTIONS") {
            writeHttpResponse(out, "204 No Content", "text/plain", ByteArray(0), corsOrigin = corsOrigin)
            return
        }

        // Unauthenticated loopback-only 1-Tap Pairing endpoints
        if (path == "/tarkh/pair/request") {
            handlePairRequest(method, headers, bodyBytes, out, isLoopback)
            return
        }
        if (path == "/tarkh/pair/status") {
            handlePairStatus(method, rawTarget, headers, out, isLoopback)
            return
        }

        // Strict Bearer authentication on ALL other /tarkh/* routes — even on USB-C loopback!
        val allowQueryKey = (method == "GET" && path == "/tarkh/events")
        if (!isControlAuthorized(headers, rawTarget, allowQueryKey = allowQueryKey)) {
            writeJsonResponse(
                out,
                "401 Unauthorized",
                """{"error":"unauthorized"}""",
                corsOrigin = corsOrigin,
            )
            return
        }

        when {
            method == "GET" && path == "/tarkh/events" -> {
                val clientName = extractQueryParam(rawTarget, "client")?.trim()?.takeIf { it.isNotEmpty() }
                    ?: summarizeUserAgent(headers["user-agent"])
                handleSseStream(client, out, clientName, corsOrigin = corsOrigin)
            }

            method == "GET" && path == "/tarkh/control/status" -> {
                val alive = (isEngineAlive?.invoke() ?: false) && enginePort > 0
                val obj = JSONObject()
                    .put("ok", true)
                    .put("running", alive)
                    .put("idle", !alive)
                    .put("usbNoAuth", false)
                    .put("pairingSupported", true)
                    .put("deviceName", deviceNameProvider())
                    .put("model", if (alive) engineModelAlias else "")
                    .put("enginePort", enginePort)
                    .put("usbPort", usbPort)
                    .put("activeClients", sseClients.size)
                    .put("pairedClientsCount", pairedStore.list().size)
                    .put("handoffActive", handoffActive.get())
                    .put("handoffSeq", handoffSeq.get())
                    .put("autoUnloadOnExit", autoUnloadOnExit.get())
                    .put("storageMode", "server")
                writeJsonResponse(out, "200 OK", obj.toString(), corsOrigin = corsOrigin)
            }

            method == "GET" && path == "/tarkh/models" -> {
                val json = runCatching { onListModels?.invoke() }.getOrNull()
                    ?: """{"installed":[],"catalog":[],"running":false}"""
                writeJsonResponse(out, "200 OK", json, corsOrigin = corsOrigin)
            }

            method == "POST" && path == "/tarkh/models/load" -> {
                val obj = runCatching { JSONObject(String(bodyBytes, Charsets.UTF_8)) }.getOrNull()
                val modelId = obj?.optString("id", "")?.trim().orEmpty()
                val ctx = (obj?.optInt("context", 4096) ?: 4096).coerceIn(512, 262144)
                val codec = obj?.optString("codec", "latin")?.trim()?.ifEmpty { "latin" } ?: "latin"
                if (modelId.isEmpty() || onLoadModel == null) {
                    writeJsonResponse(out, "400 Bad Request", """{"ok":false,"error":"missing_model_id"}""", corsOrigin = corsOrigin)
                } else {
                    beginApiActivity()
                    try {
                        val started = onLoadModel!!.invoke(modelId, ctx, codec)
                        val resp = JSONObject()
                            .put("ok", true)
                            .put("model", started["model"] ?: engineModelAlias)
                            .put("port", started["port"] ?: enginePort)
                            .put("engine", started["engine"] ?: "quanta_core")
                        writeJsonResponse(out, "200 OK", resp.toString(), corsOrigin = corsOrigin)
                    } catch (t: Throwable) {
                        val err = JSONObject()
                            .put("ok", false)
                            .put("error", t.message ?: t.toString())
                        writeJsonResponse(out, "500 Internal Server Error", err.toString(), corsOrigin = corsOrigin)
                    } finally {
                        endApiActivity()
                    }
                }
            }

            method == "POST" && path == "/tarkh/models/download" -> {
                val obj = runCatching { JSONObject(String(bodyBytes, Charsets.UTF_8)) }.getOrNull()
                val url = obj?.optString("url", "")?.trim().orEmpty()
                val fileName = obj?.optString("fileName", "")?.trim().orEmpty()
                if (!url.startsWith("https://huggingface.co/") || fileName.isEmpty() || onDownloadModel == null) {
                    writeJsonResponse(out, "400 Bad Request", """{"ok":false,"error":"invalid_download_request"}""", corsOrigin = corsOrigin)
                } else {
                    try {
                        val res = onDownloadModel!!.invoke(url, fileName)
                        val resp = JSONObject()
                        for ((k, v) in res) resp.put(k, v)
                        writeJsonResponse(out, "200 OK", resp.toString(), corsOrigin = corsOrigin)
                    } catch (t: Throwable) {
                        writeJsonResponse(
                            out,
                            "500 Internal Server Error",
                            JSONObject().put("ok", false).put("error", t.message ?: t.toString()).toString(),
                            corsOrigin = corsOrigin,
                        )
                    }
                }
            }

            method == "DELETE" && path == "/tarkh/models/download" -> {
                val cancelled = runCatching { onCancelDownload?.invoke() ?: false }.getOrDefault(false)
                writeJsonResponse(out, "200 OK", JSONObject().put("ok", true).put("cancelled", cancelled).toString(), corsOrigin = corsOrigin)
            }

            method == "POST" && path == "/tarkh/control/shutdown" -> {
                cancelPendingUnload()
                handoffActive.set(false)
                writeJsonResponse(out, "200 OK", """{"ok":true,"status":"unloading"}""", corsOrigin = corsOrigin)
                broadcastSse("shutdown", JSONObject().put("reason", "remote_user").toString())
                pool.execute {
                    runCatching { Thread.sleep(150) }
                    onRemoteShutdown?.invoke("remote_user")
                }
            }

            method == "POST" && path == "/tarkh/control/disconnect" -> {
                val grace = 12L
                writeJsonResponse(
                    out,
                    "200 OK",
                    JSONObject()
                        .put("ok", true)
                        .put("autoUnloadOnExit", autoUnloadOnExit.get())
                        .put("graceSeconds", grace)
                        .toString(),
                    corsOrigin = corsOrigin,
                )
                if (autoUnloadOnExit.get()) {
                    scheduleGraceUnload("web_closed", grace)
                }
            }

            method == "POST" && path == "/tarkh/control/auto_unload" -> {
                val obj = runCatching { JSONObject(String(bodyBytes, Charsets.UTF_8)) }.getOrNull()
                val enabled = obj?.optBoolean("enabled", true) ?: true
                setAutoUnloadOnExit(enabled)
                writeJsonResponse(
                    out,
                    "200 OK",
                    JSONObject().put("ok", true).put("autoUnloadOnExit", enabled).toString(),
                    corsOrigin = corsOrigin,
                )
            }

            method == "GET" && path == "/tarkh/sessions" -> {
                writeJsonResponse(out, "200 OK", loadServerSessionsJson(), corsOrigin = corsOrigin)
            }

            (method == "PUT" || method == "POST") && path == "/tarkh/sessions" -> {
                val payload = String(bodyBytes, Charsets.UTF_8)
                val count = upsertServerSession(payload)
                writeJsonResponse(
                    out,
                    "200 OK",
                    JSONObject().put("ok", true).put("count", count).toString(),
                    corsOrigin = corsOrigin,
                )
            }

            method == "DELETE" && path.startsWith("/tarkh/sessions/") -> {
                val rawId = path.removePrefix("/tarkh/sessions/").trim()
                val id = runCatching { URLDecoder.decode(rawId, "UTF-8") }.getOrDefault(rawId)
                val count = deleteServerSession(id)
                writeJsonResponse(
                    out,
                    "200 OK",
                    JSONObject().put("ok", true).put("count", count).toString(),
                    corsOrigin = corsOrigin,
                )
            }

            else -> {
                writeJsonResponse(out, "404 Not Found", """{"error":"not_found"}""", corsOrigin = corsOrigin)
            }
        }
    }

    private fun summarizeUserAgent(ua: String?): String? {
        val raw = ua.orEmpty().lowercase()
        if (raw.isEmpty()) return null
        return when {
            raw.contains("ipad") -> "iPad Web"
            raw.contains("iphone") -> "iPhone Web"
            raw.contains("macintosh") -> "Mac Web"
            raw.contains("android") -> "Tablette Web"
            raw.contains("dart/") -> "Tarkh App"
            raw.contains("windows") -> "PC Web"
            raw.contains("linux") -> "Linux Web"
            else -> "Client Web"
        }
    }

    private fun handleSseStream(
        client: Socket,
        out: java.io.OutputStream,
        clientName: String? = null,
        corsOrigin: String? = null,
    ) {
        val sseHeaders = buildString {
            append("HTTP/1.1 200 OK\r\n")
            append("Content-Type: text/event-stream; charset=utf-8\r\n")
            append("Cache-Control: no-cache, no-store\r\n")
            append("Connection: keep-alive\r\n")
            append("X-Accel-Buffering: no\r\n")
            if (corsOrigin != null) {
                append("Access-Control-Allow-Origin: ").append(corsOrigin).append("\r\n")
                append("Vary: Origin\r\n")
            }
            append("\r\n")
        }.toByteArray(Charsets.US_ASCII)
        out.write(sseHeaders)
        out.flush()

        cancelPendingUnload()
        hadConnectedClient.set(true)
        if (!clientName.isNullOrBlank()) {
            lastConnectedClientName = clientName.take(48)
        }
        val entry = SseClient(sseSeq.incrementAndGet(), client, out)
        sseClients.add(entry)
        onContinuityChanged?.invoke(status())

        try {
            val ready = JSONObject()
                .put("deviceName", deviceNameProvider())
                .put("model", engineModelAlias)
                .put("autoUnloadOnExit", autoUnloadOnExit.get())
                .put("handoffActive", handoffActive.get())
                .put("handoffSeq", handoffSeq.get())
                .toString()
            if (!entry.sendEvent("ready", ready)) return

            val latest = handoffPayloadJson
            val ageMs = clockMs() - handoffTimestampMs
            if (handoffActive.get() && latest != null && ageMs < 180_000L) {
                if (!entry.sendEvent("handoff", latest)) return
            }

            // 5s heartbeat ensures dead/closed tabs are evicted well within the 12s grace window.
            client.soTimeout = 5_000
            val rawIn = client.getInputStream()
            while (wifiRunning.get() || btRunning.get() || (usbServer?.isClosed == false)) {
                try {
                    val b = rawIn.read()
                    if (b == -1) break
                } catch (_: java.net.SocketTimeoutException) {
                    if (!entry.sendComment("ping")) break
                }
            }
        } finally {
            sseClients.remove(entry)
            onContinuityChanged?.invoke(status())
            if (sseClients.isEmpty() && autoUnloadOnExit.get() && (handoffActive.get() || hadConnectedClient.get())) {
                scheduleGraceUnload("client_disconnected", 12L)
            }
        }
    }

    private fun loadServerSessionsJson(): String = synchronized(sessionFileLock) {
        if (!sessionsFile.isFile) return "[]"
        return runCatching {
            val txt = sessionsFile.readText(Charsets.UTF_8).trim()
            if (txt.startsWith("[")) txt else "[]"
        }.getOrDefault("[]")
    }

    private fun writeSessionsFileAtomic(json: String): Boolean {
        val tmp = File(sessionsFile.parentFile, "${sessionsFile.name}.tmp")
        return try {
            tmp.writeText(json, Charsets.UTF_8)
            if (!tmp.renameTo(sessionsFile)) {
                runCatching { tmp.delete() }
                false
            } else {
                true
            }
        } catch (_: Throwable) {
            runCatching { tmp.delete() }
            false
        }
    }

    private fun upsertServerSession(rawJson: String): Int = synchronized(sessionFileLock) {
        val incoming = runCatching { JSONObject(rawJson) }.getOrNull() ?: return 0
        val id = incoming.optString("id", "").trim()
        if (id.isEmpty()) return 0
        val existing = runCatching { JSONArray(loadServerSessionsJson()) }.getOrElse { JSONArray() }
        val list = mutableListOf<JSONObject>()
        for (i in 0 until existing.length()) {
            val obj = existing.optJSONObject(i) ?: continue
            if (obj.optString("id") != id) list.add(obj)
        }
        incoming.put("updatedAt", clockMs())
        list.add(0, incoming)
        val capped = JSONArray()
        for (item in list.take(50)) capped.put(item)
        if (!writeSessionsFileAtomic(capped.toString())) return existing.length()
        capped.length()
    }

    private fun deleteServerSession(id: String): Int = synchronized(sessionFileLock) {
        val existing = runCatching { JSONArray(loadServerSessionsJson()) }.getOrElse { JSONArray() }
        val kept = JSONArray()
        for (i in 0 until existing.length()) {
            val obj = existing.optJSONObject(i) ?: continue
            if (obj.optString("id") != id) kept.put(obj)
        }
        if (!writeSessionsFileAtomic(kept.toString())) return existing.length()
        kept.length()
    }

    private fun readAsciiLine(inp: BufferedInputStream, maxBytes: Int): String? {
        val sb = StringBuilder()
        var count = 0
        while (count < maxBytes) {
            val b = inp.read()
            if (b == -1) return if (sb.isEmpty()) null else sb.toString()
            count++
            if (b == '\n'.code) break
            if (b != '\r'.code) sb.append(b.toChar())
        }
        return sb.toString()
    }

    private fun maybeServeWebApp(
        requestLine: String,
        inp: BufferedInputStream,
        out: java.io.OutputStream,
    ): Boolean {
        val ctx = context ?: return false
        val parts = requestLine.split(' ')
        if (parts.size < 2) return false
        val method = parts[0].uppercase()
        if (method != "GET" && method != "HEAD") return false
        val path = parts[1].substringBefore('?')
        val (contentType, payload, cacheHeader) = when (path) {
            "/", "/index.html" -> Triple(
                "text/html; charset=utf-8",
                TarkhWebApp.indexHtmlBytes(ctx),
                "no-store",
            )
            "/manifest.webmanifest" -> Triple(
                "application/manifest+json; charset=utf-8",
                TarkhWebApp.MANIFEST_JSON.toByteArray(Charsets.UTF_8),
                "no-store",
            )
            "/favicon.svg" -> Triple(
                "image/svg+xml; charset=utf-8",
                TarkhWebApp.faviconSvgBytes(),
                "public, max-age=3600",
            )
            "/favicon.png", "/favicon.ico", "/apple-touch-icon.png" -> Triple(
                "image/png",
                TarkhWebApp.faviconPngBytes(ctx),
                "public, max-age=3600",
            )
            else -> return false
        }
        // Drain incoming HTTP request headers cleanly to avoid kernel TCP RST on close.
        readHttpHeadersAndBody(inp, maxBodyBytes = 0)
        val headers = (
            "HTTP/1.1 200 OK\r\n" +
                "Content-Type: $contentType\r\n" +
                "Content-Length: ${payload.size}\r\n" +
                "Cache-Control: $cacheHeader\r\n" +
                "Connection: close\r\n\r\n"
            ).toByteArray(Charsets.US_ASCII)
        out.write(headers)
        if (method != "HEAD") {
            out.write(payload)
        }
        out.flush()
        return true
    }

    private fun copyStream(src: java.io.InputStream, dst: java.io.OutputStream, dstSock: Socket) {
        val buf = ByteArray(16384)
        try {
            while (true) {
                val n = src.read(buf)
                if (n <= 0) break
                dst.write(buf, 0, n)
                dst.flush()
            }
        } catch (_: IOException) {
            // Closed
        } finally {
            runCatching { dstSock.shutdownOutput() }
        }
    }

    @SuppressLint("MissingPermission")
    private fun openRfcommServer(
        adapter: BluetoothAdapter,
        name: String,
        uuid: UUID,
    ): BluetoothServerSocket {
        return try {
            // Insecure RFCOMM allows Windows COMx, macOS /dev/cu.*, and Linux BlueZ 5 "Just Works"
            // pairings without strict MITM level-3 rejections. End-to-end 96-bit tk-... Bearer auth
            // remains enforced on every /v1/* and /tarkh/* request.
            adapter.listenUsingInsecureRfcommWithServiceRecord(name, uuid)
        } catch (_: Exception) {
            adapter.listenUsingRfcommWithServiceRecord(name, uuid)
        }
    }

    @SuppressLint("MissingPermission")
    fun setBluetoothEnabled(enabled: Boolean): Map<String, Any?> {
        synchronized(lock) {
            if (!enabled) {
                stopBluetoothLocked()
                btError = null
                return statusLocked()
            }
            if (btRunning.get() && (btStandardServer != null || btServer != null)) {
                return statusLocked()
            }
            stopBluetoothLocked()
            btError = null
            if (!hasBluetoothPermission()) {
                btError = strings.text(
                    "Bluetooth permission denied. Allow Nearby Devices in Android settings.",
                    "Autorisation Bluetooth refusée. Autorisez « Appareils à proximité » dans les réglages Android.",
                )
                return statusLocked()
            }
            val adapter = bluetoothAdapter()
            if (adapter == null) {
                btError = strings.text(
                    "Bluetooth hardware is unavailable on this device.",
                    "Bluetooth indisponible sur cet appareil.",
                )
                return statusLocked()
            }
            if (!adapter.isEnabled) {
                btError = strings.text(
                    "Enable Bluetooth in Android settings and pair your computer first.",
                    "Activez le Bluetooth dans Android et jumelez votre ordinateur d'abord.",
                )
                return statusLocked()
            }
            var firstErr: Exception? = null
            val stdServer = try {
                openRfcommServer(adapter, BT_STANDARD_SPP_NAME, BT_STANDARD_SPP_UUID)
            } catch (e: Exception) {
                firstErr = e
                null
            }
            val legacyServer = try {
                openRfcommServer(adapter, BT_SERVICE_NAME, BT_SPP_UUID)
            } catch (e: Exception) {
                if (firstErr == null) firstErr = e
                null
            }
            if (stdServer == null && legacyServer == null) {
                btError = firstErr?.message ?: strings.text(
                    "Failed to open Bluetooth RFCOMM listener.",
                    "Échec de l'ouverture du pont Bluetooth RFCOMM.",
                )
                return statusLocked()
            }
            btStandardServer = stdServer
            btServer = legacyServer
            btRunning.set(true)
            ensureBtMuxLocked()
            stdServer?.let { srv -> pool.execute { acceptBluetoothLoop(srv) } }
            legacyServer?.let { srv -> pool.execute { acceptBluetoothLoop(srv) } }
            startBleL2capLocked(adapter)
            return statusLocked()
        }
    }

    /**
     * Best-effort BLE L2CAP Connection-Oriented Channel listener (Android 10+ / API 29+)
     * with a tiny GATT service advertising the dynamic PSM so iPhone / iPad (`CBL2CAPChannel`)
     * and Android BLE clients can connect without MFi or Wi-Fi.
     */
    @SuppressLint("MissingPermission")
    private fun startBleL2capLocked(adapter: BluetoothAdapter) {
        val ctx = context ?: return
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        val mgr = ctx.getSystemService(BluetoothManager::class.java) ?: return
        runCatching {
            val l2Server = runCatching {
                adapter.listenUsingInsecureL2capChannel()
            }.getOrElse {
                adapter.listenUsingL2capChannel()
            }
            val psm = l2Server.psm
            if (psm <= 0) {
                runCatching { l2Server.close() }
                return
            }
            btL2capServer = l2Server
            btBlePsm = psm
            pool.execute { acceptBluetoothLoop(l2Server) }

            val psmBytes = byteArrayOf((psm and 0xFF).toByte(), ((psm ushr 8) and 0xFF).toByte())
            val gattCb = object : BluetoothGattServerCallback() {
                override fun onCharacteristicReadRequest(
                    device: BluetoothDevice,
                    requestId: Int,
                    offset: Int,
                    characteristic: BluetoothGattCharacteristic,
                ) {
                    if (characteristic.uuid == BT_BLE_PSM_CHAR_UUID) {
                        val slice = if (offset >= psmBytes.size) ByteArray(0) else psmBytes.copyOfRange(offset, psmBytes.size)
                        runCatching {
                            btGattServer?.sendResponse(device, requestId, BluetoothGatt.GATT_SUCCESS, offset, slice)
                        }
                    } else {
                        runCatching {
                            btGattServer?.sendResponse(device, requestId, BluetoothGatt.GATT_FAILURE, offset, null)
                        }
                    }
                }
            }
            val gatt = mgr.openGattServer(ctx, gattCb)
            if (gatt != null) {
                val service = BluetoothGattService(BT_BLE_SERVICE_UUID, BluetoothGattService.SERVICE_TYPE_PRIMARY)
                val psmChar = BluetoothGattCharacteristic(
                    BT_BLE_PSM_CHAR_UUID,
                    BluetoothGattCharacteristic.PROPERTY_READ,
                    BluetoothGattCharacteristic.PERMISSION_READ,
                )
                service.addCharacteristic(psmChar)
                gatt.addService(service)
                btGattServer = gatt
            }

            if (hasBluetoothAdvertisePermission()) {
                val adv = adapter.bluetoothLeAdvertiser
                if (adv != null) {
                    val settings = AdvertiseSettings.Builder()
                        .setAdvertiseMode(AdvertiseSettings.ADVERTISE_MODE_LOW_LATENCY)
                        .setConnectable(true)
                        .setTimeout(0)
                        .setTxPowerLevel(AdvertiseSettings.ADVERTISE_TX_POWER_MEDIUM)
                        .build()
                    val data = AdvertiseData.Builder()
                        .addServiceUuid(ParcelUuid(BT_BLE_SERVICE_UUID))
                        .setIncludeDeviceName(false)
                        .build()
                    val scanResp = AdvertiseData.Builder()
                        .setIncludeDeviceName(true)
                        .build()
                    val cb = object : AdvertiseCallback() {}
                    adv.startAdvertising(settings, data, scanResp, cb)
                    btAdvertiser = adv
                    btAdvertiseCallback = cb
                }
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun bluetoothAdapter(): BluetoothAdapter? =
        context?.getSystemService(BluetoothManager::class.java)?.adapter

    private fun refreshBtPeerName() {
        val names = btActiveSockets.values.filter { it.isNotBlank() }.distinct()
        btPeerName = if (names.isEmpty()) null else names.joinToString(", ")
    }

    @SuppressLint("MissingPermission")
    private fun acceptBluetoothLoop(server: BluetoothServerSocket) {
        while (btRunning.get()) {
            val socket = try {
                server.accept()
            } catch (_: IOException) {
                break
            }
            val label = runCatching {
                socket.remoteDevice?.name?.takeIf { it.isNotBlank() } ?: socket.remoteDevice?.address
            }.getOrNull() ?: "Bluetooth Peer"
            // Never evict an already-active Bluetooth session when a second probe/device connects!
            btActiveSockets[socket] = label
            refreshBtPeerName()
            onContinuityChanged?.invoke(status())
            pool.execute {
                try {
                    handleBluetoothSession(socket)
                } catch (_: Exception) {
                    // Peer disconnected
                } finally {
                    runCatching { socket.close() }
                    btActiveSockets.remove(socket)
                    refreshBtPeerName()
                    onContinuityChanged?.invoke(status())
                }
            }
        }
    }

    private fun handleBluetoothSession(btSock: BluetoothSocket) {
        val din = DataInputStream(BufferedInputStream(btSock.inputStream, 32768))
        val dout = DataOutputStream(BufferedOutputStream(btSock.outputStream, 32768))
        val writeLock = Any()
        val streams = ConcurrentHashMap<Int, BtStreamEntry>()
        val lastRxMs = AtomicLong(System.currentTimeMillis())
        val lastPingSentMs = AtomicLong(System.currentTimeMillis())
        val sessionClosed = AtomicBoolean(false)

        fun sendFrame(type: Byte, connId: Int, data: ByteArray? = null, len: Int = 0) {
            synchronized(writeLock) {
                dout.writeByte(type.toInt())
                dout.writeInt(connId)
                dout.writeInt(len)
                if (data != null && len > 0) {
                    dout.write(data, 0, len)
                }
                dout.flush()
            }
        }

        // Peer idle/keepalive watchdog: probes silent peers with FRAME_PING and disconnects
        // dead/sleeping PCs cleanly so active socket state and UI update automatically.
        val watchdog = scheduler.scheduleAtFixedRate({
            if (sessionClosed.get() || !btRunning.get()) return@scheduleAtFixedRate
            val now = System.currentTimeMillis()
            val idleMs = now - lastRxMs.get()
            if (idleMs > BT_IDLE_TIMEOUT_MS) {
                sessionClosed.set(true)
                runCatching { btSock.close() }
                return@scheduleAtFixedRate
            }
            if (idleMs >= BT_KEEPALIVE_PING_MS && (now - lastPingSentMs.get()) >= BT_KEEPALIVE_PING_MS) {
                lastPingSentMs.set(now)
                pool.execute {
                    if (!sessionClosed.get() && btRunning.get()) {
                        runCatching { sendFrame(FRAME_PING, 0) }.onFailure {
                            sessionClosed.set(true)
                            runCatching { btSock.close() }
                        }
                    }
                }
            }
        }, 10L, 10L, TimeUnit.SECONDS)

        try {
            while (btRunning.get() && !sessionClosed.get()) {
                val type = din.readByte()
                val connId = din.readInt()
                val len = din.readInt()
                if (len < 0 || len > MAX_FRAME_LEN) break
                val payload = if (len > 0) ByteArray(len).also { din.readFully(it) } else null
                lastRxMs.set(System.currentTimeMillis())

                when (type) {
                    FRAME_OPEN -> {
                        val entry = BtStreamEntry()
                        streams.put(connId, entry)?.closeNow()
                        val targetPort = synchronized(lock) { ensureBtMuxLocked() }
                        // Connect + write asynchronously via per-connId bounded queue so a slow/blocked
                        // upstream write NEVER head-of-line blocks the BT RX loop (PING/CLOSE/health stay live!).
                        pool.execute {
                            val up = runCatching {
                                Socket().apply {
                                    tcpNoDelay = true
                                    connect(InetSocketAddress("127.0.0.1", targetPort), 3000)
                                }
                            }.getOrNull()
                            if (up == null || entry.closed.get()) {
                                runCatching { up?.close() }
                                streams.remove(connId, entry)
                                entry.closeNow()
                                runCatching { sendFrame(FRAME_CLOSE, connId) }
                                return@execute
                            }
                            entry.socket = up

                            // Upstream -> Bluetooth reader thread
                            pool.execute {
                                try {
                                    val buf = ByteArray(16384)
                                    val inp = up.getInputStream()
                                    while (btRunning.get() && !sessionClosed.get() && !entry.closed.get()) {
                                        val n = inp.read(buf)
                                        if (n <= 0) break
                                        sendFrame(FRAME_DATA, connId, buf, n)
                                    }
                                } catch (_: Exception) {
                                    // Closed or unreachable
                                } finally {
                                    streams.remove(connId, entry)
                                    entry.closeNow()
                                    runCatching { sendFrame(FRAME_CLOSE, connId) }
                                }
                            }

                            // Per-connId bounded writer loop (Bluetooth -> Upstream)
                            try {
                                val upOut = up.getOutputStream()
                                while (btRunning.get() && !sessionClosed.get() && !entry.closed.get()) {
                                    val op = entry.writeQueue.take()
                                    when (op) {
                                        is BtWriteOp.Data -> {
                                            upOut.write(op.bytes)
                                            upOut.flush()
                                        }
                                        BtWriteOp.HalfClose -> {
                                            runCatching { up.shutdownOutput() }
                                            break
                                        }
                                        BtWriteOp.Close -> {
                                            break
                                        }
                                    }
                                }
                            } catch (_: Exception) {
                                streams.remove(connId, entry)
                                entry.closeNow()
                                runCatching { sendFrame(FRAME_CLOSE, connId) }
                            }
                        }
                    }

                    FRAME_DATA -> {
                        val entry = streams[connId]
                        if (entry != null && payload != null && !entry.closed.get()) {
                            if (!entry.writeQueue.offer(BtWriteOp.Data(payload))) {
                                // Bounded queue full: abort this stalled stream instead of blocking BT RX loop.
                                streams.remove(connId, entry)
                                entry.closeNow()
                                runCatching { sendFrame(FRAME_CLOSE, connId) }
                            }
                        }
                    }

                    FRAME_HALF_CLOSE -> {
                        val entry = streams[connId]
                        if (entry != null && !entry.closed.get()) {
                            if (!entry.writeQueue.offer(BtWriteOp.HalfClose)) {
                                runCatching { entry.socket?.shutdownOutput() }
                            }
                        }
                    }

                    FRAME_CLOSE -> {
                        streams.remove(connId)?.closeNow()
                    }

                    FRAME_PING -> {
                        pool.execute {
                            runCatching { sendFrame(FRAME_PONG, connId) }
                        }
                    }

                    FRAME_PONG -> {
                        // lastRxMs already refreshed above
                    }
                }
            }
        } catch (_: EOFException) {
            // Normal peer disconnect
        } finally {
            sessionClosed.set(true)
            watchdog.cancel(false)
            for (entry in streams.values) entry.closeNow()
            streams.clear()
        }
    }

    private fun stopWifiLocked() {
        wifiRunning.set(false)
        releaseWifiLockLocked()
        unregisterMdnsLocked()
        runCatching { wifiServer?.close() }
        wifiServer = null
        wifiHost = null
        wifiPort = 0
        wifiActiveClients.set(0)
    }

    @SuppressLint("MissingPermission")
    private fun stopBluetoothLocked() {
        btRunning.set(false)
        runCatching {
            val cb = btAdvertiseCallback
            if (cb != null) btAdvertiser?.stopAdvertising(cb)
        }
        btAdvertiseCallback = null
        btAdvertiser = null
        runCatching { btGattServer?.close() }
        btGattServer = null
        runCatching { btL2capServer?.close() }
        btL2capServer = null
        btBlePsm = 0
        val active = btActiveSockets.keys.toList()
        btActiveSockets.clear()
        for (sock in active) runCatching { sock.close() }
        btPeerName = null
        runCatching { btStandardServer?.close() }
        btStandardServer = null
        runCatching { btServer?.close() }
        btServer = null
    }

    fun stopAll(keepUsb: Boolean = true) {
        val snapshot = synchronized(lock) {
            cancelPendingUnload()
            handoffActive.set(false)
            hadConnectedClient.set(false)
            handoffTargetName = null
            enginePort = 0
            for (c in sseClients) {
                runCatching { c.socket.close() }
            }
            sseClients.clear()
            if (!keepUsb) {
                runCatching { usbServer?.close() }
                usbServer = null
                usbPort = 0
            }
            runCatching { btMuxServer?.close() }
            btMuxServer = null
            btMuxPort = 0
            stopWifiLocked()
            stopBluetoothLocked()
            wifiError = null
            btError = null
            statusLocked()
        }
        onContinuityChanged?.invoke(snapshot)
    }

    fun destroy() {
        stopAll(keepUsb = false)
        runCatching { scheduler.shutdownNow() }
        runCatching { pool.shutdownNow() }
    }

    fun status(): Map<String, Any?> = synchronized(lock) { statusLocked() }

    @SuppressLint("MissingPermission")
    private fun statusLocked(): Map<String, Any?> {
        val adapter = runCatching { bluetoothAdapter() }.getOrNull()
        val btSupported = adapter != null
        val btOn = runCatching { adapter?.isEnabled == true }.getOrDefault(false)
        val devName = deviceNameProvider()
        val btDeviceName = if (hasBluetoothPermission()) {
            runCatching { adapter?.name }.getOrNull() ?: devName
        } else {
            devName
        }
        val paired = pairedStore.list()
        return mapOf(
            "enginePort" to enginePort,
            "usbPort" to usbPort,
            "lanIp" to (wifiHost ?: detectLanIpv4()),
            "wifiEnabled" to wifiRunning.get(),
            "wifiHost" to wifiHost,
            "wifiPort" to wifiPort,
            "wifiClients" to wifiActiveClients.get(),
            "wifiError" to wifiError,
            "btSupported" to btSupported,
            "btAdapterOn" to btOn,
            "btPermissionGranted" to hasBluetoothPermission(),
            "btEnabled" to btRunning.get(),
            "btDeviceName" to btDeviceName,
            "btPeerName" to btPeerName,
            "btPeerCount" to btActiveSockets.size,
            "btUuid" to BT_SPP_UUID.toString(),
            "btStandardSppUuid" to BT_STANDARD_SPP_UUID.toString(),
            "btBlePsm" to btBlePsm,
            "btError" to btError,
            "continuityClients" to sseClients.size,
            "handoffActive" to handoffActive.get(),
            "handoffTargetName" to handoffTargetName,
            "lastClientName" to lastConnectedClientName,
            "handoffSeq" to handoffSeq.get(),
            "autoUnloadOnExit" to autoUnloadOnExit.get(),
            "pairedClientsCount" to paired.size,
            "pairedClients" to paired.map { it.toPublicMap() },
        )
    }
}
