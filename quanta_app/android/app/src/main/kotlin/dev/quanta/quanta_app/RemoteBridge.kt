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
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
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
    private val lanIpProvider: (() -> String?)? = null,
    private val remoteAddressResolver: (Socket) -> InetAddress? = { it.inetAddress },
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
        internal const val HEADER_READ_TIMEOUT_MS = 30_000
        // Opt-in Wi-Fi / LAN access is supported (strictly OFF by default until user confirms).
        internal const val WIFI_SHARING_ENABLED = true
        private const val LAN_PREFS_NAME = "tarkh_lan_config"
        private const val KEY_LAN_PORT = "lan_port"
        private const val KEY_LAN_ALLOWLIST = "lan_allowlist"
        private val LOCAL_ORIGIN_REGEX = Regex(
            "^https?://(127\\.0\\.0\\.1|localhost|\\[::1\\])(:\\d+)?$",
            RegexOption.IGNORE_CASE,
        )
        private val PRIVATE_LAN_ORIGIN_REGEX = Regex(
            "^https?://(10\\.\\d{1,3}\\.\\d{1,3}\\.\\d{1,3}|172\\.(1[6-9]|2\\d|3[0-1])\\.\\d{1,3}\\.\\d{1,3}|192\\.168\\.\\d{1,3}\\.\\d{1,3})(:\\d+)?$",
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

    // Wi-Fi LAN relay state (strictly OFF by default; WifiLock & NetworkCallback active ONLY while wifiRunning == true)
    private val wifiRunning = AtomicBoolean(false)
    @Volatile private var wifiServer: ServerSocket? = null
    @Volatile private var wifiHost: String? = null
    @Volatile private var wifiBindHost: String = "127.0.0.1"
    @Volatile private var wifiPort: Int = 0
    @Volatile private var lanRequestedPort: Int = LanAccessPolicy.DEFAULT_LAN_PORT
    @Volatile private var lanAllowlist: LanIpAllowlist = LanIpAllowlist.ALLOW_ALL
    @Volatile private var lanTokenHint: String? = null
    @Volatile private var wifiError: String? = null
    @Volatile private var nsdListener: NsdManager.RegistrationListener? = null
    @Volatile private var networkCallback: ConnectivityManager.NetworkCallback? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private val lanActiveSockets = ConcurrentHashMap.newKeySet<Socket>()
    private val wifiActiveClients = AtomicInteger(0)
    private val wifiActiveRequests = AtomicInteger(0)
    private val wifiRequestsTotal = AtomicLong(0)
    private val wifiBlockedRequests = AtomicLong(0)

    init {
        loadPersistedLanConfig()
    }

    private fun loadPersistedLanConfig() {
        val ctx = context ?: return
        runCatching {
            val prefs = ctx.applicationContext.getSharedPreferences(LAN_PREFS_NAME, Context.MODE_PRIVATE)
            val savedPort = prefs.getInt(KEY_LAN_PORT, LanAccessPolicy.DEFAULT_LAN_PORT)
            if (LanAccessPolicy.isValidPort(savedPort)) {
                lanRequestedPort = savedPort
            }
            val savedAllowlist = prefs.getString(KEY_LAN_ALLOWLIST, "").orEmpty()
            val parsed = LanIpAllowlist.parse(savedAllowlist)
            if (parsed.isValid) {
                lanAllowlist = parsed
            }
        }
    }

    private fun savePersistedLanConfig() {
        val ctx = context ?: return
        runCatching {
            ctx.applicationContext.getSharedPreferences(LAN_PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putInt(KEY_LAN_PORT, lanRequestedPort)
                .putString(KEY_LAN_ALLOWLIST, lanAllowlist.normalizedRaw)
                .apply()
        }
    }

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
            if (pairedStore.list().none { it.id.startsWith(LanAccessPolicy.LAN_TOKEN_ID_PREFIX) }) {
                lanTokenHint = null
            }
        }
        val st = status()
        onContinuityChanged?.invoke(st)
        return st
    }

    fun revokeAllPairedClients(): Map<String, Any?> {
        synchronized(pairingLock) {
            pairedStore.clearAll()
            lanTokenHint = null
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

    /**
     * Generates a dedicated 256-bit revocable Bearer token stored as a SHA-256 hash
     * in [pairedStore]. When [rotate] is true, removes all previous `lan-*` tokens first
     * so old LAN clients are immediately rejected with 401 without restarting the model.
     */
    fun generateLanToken(
        label: String = LanAccessPolicy.DEFAULT_LAN_TOKEN_LABEL,
        rotate: Boolean = false,
    ): Map<String, Any?> {
        val now = clockMs()
        val cleanLabel = label.replace(Regex("[\\p{Cntrl}]"), "").trim()
            .ifEmpty { LanAccessPolicy.DEFAULT_LAN_TOKEN_LABEL }
            .take(48)
        val token: String
        val tokenId: String
        synchronized(pairingLock) {
            if (rotate) {
                for (rec in pairedStore.list()) {
                    if (rec.id.startsWith(LanAccessPolicy.LAN_TOKEN_ID_PREFIX)) {
                        pairedStore.remove(rec.id)
                    }
                }
            }
            token = TokenCrypto.generatePairedToken()
            tokenId = LanAccessPolicy.LAN_TOKEN_ID_PREFIX + TokenCrypto.generateRequestId().take(12)
            pairedStore.add(
                PairedClientRecord(
                    id = tokenId,
                    clientName = cleanLabel,
                    createdAtMs = now,
                    tokenHash = TokenCrypto.sha256Hex(token),
                    lastUsedAtMs = now,
                ),
            )
            lanTokenHint = token.takeLast(6)
        }
        val st = status()
        onContinuityChanged?.invoke(st)
        return mapOf(
            "token" to token,
            "id" to tokenId,
            "clientName" to cleanLabel,
            "status" to st,
        )
    }

    /** Revokes all dedicated `lan-*` tokens immediately while keeping in-app loopback active. */
    fun revokeLanTokens(): Map<String, Any?> {
        synchronized(pairingLock) {
            for (rec in pairedStore.list()) {
                if (rec.id.startsWith(LanAccessPolicy.LAN_TOKEN_ID_PREFIX)) {
                    pairedStore.remove(rec.id)
                }
            }
            lanTokenHint = null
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
        // If Wi-Fi/LAN wildcard listener is already bound to 0.0.0.0:<preferredUsbPort>,
        // it already serves 127.0.0.1:<preferredUsbPort> for USB-C adb forward as well.
        if (wifiRunning.get() && wifiServer?.isClosed == false && preferredUsbPort > 0 && wifiPort == preferredUsbPort) {
            usbPort = wifiPort
            return usbPort
        }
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
        lanIpProvider?.let { provider ->
            return runCatching { provider() }.getOrNull()?.trim()?.takeIf { it.isNotEmpty() }
        }
        val candidates = mutableListOf<Pair<Int, String>>()

        // 1. Prefer ConnectivityManager Wi-Fi / Ethernet link addresses (avoids cellular & VPN tunnels).
        val ctx = context
        if (ctx != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            runCatching {
                val cm = ctx.applicationContext.getSystemService(ConnectivityManager::class.java)
                if (cm != null) {
                    @Suppress("DEPRECATION")
                    val nets = buildList {
                        cm.activeNetwork?.let(::add)
                        for (n in cm.allNetworks) {
                            if (!contains(n)) add(n)
                        }
                    }
                    for (net in nets) {
                        val caps = cm.getNetworkCapabilities(net) ?: continue
                        if (caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN) ||
                            caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR)
                        ) {
                            continue
                        }
                        val priority = when {
                            caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> 0
                            caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) -> 2
                            else -> continue
                        }
                        val lp = cm.getLinkProperties(net) ?: continue
                        for (la in lp.linkAddresses) {
                            val addr = la.address
                            if (addr is Inet4Address && !addr.isLoopbackAddress && isPrivateIpv4(addr)) {
                                candidates.add(priority to (addr.hostAddress ?: continue))
                            }
                        }
                    }
                }
            }
        }

        // 2. Fallback & hotspot detection via NetworkInterface (covers wlan0, ap0/swlan0, eth0).
        val ifaces = runCatching { NetworkInterface.getNetworkInterfaces() }.getOrNull()
        while (ifaces != null && ifaces.hasMoreElements()) {
            val iface = ifaces.nextElement()
            val up = runCatching { iface.isUp && !iface.isLoopback && !iface.isPointToPoint }.getOrDefault(false)
            if (!up) continue
            val name = iface.name.lowercase()
            // Skip cellular, VPN, WireGuard/Tailscale, and CLAT/ePDG tunnels so we never report carrier/VPN IPs.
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

    private fun isPrivateIpv4(addr: Inet4Address): Boolean =
        LanAccessPolicy.isPrivateIpv4Bytes(addr.address)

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

    private fun registerNetworkCallbackLocked() {
        unregisterNetworkCallbackLocked()
        val ctx = context ?: return
        runCatching {
            val cm = ctx.applicationContext.getSystemService(ConnectivityManager::class.java) ?: return
            val request = NetworkRequest.Builder()
                .addCapability(NetworkCapabilities.NET_CAPABILITY_NOT_VPN)
                .build()
            val cb = object : ConnectivityManager.NetworkCallback() {
                private fun refresh() {
                    if (!wifiRunning.get()) return
                    val snap = synchronized(lock) {
                        if (!wifiRunning.get()) return
                        val nextIp = detectLanIpv4()
                        if (nextIp == wifiHost) return
                        wifiHost = nextIp
                        if (wifiPort > 0) registerMdnsLocked(wifiPort)
                        statusLocked()
                    }
                    onContinuityChanged?.invoke(snap)
                }

                override fun onAvailable(network: Network) = refresh()
                override fun onLinkPropertiesChanged(network: Network, linkProperties: LinkProperties) = refresh()
                override fun onLost(network: Network) = refresh()
            }
            cm.registerNetworkCallback(request, cb)
            networkCallback = cb
        }
    }

    private fun unregisterNetworkCallbackLocked() {
        val cb = networkCallback ?: return
        networkCallback = null
        val ctx = context ?: return
        runCatching {
            ctx.applicationContext.getSystemService(ConnectivityManager::class.java)
                ?.unregisterNetworkCallback(cb)
        }
    }

    fun updateLanConfig(port: Int, allowlist: String): Map<String, Any?> {
        val snapshot = synchronized(lock) {
            if (!LanAccessPolicy.isValidPort(port)) {
                wifiError = strings.text(
                    "Invalid LAN port. Choose a port between 1024 and 65535.",
                    "Port LAN invalide. Choisissez un port entre 1024 et 65535.",
                )
                return statusLocked()
            }
            val parsed = LanIpAllowlist.parse(allowlist)
            if (!parsed.isValid) {
                wifiError = strings.text(
                    "Invalid IP/CIDR entry: ${parsed.invalidEntries.joinToString(", ")}",
                    "Entrée IP/CIDR invalide : ${parsed.invalidEntries.joinToString(", ")}",
                )
                return statusLocked()
            }
            lanRequestedPort = port
            lanAllowlist = parsed
            wifiError = null
            savePersistedLanConfig()
            if (wifiRunning.get()) {
                enableWifiLocked(port, autoMintToken = false)
            }
            statusLocked()
        }
        onContinuityChanged?.invoke(snapshot)
        return snapshot
    }

    fun setWifiEnabled(
        enabled: Boolean,
        port: Int? = null,
        allowlist: String? = null,
    ): Map<String, Any?> {
        var generatedToken: String? = null
        var generatedTokenId: String? = null
        val snapshot = synchronized(lock) {
            if (port != null) {
                if (!LanAccessPolicy.isValidPort(port)) {
                    wifiError = strings.text(
                        "Invalid LAN port. Choose a port between 1024 and 65535.",
                        "Port LAN invalide. Choisissez un port entre 1024 et 65535.",
                    )
                    return statusLocked()
                }
                lanRequestedPort = port
            }
            if (allowlist != null) {
                val parsed = LanIpAllowlist.parse(allowlist)
                if (!parsed.isValid) {
                    wifiError = strings.text(
                        "Invalid IP/CIDR entry: ${parsed.invalidEntries.joinToString(", ")}",
                        "Entrée IP/CIDR invalide : ${parsed.invalidEntries.joinToString(", ")}",
                    )
                    return statusLocked()
                }
                lanAllowlist = parsed
            }
            if (port != null || allowlist != null) {
                savePersistedLanConfig()
            }

            if (!enabled || !WIFI_SHARING_ENABLED) {
                stopWifiLocked()
                wifiError = null
                runCatching { ensureUsbProxyLocked() }
                statusLocked()
            } else {
                val res = enableWifiLocked(lanRequestedPort, autoMintToken = true)
                generatedToken = res["generatedToken"] as? String
                generatedTokenId = res["generatedTokenId"] as? String
                statusLocked()
            }
        }
        onContinuityChanged?.invoke(snapshot)
        return if (generatedToken != null) {
            snapshot + mapOf(
                "generatedToken" to generatedToken,
                "generatedTokenId" to generatedTokenId,
            )
        } else {
            snapshot
        }
    }

    private fun enableWifiLocked(targetPort: Int, autoMintToken: Boolean): Map<String, Any?> {
        // Fast path: already bound on 0.0.0.0:<targetPort>, just refresh LAN IP without bouncing sockets.
        if (wifiRunning.get() && wifiServer?.isClosed == false && wifiPort == targetPort) {
            wifiHost = detectLanIpv4()
            wifiError = null
            return statusLocked()
        }

        stopWifiLocked()
        wifiError = null

        var releasedUsbServer = false
        if (usbServer?.isClosed == false && usbPort == targetPort) {
            releasedUsbServer = true
            runCatching { usbServer?.close() }
            usbServer = null
            usbPort = 0
        }

        val wildcardAddr = InetAddress.getByAddress(byteArrayOf(0, 0, 0, 0))
        val server = try {
            ServerSocket().apply {
                reuseAddress = true
                bind(InetSocketAddress(wildcardAddr, targetPort), 32)
            }
        } catch (_: IOException) {
            if (releasedUsbServer) {
                runCatching { ensureUsbProxyLocked() }
            }
            wifiBindHost = "127.0.0.1"
            wifiError = strings.text(
                "Port $targetPort is already in use or unavailable. Choose another port (1024-65535).",
                "Le port $targetPort est déjà utilisé ou indisponible. Choisissez un autre port (1024-65535).",
            )
            return statusLocked()
        }

        wifiServer = server
        wifiPort = server.localPort
        wifiBindHost = "0.0.0.0"
        wifiHost = detectLanIpv4()
        if (releasedUsbServer || (preferredUsbPort > 0 && server.localPort == preferredUsbPort)) {
            // 0.0.0.0:<targetPort> serves loopback 127.0.0.1:<targetPort> for USB-C adb forward too.
            usbPort = server.localPort
        } else if (usbServer == null || usbServer?.isClosed == true) {
            // If LAN moved away from preferredUsbPort (e.g. 8080 -> 8090), restore 127.0.0.1:8080 for USB-C.
            runCatching { ensureUsbProxyLocked() }
        }
        wifiRunning.set(true)
        acquireWifiLockLocked()
        registerMdnsLocked(server.localPort)
        registerNetworkCallbackLocked()
        pool.execute { acceptWifiLoop(server) }

        var generatedToken: String? = null
        var generatedTokenId: String? = null
        if (autoMintToken) {
            synchronized(pairingLock) {
                if (pairedStore.list().isEmpty()) {
                    val now = clockMs()
                    val tok = TokenCrypto.generatePairedToken()
                    val id = LanAccessPolicy.LAN_TOKEN_ID_PREFIX + TokenCrypto.generateRequestId().take(12)
                    pairedStore.add(
                        PairedClientRecord(
                            id = id,
                            clientName = LanAccessPolicy.DEFAULT_LAN_TOKEN_LABEL,
                            createdAtMs = now,
                            tokenHash = TokenCrypto.sha256Hex(tok),
                            lastUsedAtMs = now,
                        ),
                    )
                    lanTokenHint = tok.takeLast(6)
                    generatedToken = tok
                    generatedTokenId = id
                }
            }
        }
        val st = statusLocked()
        return if (generatedToken != null) {
            st + mapOf(
                "generatedToken" to generatedToken,
                "generatedTokenId" to generatedTokenId,
            )
        } else {
            st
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
            val remote = remoteAddressResolver(client)
            val isLoopbackPeer = LanAccessPolicy.isLoopbackAddress(remote)
            if (isLoopbackPeer) {
                pool.execute { proxyTcpClient(client, countAsWifi = false, isUsbLoopback = true) }
            } else {
                pool.execute { proxyTcpClient(client, countAsWifi = true, isUsbLoopback = false) }
            }
        }
    }

    private fun allowedLocalOrigin(origin: String?): String? {
        val trimmed = origin?.trim().orEmpty()
        if (trimmed.isEmpty()) return null
        return if (LOCAL_ORIGIN_REGEX.matches(trimmed)) trimmed else null
    }

    private fun allowedCorsOrigin(origin: String?, isLanClient: Boolean): String? {
        val trimmed = origin?.trim().orEmpty()
        if (trimmed.isEmpty()) return null
        if (LOCAL_ORIGIN_REGEX.matches(trimmed)) return trimmed
        if (isLanClient && wifiRunning.get() && PRIVATE_LAN_ORIGIN_REGEX.matches(trimmed)) {
            return trimmed
        }
        return null
    }

    private fun isTokenAuthorized(provided: String, allowEngineKey: Boolean = true): Boolean {
        if (provided.isBlank()) return false
        if (allowEngineKey) {
            val expected = engineApiKey
            if (expected.isNotEmpty() &&
                MessageDigest.isEqual(
                    expected.toByteArray(Charsets.UTF_8),
                    provided.toByteArray(Charsets.UTF_8),
                )
            ) {
                return true
            }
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
        val remote = remoteAddressResolver(client)
        val isLoopback = isUsbLoopback && LanAccessPolicy.isLoopbackAddress(remote)
        val isLanClient = countAsWifi && !isLoopback
        if (isLanClient) {
            lanActiveSockets.add(client)
            wifiActiveClients.incrementAndGet()
            onContinuityChanged?.invoke(status())
        }
        var upstream: Socket? = null
        var countedActiveLanReq = false
        try {
            client.tcpNoDelay = true
            client.soTimeout = HEADER_READ_TIMEOUT_MS
            val clientIn = BufferedInputStream(client.getInputStream(), 16384)
            val firstLine = readAsciiLine(clientIn, 8192) ?: return

            // Enforce optional IP allowlist FIRST on all non-loopback LAN clients.
            if (isLanClient && !lanAllowlist.allows(remote)) {
                readHttpHeadersAndBody(clientIn, maxBodyBytes = 0)
                wifiBlockedRequests.incrementAndGet()
                val ipLabel = LanAccessPolicy.formatIpv4(remote) ?: "unknown"
                val payload = JSONObject()
                    .put(
                        "error",
                        JSONObject()
                            .put("message", "Forbidden. Client IP $ipLabel is not in the allowed LAN IP list.")
                            .put("type", "access_denied"),
                    )
                    .toString()
                writeJsonResponse(client.getOutputStream(), "403 Forbidden", payload)
                return
            }

            val parts = firstLine.split(' ')
            if (parts.size >= 2) {
                val method = parts[0].uppercase()
                val rawTarget = parts[1]
                val path = rawTarget.substringBefore('?')
                if (method == "OPTIONS") {
                    val (reqHeaders, _) = readHttpHeadersAndBody(clientIn, maxBodyBytes = 0)
                    val origin = reqHeaders["origin"]
                    val corsOrigin = if (path.startsWith("/tarkh/pair/")) null else allowedCorsOrigin(origin, isLanClient)
                    writeHttpResponse(
                        client.getOutputStream(),
                        "204 No Content",
                        "text/plain",
                        ByteArray(0),
                        corsOrigin = corsOrigin,
                    )
                    return
                }
                if (!isLanClient && maybeServeWebApp(firstLine, clientIn, client.getOutputStream())) {
                    return
                }
                if (method == "GET" && path == "/health") {
                    val (reqHeaders, _) = readHttpHeadersAndBody(clientIn, maxBodyBytes = 0)
                    val corsOrigin = allowedCorsOrigin(reqHeaders["origin"], isLanClient)
                    if (isLanClient && !isTokenAuthorized(extractBearerToken(reqHeaders), allowEngineKey = false)) {
                        wifiBlockedRequests.incrementAndGet()
                        writeJsonResponse(
                            client.getOutputStream(),
                            "401 Unauthorized",
                            """{"error":{"message":"Unauthorized. Provide a valid Bearer token for Wi-Fi / LAN access.","type":"authentication_error"}}""",
                            corsOrigin = corsOrigin,
                        )
                        return
                    }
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
                    handleTarkhControlRequest(method, rawTarget, clientIn, client, isLoopback, isLanClient)
                    return
                }
            }

            // Enforce Bearer authentication on ALL forwarded routes (/v1/*, /props, etc.)
            // on EVERY transport including USB-C loopback and Wi-Fi LAN.
            // Over Wi-Fi LAN, ONLY revocable PairedClientStore / LAN tokens are accepted
            // (internal engineApiKey stays isolated to loopback and never leaks on LAN).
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
            val corsOrigin = allowedCorsOrigin(incomingHeaders["origin"], isLanClient)
            val providedToken = extractBearerToken(incomingHeaders)
            if (!isTokenAuthorized(providedToken, allowEngineKey = !isLanClient)) {
                if (isLanClient) wifiBlockedRequests.incrementAndGet()
                val msg = if (isLanClient) {
                    "Unauthorized. Provide a valid Bearer token for Wi-Fi / LAN access."
                } else {
                    "Unauthorized. Pair this client or provide a valid Bearer token."
                }
                writeJsonResponse(
                    client.getOutputStream(),
                    "401 Unauthorized",
                    """{"error":{"message":"$msg","type":"authentication_error"}}""",
                    corsOrigin = corsOrigin,
                )
                return
            }
            // Client is authenticated (either via engineApiKey on loopback/BT or an approved paired/LAN token).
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
            // Disable header read timeout before streaming SSE / long prefill responses.
            client.soTimeout = 0
            if (isLanClient) {
                wifiRequestsTotal.incrementAndGet()
                wifiActiveRequests.incrementAndGet()
                countedActiveLanReq = true
            }
            val contentLength = incomingHeaders["content-length"]?.toLongOrNull()?.coerceAtLeast(0L)
            val isChunkedBody = incomingHeaders["transfer-encoding"]?.lowercase()?.contains("chunked") == true
            val hasRequestBody = isChunkedBody || (contentLength != null && contentLength > 0L)
            val responseDone = AtomicBoolean(false)
            beginApiActivity()
            try {
                val upOut = up.getOutputStream()
                upOut.write(headerBlock.toString().toByteArray(Charsets.ISO_8859_1))
                upOut.flush()
                val t1 = pool.submit {
                    forwardRequestAndWatchDisconnect(
                        clientIn = clientIn,
                        upOut = upOut,
                        up = up,
                        contentLength = contentLength,
                        isChunked = isChunkedBody,
                        hasBody = hasRequestBody,
                        abortUpstreamOnEof = isLanClient,
                        responseDone = responseDone,
                    )
                }
                proxyUpstreamResponseWithCors(
                    up.getInputStream(),
                    client.getOutputStream(),
                    client,
                    corsOrigin = corsOrigin,
                )
                responseDone.set(true)
                // Upstream closed after sending full response (Connection: close), or client disconnected.
                // Do NOT block indefinitely on t1.get(): HTTP/1.1 clients rarely half-close
                // their write side before reading EOF.
                runCatching { up.close() }
                runCatching { client.close() }
                runCatching { t1.get(250, TimeUnit.MILLISECONDS) }
                t1.cancel(true)
            } finally {
                responseDone.set(true)
                if (countedActiveLanReq) {
                    wifiActiveRequests.updateAndGet { cur -> (cur - 1).coerceAtLeast(0) }
                }
                endApiActivity()
            }
        } catch (_: Exception) {
            // Normal EOF / disconnect / timeout
        } finally {
            runCatching { upstream?.close() }
            runCatching { client.close() }
            if (isLanClient) {
                lanActiveSockets.remove(client)
                wifiActiveClients.updateAndGet { cur -> (cur - 1).coerceAtLeast(0) }
                onContinuityChanged?.invoke(status())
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
        var statusLine = readAsciiLine(upIn, 8192) ?: return
        // Cleanly forward interim 1xx responses (e.g. HTTP/1.1 100 Continue for large POST bodies)
        // before processing the final HTTP response headers.
        while (statusLine.startsWith("HTTP/1.1 1") || statusLine.startsWith("HTTP/1.0 1")) {
            val interim = StringBuilder(statusLine).append("\r\n")
            while (true) {
                val line = readAsciiLine(upIn, 8192) ?: break
                interim.append(line).append("\r\n")
                if (line.isEmpty()) break
            }
            dstOut.write(interim.toString().toByteArray(Charsets.ISO_8859_1))
            dstOut.flush()
            statusLine = readAsciiLine(upIn, 8192) ?: return
        }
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
        allowEngineKey: Boolean = true,
    ): Boolean {
        val bearer = extractBearerToken(headers)
        if (bearer.isNotEmpty()) return isTokenAuthorized(bearer, allowEngineKey = allowEngineKey)
        if (allowQueryKey) {
            val queryKey = extractQueryParam(rawTarget, "key").orEmpty().trim()
            if (queryKey.isNotEmpty()) return isTokenAuthorized(queryKey, allowEngineKey = allowEngineKey)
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
        isLanClient: Boolean = false,
    ) {
        val out = client.getOutputStream()
        val path = rawTarget.substringBefore('?')
        val (headers, bodyBytes) = readHttpHeadersAndBody(inp)
        val corsOrigin = if (path.startsWith("/tarkh/pair/")) null else allowedCorsOrigin(headers["origin"], isLanClient)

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

        // Strict Bearer authentication on ALL other /tarkh/* routes.
        val allowQueryKey = !isLanClient && (method == "GET" && path == "/tarkh/events")
        if (!isControlAuthorized(headers, rawTarget, allowQueryKey = allowQueryKey, allowEngineKey = !isLanClient)) {
            if (isLanClient) wifiBlockedRequests.incrementAndGet()
            writeJsonResponse(
                out,
                "401 Unauthorized",
                """{"error":{"message":"Unauthorized. Provide a valid Bearer token.","type":"authentication_error"}}""",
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

    private fun forwardRequestAndWatchDisconnect(
        clientIn: BufferedInputStream,
        upOut: java.io.OutputStream,
        up: Socket,
        contentLength: Long?,
        isChunked: Boolean,
        hasBody: Boolean,
        abortUpstreamOnEof: Boolean,
        responseDone: AtomicBoolean,
    ) {
        val buf = ByteArray(16384)
        var bodyCompleted = false
        fun abortUpstream() {
            runCatching { up.setSoLinger(true, 0) }
            runCatching { up.close() }
        }
        try {
            if (isChunked) {
                while (true) {
                    val sizeLine = readAsciiLine(clientIn, 8192) ?: run {
                        if (abortUpstreamOnEof && !responseDone.get()) abortUpstream()
                        return
                    }
                    upOut.write((sizeLine + "\r\n").toByteArray(Charsets.ISO_8859_1))
                    val sizeHex = sizeLine.substringBefore(';').trim()
                    val chunkSize = sizeHex.toLongOrNull(16) ?: run {
                        if (abortUpstreamOnEof && !responseDone.get()) abortUpstream()
                        return
                    }
                    if (chunkSize == 0L) {
                        while (true) {
                            val trailer = readAsciiLine(clientIn, 8192) ?: break
                            upOut.write((trailer + "\r\n").toByteArray(Charsets.ISO_8859_1))
                            if (trailer.isEmpty()) break
                        }
                        upOut.flush()
                        bodyCompleted = true
                        break
                    }
                    var rem = chunkSize + 2L // chunk payload + trailing CRLF
                    while (rem > 0L) {
                        val want = minOf(buf.size.toLong(), rem).toInt()
                        val n = clientIn.read(buf, 0, want)
                        if (n <= 0) {
                            if (abortUpstreamOnEof && !responseDone.get()) abortUpstream()
                            return
                        }
                        upOut.write(buf, 0, n)
                        rem -= n.toLong()
                    }
                    upOut.flush()
                }
            } else if (contentLength != null && contentLength > 0L) {
                var rem = contentLength
                while (rem > 0L) {
                    val want = minOf(buf.size.toLong(), rem).toInt()
                    val n = clientIn.read(buf, 0, want)
                    if (n <= 0) {
                        if (abortUpstreamOnEof && !responseDone.get()) abortUpstream()
                        return
                    }
                    upOut.write(buf, 0, n)
                    rem -= n.toLong()
                }
                upOut.flush()
                bodyCompleted = true
            } else if (!hasBody) {
                bodyCompleted = true
            }

            // Watch for premature LAN client disconnect (e.g. client idle-timeout retry) so quanta_core
            // immediately cancels dead prefill / queued work instead of piling up retries behind infer_mu_.
            while (!responseDone.get()) {
                val n = clientIn.read(buf)
                if (n <= 0) {
                    if (abortUpstreamOnEof && !responseDone.get()) {
                        abortUpstream()
                        return
                    }
                    break
                }
                if (!bodyCompleted) {
                    upOut.write(buf, 0, n)
                    upOut.flush()
                }
            }
        } catch (_: IOException) {
            if (!responseDone.get()) {
                abortUpstream()
                return
            }
        } finally {
            if (!up.isClosed && !responseDone.get()) {
                runCatching { up.shutdownOutput() }
            }
        }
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
        unregisterNetworkCallbackLocked()
        val hadSharedUsbPort = usbServer == null && wifiPort > 0 && usbPort == wifiPort
        runCatching { wifiServer?.close() }
        wifiServer = null
        val active = lanActiveSockets.toList()
        lanActiveSockets.clear()
        for (sock in active) runCatching { sock.close() }
        wifiHost = null
        wifiBindHost = "127.0.0.1"
        wifiPort = 0
        if (hadSharedUsbPort) {
            usbPort = 0
        }
        wifiActiveClients.set(0)
        wifiActiveRequests.set(0)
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
            if (keepUsb) {
                runCatching { ensureUsbProxyLocked() }
            }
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
        val lanTokensCount = paired.count { it.id.startsWith(LanAccessPolicy.LAN_TOKEN_ID_PREFIX) }
        val detectedIp = detectLanIpv4()
        if (wifiRunning.get()) {
            wifiHost = detectedIp
        }
        val effectiveLanIp = detectedIp ?: wifiHost
        return mapOf(
            "enginePort" to enginePort,
            "usbPort" to usbPort,
            "lanIp" to effectiveLanIp,
            "wifiEnabled" to wifiRunning.get(),
            "wifiHost" to wifiHost,
            "wifiBindHost" to if (wifiRunning.get()) wifiBindHost else "127.0.0.1",
            "wifiPort" to wifiPort,
            "lanRequestedPort" to lanRequestedPort,
            "lanAllowlist" to lanAllowlist.normalizedRaw,
            "wifiClients" to wifiActiveClients.get(),
            "wifiActiveRequests" to wifiActiveRequests.get(),
            "wifiRequestsTotal" to wifiRequestsTotal.get(),
            "wifiBlockedRequests" to wifiBlockedRequests.get(),
            "lanTokensCount" to lanTokensCount,
            "lanTokenHint" to lanTokenHint,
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
