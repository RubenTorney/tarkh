package dev.quanta.quanta_app

import android.Manifest
import android.annotation.SuppressLint
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothGatt
import android.bluetooth.BluetoothGattCallback
import android.bluetooth.BluetoothGattCharacteristic
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothProfile
import android.bluetooth.BluetoothSocket
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanFilter
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.Context
import android.content.pm.PackageManager
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.ParcelUuid
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.EOFException
import java.io.IOException
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Tarkh-to-Tarkh Peer Compute Client Bridge (tablet / second phone -> Tarkh Server phone).
 *
 * Enables a Tarkh client app to run with zero local model weights loaded by connecting to
 * another Tarkh device over:
 *  1. Wi-Fi LAN / Personal Hotspot via mDNS/NSD (`_tarkh._tcp.`) auto-discovery
 *     (cross-platform: Android <-> Android, Android <-> iPhone/iPad, Android <-> Desktop).
 *  2. Bluetooth direct via `TKBT` v1 multiplexed framing over:
 *     - Bluetooth Classic RFCOMM (`RemoteBridge.BT_SPP_UUID`) for Android <-> Android (1.5-2 Mbps).
 *     - BLE L2CAP CoC (`RemoteBridge.BT_BLE_SERVICE_UUID`, API 29+) for Android <-> iPhone/iPad
 *       with zero MFi chip and zero Wi-Fi/hotspot needed.
 *
 * Exposes a local loopback HTTP proxy (`http://127.0.0.1:<localPort>/v1`) so Flutter's
 * `LlamaClient` streams SSE chat completions transparently with Bearer key authentication.
 */
internal class PeerClientBridge(
    private val context: Context,
    private val strings: NativeStrings,
) {
    private val lock = Any()
    private val pool = Executors.newCachedThreadPool()
    private val nextConnId = AtomicInteger(1)

    private val tunnelRunning = AtomicBoolean(false)
    @Volatile private var localServer: ServerSocket? = null
    @Volatile private var localPort: Int = 0
    @Volatile private var btSocket: BluetoothSocket? = null
    @Volatile private var peerName: String? = null
    @Volatile private var peerAddress: String? = null
    @Volatile private var peerTransport: String? = null
    @Volatile private var lastError: String? = null
    // Remembers last explicitly connected Bluetooth peer so Tarkh automatically reconnects
    // after phone sleep/Doze on the exact same local loopback port (cleared only on explicit disconnect).
    @Volatile private var autoReconnectEnabled: Boolean = false
    @Volatile private var lastPeerAddress: String? = null
    @Volatile private var lastPreferredTransport: String = "auto"
    @Volatile private var lastExplicitPsm: Int = 0
    @Volatile private var lastLocalPort: Int = 0
    private val reconnecting = AtomicBoolean(false)

    fun hasBluetoothConnectPermission(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return true
        return context.checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT) ==
            PackageManager.PERMISSION_GRANTED
    }

    fun hasBluetoothScanPermission(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return true
        return context.checkSelfPermission(Manifest.permission.BLUETOOTH_SCAN) ==
            PackageManager.PERMISSION_GRANTED
    }

    private fun bluetoothAdapter(): BluetoothAdapter? =
        context.getSystemService(BluetoothManager::class.java)?.adapter

    /**
     * Discovers Tarkh Compute Servers advertising `_tarkh._tcp.` on the current Wi-Fi / Hotspot LAN.
     * Runs synchronously on the worker thread for [durationMs] and returns deduplicated peers.
     * Serializes `nsd.resolveService` calls one at a time so multiple peers never trigger `FAILURE_ALREADY_ACTIVE`.
     */
    fun discoverWifiPeers(durationMs: Long = 2400L): List<Map<String, Any?>> {
        val nsd = context.getSystemService(NsdManager::class.java) ?: return emptyList()
        val found = ConcurrentHashMap<String, Map<String, Any?>>()
        val resolveLock = Any()
        val resolveQueue = ArrayDeque<NsdServiceInfo>()
        val queuedNames = mutableSetOf<String>()
        var resolving = false
        val stopped = AtomicBoolean(false)

        fun resolveNext() {
            val next = synchronized(resolveLock) {
                if (stopped.get() || resolving || resolveQueue.isEmpty()) return
                resolving = true
                resolveQueue.removeFirst()
            }
            val started = runCatching {
                @Suppress("DEPRECATION")
                nsd.resolveService(
                    next,
                    object : NsdManager.ResolveListener {
                        override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) {
                            synchronized(resolveLock) { resolving = false }
                            resolveNext()
                        }

                        override fun onServiceResolved(info: NsdServiceInfo) {
                            try {
                                @Suppress("DEPRECATION")
                                val hostAddr = info.host ?: return
                                val host = (hostAddr as? Inet4Address)?.hostAddress
                                    ?: hostAddr.hostAddress
                                    ?: return
                                if (host.startsWith("127.") || host.contains(":")) return
                                val port = info.port
                                if (port <= 0) return
                                val model = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP) {
                                    info.attributes["model"]?.let { String(it, Charsets.UTF_8) } ?: ""
                                } else {
                                    ""
                                }
                                val endpoint = "http://$host:$port/v1"
                                found[endpoint] = mapOf(
                                    "name" to info.serviceName,
                                    "host" to host,
                                    "port" to port,
                                    "model" to model,
                                    "endpoint" to endpoint,
                                )
                            } finally {
                                synchronized(resolveLock) { resolving = false }
                                resolveNext()
                            }
                        }
                    },
                )
                true
            }.getOrDefault(false)
            if (!started) {
                synchronized(resolveLock) { resolving = false }
                resolveNext()
            }
        }

        val multicastLock = runCatching {
            val wm = context.applicationContext.getSystemService(WifiManager::class.java)
            wm?.createMulticastLock("tarkh:nsd")?.apply {
                setReferenceCounted(false)
                acquire()
            }
        }.getOrNull()

        val discoveryListener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) {}
            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                if (!serviceInfo.serviceType.contains("_tarkh")) return
                val shouldStart = synchronized(resolveLock) {
                    if (stopped.get()) return
                    val key = "${serviceInfo.serviceName}|${serviceInfo.serviceType}"
                    if (queuedNames.add(key)) {
                        resolveQueue.addLast(serviceInfo)
                        !resolving
                    } else {
                        false
                    }
                }
                if (shouldStart) resolveNext()
            }
            override fun onServiceLost(serviceInfo: NsdServiceInfo) {}
            override fun onDiscoveryStopped(serviceType: String) {}
            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {}
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {}
        }

        try {
            nsd.discoverServices(RemoteBridge.NSD_TYPE, NsdManager.PROTOCOL_DNS_SD, discoveryListener)
            Thread.sleep(durationMs.coerceIn(1000L, 6000L))
        } catch (_: Exception) {
            // Return whatever was discovered before interruption
        } finally {
            stopped.set(true)
            synchronized(resolveLock) { resolveQueue.clear() }
            runCatching { nsd.stopServiceDiscovery(discoveryListener) }
            runCatching { if (multicastLock?.isHeld == true) multicastLock.release() }
        }

        return found.values.sortedBy { (it["name"] as? String) ?: "" }
    }

    /**
     * Lists bonded (paired) Bluetooth devices + optional nearby BLE L2CAP Tarkh servers
     * (e.g. an iPhone/iPad or Android phone running Tarkh Server).
     */
    @SuppressLint("MissingPermission")
    fun listBluetoothPeers(scanBleMs: Long = 1600L): Map<String, Any?> {
        val adapter = bluetoothAdapter()
        if (adapter == null) {
            return mapOf(
                "supported" to false,
                "adapterOn" to false,
                "permissionGranted" to false,
                "peers" to emptyList<Map<String, Any?>>(),
                "error" to strings.text(
                    "Bluetooth hardware is unavailable on this device.",
                    "Bluetooth indisponible sur cet appareil.",
                ),
            )
        }
        val hasConn = hasBluetoothConnectPermission()
        if (!hasConn) {
            return mapOf(
                "supported" to true,
                "adapterOn" to runCatching { adapter.isEnabled }.getOrDefault(false),
                "permissionGranted" to false,
                "peers" to emptyList<Map<String, Any?>>(),
                "error" to strings.text(
                    "Bluetooth permission required (Nearby devices).",
                    "Autorisation Bluetooth requise (Appareils à proximité).",
                ),
            )
        }
        if (!adapter.isEnabled) {
            return mapOf(
                "supported" to true,
                "adapterOn" to false,
                "permissionGranted" to true,
                "peers" to emptyList<Map<String, Any?>>(),
                "error" to strings.text(
                    "Turn on Bluetooth in Android settings first.",
                    "Activez le Bluetooth dans les réglages Android d'abord.",
                ),
            )
        }

        val peersByAddr = linkedMapOf<String, MutableMap<String, Any?>>()
        val bondedNameToAddr = mutableMapOf<String, String>()

        // 1. Paired (bonded) Bluetooth devices FIRST (prefer fast, reliable Classic RFCOMM on Android <-> Android!)
        val bonded = runCatching { adapter.bondedDevices }.getOrNull().orEmpty()
        for (dev in bonded) {
            val addr = dev.address ?: continue
            val name = runCatching { dev.name }.getOrNull()?.takeIf { it.isNotBlank() } ?: addr
            val supportsClassic = dev.type != BluetoothDevice.DEVICE_TYPE_LE
            peersByAddr[addr] = mutableMapOf(
                "name" to name,
                "address" to addr,
                "paired" to true,
                "transport" to if (supportsClassic) "rfcomm" else "ble_l2cap",
                "tarkhDetected" to false,
                "rssi" to 0,
            )
            if (name != addr) {
                bondedNameToAddr[name.lowercase()] = addr
            }
        }

        // 2. Optional short BLE scan for Tarkh BLE L2CAP servers:
        //    - If a BLE advertisement matches an already-paired Classic device by name/MAC,
        //      flag that paired entry `tarkhDetected = true` while KEEPING Classic RFCOMM
        //      (never replace its MAC with a rotating BLE RPA!).
        //    - Only add standalone BLE-only peers (e.g. iPhone/iPad) when unpaired in Classic.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && hasBluetoothScanPermission() && scanBleMs > 0) {
            val scanner = runCatching { adapter.bluetoothLeScanner }.getOrNull()
            if (scanner != null) {
                val filter = ScanFilter.Builder()
                    .setServiceUuid(ParcelUuid(RemoteBridge.BT_BLE_SERVICE_UUID))
                    .build()
                val settings = ScanSettings.Builder()
                    .setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY)
                    .build()
                val cb = object : ScanCallback() {
                    override fun onScanResult(callbackType: Int, result: ScanResult) {
                        val dev = result.device ?: return
                        val addr = dev.address ?: return
                        val devName = result.scanRecord?.deviceName
                            ?: runCatching { dev.name }.getOrNull()
                            ?: addr
                        val matchedClassicAddr = peersByAddr[addr]?.let { addr }
                            ?: bondedNameToAddr[devName.lowercase()]
                        if (matchedClassicAddr != null) {
                            peersByAddr[matchedClassicAddr]?.let { entry ->
                                entry["tarkhDetected"] = true
                                entry["rssi"] = result.rssi
                            }
                        } else {
                            peersByAddr[addr] = mutableMapOf(
                                "name" to devName,
                                "address" to addr,
                                "paired" to (dev.bondState == BluetoothDevice.BOND_BONDED),
                                "transport" to "ble_l2cap",
                                "tarkhDetected" to true,
                                "rssi" to result.rssi,
                            )
                        }
                    }
                }
                try {
                    scanner.startScan(listOf(filter), settings, cb)
                    Thread.sleep(scanBleMs.coerceIn(400L, 3000L))
                } catch (_: Exception) {
                    // Best-effort BLE discovery
                } finally {
                    runCatching { scanner.stopScan(cb) }
                }
            }
        }

        val sorted = peersByAddr.values.sortedWith(
            compareByDescending<Map<String, Any?>> { it["tarkhDetected"] == true }
                .thenByDescending { it["paired"] == true }
                .thenBy { ((it["name"] as? String) ?: "").lowercase() },
        )
        return mapOf(
            "supported" to true,
            "adapterOn" to true,
            "permissionGranted" to true,
            "peers" to sorted,
            "error" to null,
        )
    }

    /**
     * Connects to a remote Tarkh server over Bluetooth (RFCOMM for Android <-> Android,
     * or BLE L2CAP CoC for Android <-> iPhone/iPad / Android BLE) and exposes a local
     * loopback HTTP/SSE proxy at `http://127.0.0.1:<localPort>/v1`.
     */
    @SuppressLint("MissingPermission")
    fun connectBluetoothPeer(
        address: String,
        preferredTransport: String = "auto",
        explicitPsm: Int = 0,
        preferredLocalPort: Int = 0,
    ): Map<String, Any?> {
        synchronized(lock) {
            disconnectLocked(clearReconnectTarget = false)
            lastError = null

            if (!hasBluetoothConnectPermission()) {
                lastError = strings.text(
                    "Bluetooth permission required (Nearby devices).",
                    "Autorisation Bluetooth requise (Appareils à proximité).",
                )
                return statusLocked()
            }
            val adapter = bluetoothAdapter()
            if (adapter == null || !adapter.isEnabled) {
                lastError = strings.text(
                    "Turn on Bluetooth before connecting.",
                    "Activez le Bluetooth avant de vous connecter.",
                )
                return statusLocked()
            }

            val device = try {
                adapter.getRemoteDevice(address.trim().uppercase())
            } catch (_: IllegalArgumentException) {
                lastError = strings.text(
                    "Invalid Bluetooth address: $address",
                    "Adresse Bluetooth invalide : $address",
                )
                return statusLocked()
            }

            runCatching { adapter.cancelDiscovery() }

            var socket: BluetoothSocket? = null
            var usedTransport = preferredTransport
            var connectErr: Exception? = null

            // Try BLE L2CAP first if explicitly requested or PSM given
            if ((preferredTransport == "ble_l2cap" || explicitPsm > 0) &&
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q
            ) {
                try {
                    val psm = if (explicitPsm > 0) explicitPsm else queryBleL2capPsm(device)
                    if (psm > 0) {
                        val s = runCatching {
                            device.createInsecureL2capChannel(psm).also { it.connect() }
                        }.getOrElse {
                            device.createL2capChannel(psm).also { it.connect() }
                        }
                        socket = s
                        usedTransport = "ble_l2cap"
                    } else if (preferredTransport == "ble_l2cap") {
                        throw IOException("Tarkh BLE L2CAP service not found on peer.")
                    }
                } catch (e: Exception) {
                    connectErr = e
                }
            }

            // Classic RFCOMM SPP (Android <-> Android, ~1.5-2 Mbps):
            // Try insecure RFCOMM first (matching RemoteBridge's MITM-free Just Works listener)
            // on both custom UUID and standard SIG SPP UUID, with secure fallback.
            if (socket == null && preferredTransport != "ble_l2cap") {
                val creators: List<() -> BluetoothSocket> = listOf(
                    { device.createInsecureRfcommSocketToServiceRecord(RemoteBridge.BT_SPP_UUID) },
                    { device.createInsecureRfcommSocketToServiceRecord(RemoteBridge.BT_STANDARD_SPP_UUID) },
                    { device.createRfcommSocketToServiceRecord(RemoteBridge.BT_SPP_UUID) },
                )
                for ((idx, createSock) in creators.withIndex()) {
                    var candidate: BluetoothSocket? = null
                    try {
                        if (idx > 0) Thread.sleep(250)
                        candidate = createSock()
                        candidate.connect()
                        if (probeTkbtPing(candidate)) {
                            socket = candidate
                            usedTransport = "rfcomm"
                            break
                        } else {
                            runCatching { candidate.close() }
                            connectErr = IOException("Peer did not answer TKBT ping")
                        }
                    } catch (e: Exception) {
                        runCatching { candidate?.close() }
                        connectErr = e
                    }
                }
            }

            // Fallback: if "auto" failed RFCOMM (e.g. peer is an iPhone/iPad!), try BLE L2CAP CoC
            if (socket == null && preferredTransport == "auto" && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                try {
                    val psm = queryBleL2capPsm(device)
                    if (psm > 0) {
                        val s = runCatching {
                            device.createInsecureL2capChannel(psm).also { it.connect() }
                        }.getOrElse {
                            device.createL2capChannel(psm).also { it.connect() }
                        }
                        socket = s
                        usedTransport = "ble_l2cap"
                    }
                } catch (e: Exception) {
                    connectErr = e
                }
            }

            val connectedSocket = socket
            if (connectedSocket == null) {
                lastError = strings.text(
                    "Could not connect to Tarkh Bluetooth bridge on ${runCatching { device.name }.getOrNull() ?: address}. Make sure Bluetooth Bridge is ON on the server phone. (${connectErr?.message ?: "timeout"})",
                    "Impossible de joindre le pont Bluetooth Tarkh sur ${runCatching { device.name }.getOrNull() ?: address}. Vérifiez que le Pont Bluetooth est activé sur le téléphone serveur. (${connectErr?.message ?: "délai dépassé"})",
                )
                return statusLocked()
            }

            val server = ServerSocket().apply {
                reuseAddress = true
                val bound = if (preferredLocalPort in 1024..65535) {
                    runCatching {
                        bind(InetSocketAddress(InetAddress.getByName("127.0.0.1"), preferredLocalPort), 32)
                        true
                    }.getOrDefault(false)
                } else {
                    false
                }
                if (!bound) {
                    bind(InetSocketAddress(InetAddress.getByName("127.0.0.1"), 0), 32)
                }
            }

            btSocket = connectedSocket
            localServer = server
            localPort = server.localPort
            peerAddress = device.address
            peerName = runCatching { device.name }.getOrNull()?.takeIf { it.isNotBlank() } ?: device.address
            peerTransport = usedTransport
            autoReconnectEnabled = true
            lastPeerAddress = device.address
            lastPreferredTransport = preferredTransport
            lastExplicitPsm = explicitPsm
            lastLocalPort = server.localPort
            tunnelRunning.set(true)

            startMultiplexedProxy(server, connectedSocket)
            return statusLocked()
        }
    }

    @SuppressLint("MissingPermission")
    private fun queryBleL2capPsm(device: BluetoothDevice): Int {
        val latch = CountDownLatch(1)
        val psmHolder = AtomicInteger(0)
        var gattRef: BluetoothGatt? = null

        val cb = object : BluetoothGattCallback() {
            override fun onConnectionStateChange(gatt: BluetoothGatt, status: Int, newState: Int) {
                if (status != BluetoothGatt.GATT_SUCCESS) {
                    latch.countDown()
                    return
                }
                if (newState == BluetoothProfile.STATE_CONNECTED) {
                    gatt.discoverServices()
                } else if (newState == BluetoothProfile.STATE_DISCONNECTED) {
                    latch.countDown()
                }
            }

            override fun onServicesDiscovered(gatt: BluetoothGatt, status: Int) {
                val svc = gatt.getService(RemoteBridge.BT_BLE_SERVICE_UUID)
                val ch = svc?.getCharacteristic(RemoteBridge.BT_BLE_PSM_CHAR_UUID)
                if (status == BluetoothGatt.GATT_SUCCESS && ch != null) {
                    gatt.readCharacteristic(ch)
                } else {
                    latch.countDown()
                }
            }

            @Deprecated("Deprecated in Android 13; kept for API 29-32 compatibility")
            override fun onCharacteristicRead(
                gatt: BluetoothGatt,
                characteristic: BluetoothGattCharacteristic,
                status: Int,
            ) {
                if (status == BluetoothGatt.GATT_SUCCESS) {
                    @Suppress("DEPRECATION")
                    parsePsmBytes(characteristic.value)?.let { psmHolder.set(it) }
                }
                latch.countDown()
            }

            override fun onCharacteristicRead(
                gatt: BluetoothGatt,
                characteristic: BluetoothGattCharacteristic,
                value: ByteArray,
                status: Int,
            ) {
                if (status == BluetoothGatt.GATT_SUCCESS) {
                    parsePsmBytes(value)?.let { psmHolder.set(it) }
                }
                latch.countDown()
            }
        }

        try {
            gattRef = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                device.connectGatt(context, false, cb, BluetoothDevice.TRANSPORT_LE)
            } else {
                device.connectGatt(context, false, cb)
            }
            latch.await(5, TimeUnit.SECONDS)
        } finally {
            runCatching { gattRef?.disconnect() }
            runCatching { gattRef?.close() }
        }
        return psmHolder.get()
    }

    private fun probeTkbtPing(sock: BluetoothSocket): Boolean {
        return try {
            val out = DataOutputStream(sock.outputStream)
            val inp = DataInputStream(sock.inputStream)
            out.writeByte(RemoteBridge.FRAME_PING.toInt())
            out.writeInt(0)
            out.writeInt(0)
            out.flush()
            val latch = CountDownLatch(1)
            val ok = AtomicBoolean(false)
            pool.execute {
                try {
                    val t = inp.readByte()
                    inp.readInt()
                    val len = inp.readInt()
                    if (len in 1..RemoteBridge.MAX_FRAME_LEN) {
                        val skip = ByteArray(len)
                        inp.readFully(skip)
                    }
                    if (t == RemoteBridge.FRAME_PONG) ok.set(true)
                } catch (_: Exception) {
                } finally {
                    latch.countDown()
                }
            }
            latch.await(3, TimeUnit.SECONDS) && ok.get()
        } catch (_: Exception) {
            false
        }
    }

    private fun parsePsmBytes(bytes: ByteArray?): Int? {
        if (bytes == null || bytes.size < 2) return null
        val psm = (bytes[0].toInt() and 0xFF) or ((bytes[1].toInt() and 0xFF) shl 8)
        return if (psm in 1..65535) psm else null
    }

    private fun startMultiplexedProxy(server: ServerSocket, btSock: BluetoothSocket) {
        val din = DataInputStream(BufferedInputStream(btSock.inputStream, 32768))
        val dout = DataOutputStream(BufferedOutputStream(btSock.outputStream, 32768))
        val writeLock = Any()
        val streams = ConcurrentHashMap<Int, Socket>()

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

        // Reader thread: demultiplexes incoming TKBT frames from server phone -> local HTTP sockets
        pool.execute {
            try {
                while (tunnelRunning.get()) {
                    val type = din.readByte()
                    val connId = din.readInt()
                    val len = din.readInt()
                    if (len < 0 || len > RemoteBridge.MAX_FRAME_LEN) break
                    val payload = if (len > 0) ByteArray(len).also { din.readFully(it) } else null
                    when (type) {
                        RemoteBridge.FRAME_DATA -> {
                            val local = streams[connId]
                            if (local != null && payload != null) {
                                runCatching {
                                    local.getOutputStream().write(payload)
                                    local.getOutputStream().flush()
                                }.onFailure {
                                    streams.remove(connId)?.let { runCatching { it.close() } }
                                    runCatching { sendFrame(RemoteBridge.FRAME_CLOSE, connId) }
                                }
                            }
                        }

                        RemoteBridge.FRAME_CLOSE -> {
                            streams.remove(connId)?.let {
                                runCatching { it.shutdownOutput() }
                                runCatching { it.close() }
                            }
                        }

                        RemoteBridge.FRAME_PING -> {
                            runCatching { sendFrame(RemoteBridge.FRAME_PONG, connId) }
                        }
                    }
                }
            } catch (_: EOFException) {
                // Server disconnected cleanly
            } catch (_: Exception) {
                // Link dropped
            } finally {
                for (s in streams.values) runCatching { s.close() }
                streams.clear()
                synchronized(lock) {
                    if (btSocket === btSock) {
                        // Link dropped (e.g. phone Doze/sleep) -> preserve reconnect target for wake!
                        disconnectLocked(clearReconnectTarget = false)
                    }
                }
            }
        }

        // Accept thread: accepts local HTTP/SSE connections from Flutter's LlamaClient -> multiplexes onto Bluetooth
        pool.execute {
            while (tunnelRunning.get() && !server.isClosed) {
                val client = try {
                    server.accept()
                } catch (_: IOException) {
                    break
                }
                val connId = nextConnId.getAndIncrement()
                streams[connId] = client
                pool.execute {
                    try {
                        client.tcpNoDelay = true
                        sendFrame(RemoteBridge.FRAME_OPEN, connId)
                        val buf = ByteArray(16384)
                        val inp = client.getInputStream()
                        var abnormal = false
                        try {
                            while (tunnelRunning.get()) {
                                val n = inp.read(buf)
                                if (n <= 0) break
                                sendFrame(RemoteBridge.FRAME_DATA, connId, buf, n)
                            }
                        } catch (_: Exception) {
                            abnormal = true
                        }
                        if (!abnormal && tunnelRunning.get() && !client.isClosed) {
                            // Local client half-closed write side after sending HTTP request;
                            // keep local socket open until server responds and sends FRAME_CLOSE.
                            runCatching { sendFrame(RemoteBridge.FRAME_HALF_CLOSE, connId) }
                        } else {
                            streams.remove(connId)?.let { runCatching { it.close() } }
                            runCatching { sendFrame(RemoteBridge.FRAME_CLOSE, connId) }
                        }
                    } catch (_: Exception) {
                        // Local closed or Bluetooth dropped
                        streams.remove(connId)?.let { runCatching { it.close() } }
                        runCatching { sendFrame(RemoteBridge.FRAME_CLOSE, connId) }
                    }
                }
            }
        }
    }

    /**
     * Automatically restores a previously active Bluetooth peer tunnel after phone wake / Doze
     * using the same local loopback port so active chat sessions keep working seamlessly.
     */
    fun reconnectIfNeededAsync() {
        if (!autoReconnectEnabled || tunnelRunning.get()) return
        val addr = lastPeerAddress ?: return
        if (!hasBluetoothConnectPermission()) return
        val adapter = bluetoothAdapter() ?: return
        if (!adapter.isEnabled) return
        if (!reconnecting.compareAndSet(false, true)) return
        val transport = lastPreferredTransport
        val psm = lastExplicitPsm
        val port = lastLocalPort
        pool.execute {
            try {
                if (autoReconnectEnabled && !tunnelRunning.get()) {
                    connectBluetoothPeer(
                        address = addr,
                        preferredTransport = transport,
                        explicitPsm = psm,
                        preferredLocalPort = port,
                    )
                }
            } catch (_: Exception) {
                // Best-effort silent wake reconnect
            } finally {
                reconnecting.set(false)
            }
        }
    }

    fun disconnect(): Map<String, Any?> = synchronized(lock) {
        disconnectLocked(clearReconnectTarget = true)
        lastError = null
        statusLocked()
    }

    private fun disconnectLocked(clearReconnectTarget: Boolean = true) {
        tunnelRunning.set(false)
        runCatching { localServer?.close() }
        localServer = null
        localPort = 0
        runCatching { btSocket?.close() }
        btSocket = null
        peerName = null
        peerAddress = null
        peerTransport = null
        if (clearReconnectTarget) {
            autoReconnectEnabled = false
            lastPeerAddress = null
            lastPreferredTransport = "auto"
            lastExplicitPsm = 0
            lastLocalPort = 0
        }
    }

    fun status(): Map<String, Any?> = synchronized(lock) { statusLocked() }

    private fun statusLocked(): Map<String, Any?> {
        val active = tunnelRunning.get() && localPort > 0
        return mapOf(
            "connected" to active,
            "localPort" to if (active) localPort else 0,
            "endpoint" to if (active) "http://127.0.0.1:$localPort/v1" else null,
            "peerName" to peerName,
            "peerAddress" to peerAddress,
            "transport" to peerTransport,
            "error" to lastError,
        )
    }
}
