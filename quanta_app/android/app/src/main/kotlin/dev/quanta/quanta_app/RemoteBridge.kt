package dev.quanta.quanta_app

import android.Manifest
import android.annotation.SuppressLint
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothServerSocket
import android.bluetooth.BluetoothSocket
import android.content.Context
import android.content.pm.PackageManager
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.os.Build
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.EOFException
import java.io.IOException
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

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
    private val context: Context,
    private val strings: NativeStrings,
) {
    companion object {
        val BT_SPP_UUID: UUID = UUID.fromString("7a8e4c20-5f11-4b9a-9e21-8c3d4f6a1b90")
        const val BT_SERVICE_NAME = "Tarkh Compute API"
        const val NSD_TYPE = "_tarkh._tcp."

        private const val FRAME_OPEN: Byte = 1
        private const val FRAME_DATA: Byte = 2
        private const val FRAME_CLOSE: Byte = 3
        private const val FRAME_PING: Byte = 4
        private const val FRAME_PONG: Byte = 5
        private const val MAX_FRAME_LEN = 65536
    }

    private val lock = Any()
    private val pool = Executors.newCachedThreadPool()

    @Volatile private var enginePort: Int = 8080
    @Volatile private var engineModelAlias: String = "quanta-local"

    // Wi-Fi LAN relay state
    private val wifiRunning = AtomicBoolean(false)
    @Volatile private var wifiServer: ServerSocket? = null
    @Volatile private var wifiHost: String? = null
    @Volatile private var wifiPort: Int = 0
    @Volatile private var wifiError: String? = null
    @Volatile private var nsdListener: NsdManager.RegistrationListener? = null
    @Volatile private var wifiActiveClients: Int = 0

    // Bluetooth RFCOMM relay state
    private val btRunning = AtomicBoolean(false)
    @Volatile private var btServer: BluetoothServerSocket? = null
    @Volatile private var btActiveSocket: BluetoothSocket? = null
    @Volatile private var btPeerName: String? = null
    @Volatile private var btError: String? = null

    fun updateTarget(port: Int, modelAlias: String) {
        enginePort = port
        engineModelAlias = modelAlias
    }

    fun hasBluetoothPermission(): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return true
        return context.checkSelfPermission(Manifest.permission.BLUETOOTH_CONNECT) ==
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
            // Skip cellular/VPN tunnels so we never bind on mobile WAN
            if (name.startsWith("rmnet") || name.startsWith("ccmni") || name.startsWith("pdp") ||
                name.startsWith("tun") || name.startsWith("ppp") || name.startsWith("dummy")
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

    fun setWifiEnabled(enabled: Boolean): Map<String, Any?> {
        synchronized(lock) {
            if (!enabled) {
                stopWifiLocked()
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
                    "Connect to Wi-Fi (or enable Phone Hotspot) first.",
                    "Connectez-vous au Wi-Fi (ou activez le partage de connexion) d'abord.",
                )
                return statusLocked()
            }
            val bindAddr = InetAddress.getByName(lanIp)
            val server = runCatching {
                ServerSocket().apply {
                    reuseAddress = true
                    bind(InetSocketAddress(bindAddr, enginePort), 32)
                }
            }.getOrElse {
                runCatching {
                    ServerSocket().apply {
                        reuseAddress = true
                        bind(InetSocketAddress(bindAddr, enginePort + 1), 32)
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
            registerMdnsLocked(server.localPort)
            pool.execute { acceptWifiLoop(server) }
            return statusLocked()
        }
    }

    private fun registerMdnsLocked(port: Int) {
        unregisterMdnsLocked()
        runCatching {
            val nsd = context.getSystemService(NsdManager::class.java) ?: return
            val info = NsdServiceInfo().apply {
                serviceName = "Tarkh-${Build.MODEL.replace(" ", "-")}"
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
        runCatching {
            context.getSystemService(NsdManager::class.java)?.unregisterService(listener)
        }
    }

    private fun acceptWifiLoop(server: ServerSocket) {
        while (wifiRunning.get() && !server.isClosed) {
            val client = try {
                server.accept()
            } catch (_: IOException) {
                break
            }
            // Enforce private LAN client addresses only
            val remote = client.inetAddress
            if (remote is Inet4Address && !remote.isLoopbackAddress && !isPrivateIpv4(remote)) {
                runCatching { client.close() }
                continue
            }
            pool.execute { proxyTcpClient(client) }
        }
    }

    private fun proxyTcpClient(client: Socket) {
        wifiActiveClients++
        var upstream: Socket? = null
        try {
            client.tcpNoDelay = true
            upstream = Socket().apply {
                tcpNoDelay = true
                connect(InetSocketAddress("127.0.0.1", enginePort), 3000)
            }
            val up = upstream
            val t1 = pool.submit { copyStream(client.getInputStream(), up.getOutputStream(), up) }
            copyStream(up.getInputStream(), client.getOutputStream(), client)
            runCatching { t1.get() }
        } catch (_: Exception) {
            // Normal EOF / disconnect
        } finally {
            runCatching { upstream?.close() }
            runCatching { client.close() }
            wifiActiveClients = (wifiActiveClients - 1).coerceAtLeast(0)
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
    fun setBluetoothEnabled(enabled: Boolean): Map<String, Any?> {
        synchronized(lock) {
            if (!enabled) {
                stopBluetoothLocked()
                return statusLocked()
            }
            if (btRunning.get() && btServer != null) {
                return statusLocked()
            }
            stopBluetoothLocked()
            btError = null
            if (!hasBluetoothPermission()) {
                btError = strings.text(
                    "Bluetooth permission required (Nearby devices).",
                    "Autorisation Bluetooth requise (Appareils à proximité).",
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
            val server = try {
                adapter.listenUsingRfcommWithServiceRecord(BT_SERVICE_NAME, BT_SPP_UUID)
            } catch (e: Exception) {
                btError = e.message ?: strings.text(
                    "Failed to open Bluetooth RFCOMM listener.",
                    "Échec de l'ouverture du pont Bluetooth RFCOMM.",
                )
                return statusLocked()
            }
            btServer = server
            btRunning.set(true)
            pool.execute { acceptBluetoothLoop(server) }
            return statusLocked()
        }
    }

    @SuppressLint("MissingPermission")
    private fun bluetoothAdapter(): BluetoothAdapter? =
        context.getSystemService(BluetoothManager::class.java)?.adapter

    @SuppressLint("MissingPermission")
    private fun acceptBluetoothLoop(server: BluetoothServerSocket) {
        while (btRunning.get()) {
            val socket = try {
                server.accept()
            } catch (_: IOException) {
                break
            }
            btActiveSocket = socket
            btPeerName = runCatching { socket.remoteDevice?.name ?: socket.remoteDevice?.address }.getOrNull()
            try {
                handleBluetoothSession(socket)
            } catch (_: Exception) {
                // Peer disconnected; loop back and accept next connection
            } finally {
                runCatching { socket.close() }
                if (btActiveSocket === socket) {
                    btActiveSocket = null
                    btPeerName = null
                }
            }
        }
    }

    private fun handleBluetoothSession(btSock: BluetoothSocket) {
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

        try {
            while (btRunning.get()) {
                val type = din.readByte()
                val connId = din.readInt()
                val len = din.readInt()
                if (len < 0 || len > MAX_FRAME_LEN) break
                val payload = if (len > 0) ByteArray(len).also { din.readFully(it) } else null

                when (type) {
                    FRAME_OPEN -> {
                        val up = runCatching {
                            Socket().apply {
                                tcpNoDelay = true
                                connect(InetSocketAddress("127.0.0.1", enginePort), 3000)
                            }
                        }.getOrNull()
                        if (up == null) {
                            runCatching { sendFrame(FRAME_CLOSE, connId) }
                        } else {
                            streams[connId] = up
                            pool.execute {
                                try {
                                    val buf = ByteArray(16384)
                                    val inp = up.getInputStream()
                                    while (btRunning.get()) {
                                        val n = inp.read(buf)
                                        if (n <= 0) break
                                        sendFrame(FRAME_DATA, connId, buf, n)
                                    }
                                } catch (_: Exception) {
                                    // Closed or unreachable
                                } finally {
                                    streams.remove(connId)?.let { runCatching { it.close() } }
                                    runCatching { sendFrame(FRAME_CLOSE, connId) }
                                }
                            }
                        }
                    }

                    FRAME_DATA -> {
                        val up = streams[connId]
                        if (up != null && payload != null) {
                            runCatching {
                                up.getOutputStream().write(payload)
                                up.getOutputStream().flush()
                            }.onFailure {
                                streams.remove(connId)?.let { runCatching { it.close() } }
                                runCatching { sendFrame(FRAME_CLOSE, connId) }
                            }
                        }
                    }

                    FRAME_CLOSE -> {
                        streams.remove(connId)?.let {
                            runCatching { it.shutdownInput() }
                            runCatching { it.shutdownOutput() }
                            runCatching { it.close() }
                        }
                    }

                    FRAME_PING -> {
                        sendFrame(FRAME_PONG, connId)
                    }
                }
            }
        } catch (_: EOFException) {
            // Normal peer disconnect
        } finally {
            for (s in streams.values) runCatching { s.close() }
            streams.clear()
        }
    }

    private fun stopWifiLocked() {
        wifiRunning.set(false)
        unregisterMdnsLocked()
        runCatching { wifiServer?.close() }
        wifiServer = null
        wifiHost = null
        wifiPort = 0
        wifiActiveClients = 0
    }

    private fun stopBluetoothLocked() {
        btRunning.set(false)
        runCatching { btActiveSocket?.close() }
        btActiveSocket = null
        btPeerName = null
        runCatching { btServer?.close() }
        btServer = null
    }

    fun stopAll() {
        synchronized(lock) {
            stopWifiLocked()
            stopBluetoothLocked()
            wifiError = null
            btError = null
        }
    }

    fun status(): Map<String, Any?> = synchronized(lock) { statusLocked() }

    @SuppressLint("MissingPermission")
    private fun statusLocked(): Map<String, Any?> {
        val adapter = runCatching { bluetoothAdapter() }.getOrNull()
        val btSupported = adapter != null
        val btOn = runCatching { adapter?.isEnabled == true }.getOrDefault(false)
        val btDeviceName = if (hasBluetoothPermission()) {
            runCatching { adapter?.name }.getOrNull() ?: Build.MODEL
        } else {
            Build.MODEL
        }
        return mapOf(
            "enginePort" to enginePort,
            "lanIp" to (wifiHost ?: detectLanIpv4()),
            "wifiEnabled" to wifiRunning.get(),
            "wifiHost" to wifiHost,
            "wifiPort" to wifiPort,
            "wifiClients" to wifiActiveClients,
            "wifiError" to wifiError,
            "btSupported" to btSupported,
            "btAdapterOn" to btOn,
            "btPermissionGranted" to hasBluetoothPermission(),
            "btEnabled" to btRunning.get(),
            "btDeviceName" to btDeviceName,
            "btPeerName" to btPeerName,
            "btUuid" to BT_SPP_UUID.toString(),
            "btError" to btError,
        )
    }
}
