// TarkhPeerBridge.swift
// Cross-platform Apple (iOS / iPadOS / macOS) Peer Compute Bridge for Tarkh.
//
// Interoperates natively with Android `RemoteBridge.kt` & `PeerClientBridge.kt`:
//  1. Wi-Fi LAN / Personal Hotspot: Bonjour `_tarkh._tcp.` discovery via `NWBrowser`
//     (zero-config Android Phone <-> iPhone/iPad <-> Mac HTTP/SSE streaming).
//  2. Bluetooth without MFi: CoreBluetooth BLE L2CAP CoC (`CBL2CAPChannel`, iOS 11+ / macOS 10.14+)
//     using the exact same `TKBT` v1 framed multiplexing protocol as Android `RemoteBridge.kt`
//     (Service UUID: 7a8e4c21-5f11-4b9a-9e21-8c3d4f6a1b90, PSM Char: 7a8e4c22-5f11-4b9a-9e21-8c3d4f6a1b90).
//
// Required Info.plist keys on iOS / iPadOS:
//   - NSLocalNetworkUsageDescription: "Discover nearby Tarkh compute servers on your Wi-Fi network."
//   - NSBonjourServices: ["_tarkh._tcp"]
//   - NSBluetoothAlwaysUsageDescription: "Connect directly to your Tarkh compute phone over Bluetooth."

import Foundation
import Network
import CoreBluetooth

public final class TarkhPeerBridge: NSObject {
    public static let nsdType = "_tarkh._tcp"
    public static let bleServiceUUID = CBUUID(string: "7a8e4c21-5f11-4b9a-9e21-8c3d4f6a1b90")
    public static let blePsmCharUUID = CBUUID(string: "7a8e4c22-5f11-4b9a-9e21-8c3d4f6a1b90")

    private static let frameOpen: UInt8 = 1
    private static let frameData: UInt8 = 2
    private static let frameClose: UInt8 = 3
    private static let framePing: UInt8 = 4
    private static let framePong: UInt8 = 5
    private static let frameHalfClose: UInt8 = 6
    private static let maxFrameLen: Int = 65536

    private let queue = DispatchQueue(label: "dev.quanta.tarkh.peer", qos: .userInitiated)
    private var browser: NWBrowser?
    private var central: CBCentralManager?
    private var discoveredPeripherals: [String: (peripheral: CBPeripheral, name: String, rssi: Int)] = [:]
    private var activePeripheral: CBPeripheral?
    private var activeChannel: CBL2CAPChannel?
    private var loopbackListener: NWListener?
    private var localPort: UInt16 = 0
    private var activePeerName: String?
    private var activePeerAddress: String?
    private var lastError: String?
    private var pendingConnectCompletion: (([String: Any?]) -> Void)?
    private var localStreams: [UInt32: NWConnection] = [:]
    private var nextConnId: UInt32 = 1
    private var rxBuffer = Data()

    // MARK: - 1. Cross-Platform Wi-Fi LAN / Hotspot Bonjour Discovery (`_tarkh._tcp`)

    public func discoverWifiPeers(durationMs: Int = 2400, completion: @escaping ([[String: Any?]]) -> Void) {
        queue.async {
            var peers: [String: [String: Any?]] = [:]
            let descriptor = NWBrowser.Descriptor.bonjourWithTXTRecord(type: Self.nsdType, domain: "local.")
            let params = NWParameters()
            params.includePeerToPeer = true
            let b = NWBrowser(for: descriptor, using: params)
            self.browser = b

            b.browseResultsChangedHandler = { results, _ in
                for result in results {
                    guard case let .service(name, _, _, _) = result.endpoint else { continue }
                    var model = ""
                    if case let .bonjour(txt) = result.metadata,
                       let m = txt.dictionary["model"] {
                        model = m
                    }
                    let conn = NWConnection(to: result.endpoint, using: .tcp)
                    conn.stateUpdateHandler = { state in
                        if case .ready = state {
                            if let path = conn.currentPath,
                               case let .hostPort(host, port) = path.remoteEndpoint {
                                let hostStr = "\(host)".components(separatedBy: "%").first ?? "\(host)"
                                if !hostStr.contains(":") {
                                    let ep = "http://\(hostStr):\(port.rawValue)/v1"
                                    peers[ep] = [
                                        "name": name,
                                        "host": hostStr,
                                        "port": Int(port.rawValue),
                                        "model": model,
                                        "endpoint": ep,
                                    ]
                                }
                            }
                            conn.cancel()
                        } else if case .failed = state {
                            conn.cancel()
                        }
                    }
                    conn.start(queue: self.queue)
                }
            }
            b.start(queue: self.queue)

            let clampedMs = max(1000, min(6000, durationMs))
            self.queue.asyncAfter(deadline: .now() + .milliseconds(clampedMs)) {
                b.cancel()
                self.browser = nil
                let sorted = peers.values.sorted {
                    (($0["name"] as? String) ?? "") < (($1["name"] as? String) ?? "")
                }
                completion(sorted)
            }
        }
    }

    // MARK: - 2. Cross-Platform BLE L2CAP CoC Client (Android Phone <-> iPhone/iPad, zero MFi)

    public func listBluetoothPeers(scanMs: Int = 1800, completion: @escaping ([String: Any?]) -> Void) {
        queue.async {
            if self.central == nil {
                self.central = CBCentralManager(delegate: self, queue: self.queue)
            }
            guard let cm = self.central else {
                completion(["supported": false, "adapterOn": false, "permissionGranted": false, "peers": []])
                return
            }
            self.discoveredPeripherals.removeAll()
            let waitStart = cm.state == .unknown ? 400 : 0
            self.queue.asyncAfter(deadline: .now() + .milliseconds(waitStart)) {
                guard cm.state == .poweredOn else {
                    completion([
                        "supported": cm.state != .unsupported,
                        "adapterOn": false,
                        "permissionGranted": cm.state != .unauthorized,
                        "peers": [],
                        "error": "Turn on Bluetooth in iOS Settings first.",
                    ])
                    return
                }
                cm.scanForPeripherals(withServices: [Self.bleServiceUUID], options: [
                    CBCentralManagerScanOptionAllowDuplicatesKey: false,
                ])
                let clamped = max(600, min(4000, scanMs))
                self.queue.asyncAfter(deadline: .now() + .milliseconds(clamped)) {
                    cm.stopScan()
                    let list: [[String: Any?]] = self.discoveredPeripherals.map { addr, item in
                        [
                            "name": item.name,
                            "address": addr,
                            "paired": false,
                            "transport": "ble_l2cap",
                            "tarkhDetected": true,
                            "rssi": item.rssi,
                        ]
                    }.sorted { (($0["rssi"] as? Int) ?? -999) > (($1["rssi"] as? Int) ?? -999) }
                    completion([
                        "supported": true,
                        "adapterOn": true,
                        "permissionGranted": true,
                        "peers": list,
                        "error": nil,
                    ])
                }
            }
        }
    }

    public func connectBluetoothPeer(address: String, completion: @escaping ([String: Any?]) -> Void) {
        queue.async {
            self.disconnectInternal()
            self.lastError = nil
            guard let cm = self.central, cm.state == .poweredOn else {
                self.lastError = "Bluetooth is powered off."
                completion(self.statusDict())
                return
            }
            guard let entry = self.discoveredPeripherals[address] else {
                self.lastError = "Scan for nearby Tarkh BLE devices first."
                completion(self.statusDict())
                return
            }
            self.activePeripheral = entry.peripheral
            self.activePeerName = entry.name
            self.activePeerAddress = address
            self.pendingConnectCompletion = completion
            entry.peripheral.delegate = self
            cm.connect(entry.peripheral, options: nil)
        }
    }

    public func disconnect() -> [String: Any?] {
        queue.sync {
            disconnectInternal()
            lastError = nil
            return statusDict()
        }
    }

    public func status() -> [String: Any?] {
        queue.sync { statusDict() }
    }

    private func disconnectInternal() {
        loopbackListener?.cancel()
        loopbackListener = nil
        localPort = 0
        for conn in localStreams.values { conn.cancel() }
        localStreams.removeAll()
        activeChannel?.inputStream.close()
        activeChannel?.outputStream.close()
        activeChannel = nil
        if let p = activePeripheral { central?.cancelPeripheralConnection(p) }
        activePeripheral = nil
        activePeerName = nil
        activePeerAddress = nil
        rxBuffer.removeAll()
    }

    private func statusDict() -> [String: Any?] {
        let ok = activeChannel != nil && localPort > 0
        return [
            "connected": ok,
            "localPort": ok ? Int(localPort) : 0,
            "endpoint": ok ? "http://127.0.0.1:\(localPort)/v1" : nil,
            "peerName": activePeerName,
            "peerAddress": activePeerAddress,
            "transport": ok ? "ble_l2cap" : nil,
            "error": lastError,
        ]
    }

    private func sendFrame(type: UInt8, connId: UInt32, payload: Data? = nil) {
        guard let out = activeChannel?.outputStream else { return }
        var hdr = Data(capacity: 9 + (payload?.count ?? 0))
        hdr.append(type)
        var cidBE = connId.bigEndian
        var lenBE = UInt32(payload?.count ?? 0).bigEndian
        withUnsafeBytes(of: &cidBE) { hdr.append(contentsOf: $0) }
        withUnsafeBytes(of: &lenBE) { hdr.append(contentsOf: $0) }
        if let p = payload { hdr.append(p) }
        hdr.withUnsafeBytes { raw in
            guard let ptr = raw.bindMemory(to: UInt8.self).baseAddress else { return }
            var sent = 0
            while sent < hdr.count {
                let n = out.write(ptr.advanced(by: sent), maxLength: hdr.count - sent)
                if n <= 0 { break }
                sent += n
            }
        }
    }

    private func startLocalLoopbackProxy() {
        do {
            let params = NWParameters.tcp
            params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: .any)
            let listener = try NWListener(using: params)
            self.loopbackListener = listener
            listener.stateUpdateHandler = { [weak self] state in
                guard let self else { return }
                if case .ready = state, let port = listener.port {
                    self.localPort = port.rawValue
                    let cb = self.pendingConnectCompletion
                    self.pendingConnectCompletion = nil
                    cb?(self.statusDict())
                }
            }
            listener.newConnectionHandler = { [weak self] conn in
                guard let self else { return }
                let cid = self.nextConnId
                self.nextConnId &+= 1
                self.localStreams[cid] = conn
                conn.start(queue: self.queue)
                self.sendFrame(type: Self.frameOpen, connId: cid)
                self.pumpLocalToBt(connId: cid, conn: conn)
            }
            listener.start(queue: queue)
        } catch {
            lastError = error.localizedDescription
            let cb = pendingConnectCompletion
            pendingConnectCompletion = nil
            cb?(statusDict())
        }
    }

    private func pumpLocalToBt(connId: UInt32, conn: NWConnection) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 16384) { [weak self] data, _, isComplete, err in
            guard let self else { return }
            if let d = data, !d.isEmpty {
                self.sendFrame(type: Self.frameData, connId: connId, payload: d)
            }
            if err != nil {
                self.localStreams.removeValue(forKey: connId)?.cancel()
                self.sendFrame(type: Self.frameClose, connId: connId)
            } else if isComplete {
                // Local HTTP client half-closed its write side after sending the request;
                // send FRAME_HALF_CLOSE and keep the socket open to receive the HTTP/SSE response
                // until the server sends FRAME_CLOSE.
                if self.localStreams[connId] != nil {
                    self.sendFrame(type: Self.frameHalfClose, connId: connId)
                }
            } else {
                self.pumpLocalToBt(connId: connId, conn: conn)
            }
        }
    }

    private func processRxBuffer() {
        while rxBuffer.count >= 9 {
            let type = rxBuffer[0]
            let cid = rxBuffer.subdata(in: 1..<5).withUnsafeBytes { $0.load(as: UInt32.self).bigEndian }
            let len = Int(rxBuffer.subdata(in: 5..<9).withUnsafeBytes { $0.load(as: UInt32.self).bigEndian })
            if len < 0 || len > Self.maxFrameLen {
                disconnectInternal()
                return
            }
            guard rxBuffer.count >= 9 + len else { break }
            let payload = len > 0 ? rxBuffer.subdata(in: 9..<(9 + len)) : Data()
            rxBuffer.removeFirst(9 + len)

            switch type {
            case Self.frameData:
                localStreams[cid]?.send(content: payload, completion: .idempotent)
            case Self.frameClose:
                if let conn = localStreams.removeValue(forKey: cid) {
                    conn.send(content: nil, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { _ in
                        conn.cancel()
                    })
                }
            case Self.framePing:
                sendFrame(type: Self.framePong, connId: cid)
            default:
                break
            }
        }
    }
}

extension TarkhPeerBridge: CBCentralManagerDelegate, CBPeripheralDelegate, StreamDelegate {
    public func centralManagerDidUpdateState(_ central: CBCentralManager) {}

    public func centralManager(
        _ central: CBCentralManager,
        didDiscover peripheral: CBPeripheral,
        advertisementData: [String: Any],
        rssi RSSI: NSNumber
    ) {
        let name = (advertisementData[CBAdvertisementDataLocalNameKey] as? String)
            ?? peripheral.name
            ?? peripheral.identifier.uuidString
        discoveredPeripherals[peripheral.identifier.uuidString] = (peripheral, name, RSSI.intValue)
    }

    public func centralManager(_ central: CBCentralManager, didConnect peripheral: CBPeripheral) {
        peripheral.discoverServices([Self.bleServiceUUID])
    }

    public func centralManager(_ central: CBCentralManager, didFailToConnect peripheral: CBPeripheral, error: Error?) {
        lastError = error?.localizedDescription ?? "BLE connection failed."
        let cb = pendingConnectCompletion
        pendingConnectCompletion = nil
        cb?(statusDict())
    }

    public func peripheral(_ peripheral: CBPeripheral, didDiscoverServices error: Error?) {
        guard error == nil, let svc = peripheral.services?.first(where: { $0.uuid == Self.bleServiceUUID }) else {
            lastError = "Tarkh BLE L2CAP service not found."
            let cb = pendingConnectCompletion
            pendingConnectCompletion = nil
            cb?(statusDict())
            return
        }
        peripheral.discoverCharacteristics([Self.blePsmCharUUID], for: svc)
    }

    public func peripheral(_ peripheral: CBPeripheral, didDiscoverCharacteristicsFor service: CBService, error: Error?) {
        guard error == nil,
              let ch = service.characteristics?.first(where: { $0.uuid == Self.blePsmCharUUID }) else {
            lastError = "Tarkh BLE PSM characteristic missing."
            let cb = pendingConnectCompletion
            pendingConnectCompletion = nil
            cb?(statusDict())
            return
        }
        peripheral.readValue(for: ch)
    }

    public func peripheral(_ peripheral: CBPeripheral, didUpdateValueFor characteristic: CBCharacteristic, error: Error?) {
        guard error == nil, let data = characteristic.value, data.count >= 2 else {
            lastError = "Invalid BLE L2CAP PSM."
            let cb = pendingConnectCompletion
            pendingConnectCompletion = nil
            cb?(statusDict())
            return
        }
        let psm = UInt16(data[0]) | (UInt16(data[1]) << 8)
        peripheral.openL2CAPChannel(CBL2CAPPSM(psm))
    }

    public func peripheral(_ peripheral: CBPeripheral, didOpen channel: CBL2CAPChannel?, error: Error?) {
        guard error == nil, let ch = channel else {
            lastError = error?.localizedDescription ?? "Failed to open BLE L2CAP channel."
            let cb = pendingConnectCompletion
            pendingConnectCompletion = nil
            cb?(statusDict())
            return
        }
        activeChannel = ch
        ch.inputStream.delegate = self
        ch.inputStream.schedule(in: .main, forMode: .default)
        ch.outputStream.schedule(in: .main, forMode: .default)
        ch.inputStream.open()
        ch.outputStream.open()
        startLocalLoopbackProxy()
    }

    public func stream(_ aStream: Stream, handle eventCode: Stream.Event) {
        guard eventCode == .hasBytesAvailable, let inp = aStream as? InputStream else { return }
        var buf = [UInt8](repeating: 0, count: 16384)
        let n = inp.read(&buf, maxLength: buf.count)
        if n > 0 {
            queue.async {
                self.rxBuffer.append(buf, count: n)
                self.processRxBuffer()
            }
        }
    }
}
