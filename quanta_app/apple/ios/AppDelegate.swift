// AppDelegate.swift — Reference FlutterAppDelegate for iOS / iPadOS builds of Tarkh.
// Wires TarkhPeerBridge and strictly anonymous hardware/thermal telemetry onto the
// `dev.quanta/native_engine` MethodChannel used by `quanta_app/lib/data/services/native_engine.dart`:
//   - Bonjour `_tarkh._tcp.` Wi-Fi/Hotspot discovery of Android/iOS Tarkh servers
//   - CoreBluetooth BLE L2CAP CoC client (`CBL2CAPChannel`, zero MFi!) to Android phones
//   - Anonymous `memory` / `getMemoryInfo` hardware + thermal + battery snapshot for `tarkh-bench-report-v2`

import Darwin
import Flutter
import UIKit

@main
@objc class AppDelegate: FlutterAppDelegate {
    private let peerBridge = TarkhPeerBridge()
    private var voiceInput: TarkhVoiceInput?
    private var voiceOutput: TarkhVoiceOutput?
    private var liveCamera: TarkhLiveCamera?

    /// Strictly anonymous hardware identifier from `utsname.machine` (e.g. `"iPhone16,2"`).
    /// NEVER reads `UIDevice.current.name` (user-assigned device names are private PII).
    private func anonymousHardwareModel() -> String {
        var systemInfo = utsname()
        uname(&systemInfo)
        let mirror = Mirror(reflecting: systemInfo.machine)
        let identifier = mirror.children.reduce(into: "") { acc, element in
            guard let value = element.value as? Int8, value != 0 else { return }
            acc.append(Character(UnicodeScalar(UInt8(value))))
        }.trimmingCharacters(in: .whitespacesAndNewlines)
        return identifier.isEmpty ? "iOS" : identifier
    }

    private func availableMemoryBytes(totalBytes: Int64) -> Int64 {
        typealias ProcAvailFn = @convention(c) () -> Int
        if let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "os_proc_available_memory") {
            let fn = unsafeBitCast(sym, to: ProcAvailFn.self)
            let bytes = Int64(fn())
            if bytes > 0 {
                return bytes
            }
        }
        return totalBytes / 2
    }

    private func buildMemorySnapshot() -> [String: Any] {
        let processInfo = ProcessInfo.processInfo
        let totalBytes = Int64(processInfo.physicalMemory)
        let availBytes = availableMemoryBytes(totalBytes: totalBytes)

        let thermalStatus: Int
        switch processInfo.thermalState {
        case .nominal:
            thermalStatus = 0
        case .fair:
            thermalStatus = 1
        case .serious:
            thermalStatus = 2
        case .critical:
            thermalStatus = 4
        @unknown default:
            thermalStatus = 0
        }

        let device = UIDevice.current
        if !device.isBatteryMonitoringEnabled {
            device.isBatteryMonitoringEnabled = true
        }
        let level = device.batteryLevel
        let batteryPct: Int? = level >= 0.0 ? min(100, max(0, Int((level * 100.0).rounded()))) : nil
        let batteryState = device.batteryState
        let isCharging: Bool? = (batteryState == .unknown)
            ? nil
            : (batteryState == .charging || batteryState == .full)

        var snapshot: [String: Any] = [
            "available": availBytes,
            "total": totalBytes,
            "loaded": false,
            "optimized": true,
            "cacheBytes": 0,
            "cacheLimit": 0,
            "thermalStatus": thermalStatus,
            "ignoringBatteryOptimizations": true,
            "quantaCoreIsa": "arm64",
            "swapUsed": 0,
            "vkLockedMib": 0,
            "deviceManufacturer": "Apple",
            "deviceModel": anonymousHardwareModel(),
            "osVersion": "iOS \(device.systemVersion)",
            "cpuCores": max(1, processInfo.processorCount),
        ]
        if let batteryPct {
            snapshot["batteryPct"] = batteryPct
        }
        if let isCharging {
            snapshot["isCharging"] = isCharging
        }
        return snapshot
    }

    override func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
    ) -> Bool {
        GeneratedPluginRegistrant.register(with: self)

        if let controller = window?.rootViewController as? FlutterViewController {
            let messenger = controller.binaryMessenger
            self.voiceInput = TarkhVoiceInput(messenger: messenger)
            self.voiceOutput = TarkhVoiceOutput(messenger: messenger)
            self.liveCamera = TarkhLiveCamera(
                messenger: messenger,
                textureRegistry: self.registrar(forPlugin: "TarkhLiveCamera")?.textures()
            )

            let channel = FlutterMethodChannel(
                name: "dev.quanta/native_engine",
                binaryMessenger: messenger
            )
            channel.setMethodCallHandler { [weak self] call, result in
                guard let self else {
                    result(FlutterMethodNotImplemented)
                    return
                }
                let args = call.arguments as? [String: Any] ?? [:]
                switch call.method {
                case "available":
                    result(false)
                case "memory", "getMemoryInfo":
                    result(self.buildMemorySnapshot())
                case "openUrl":
                    let raw = (args["url"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                    if (raw.hasPrefix("https://") || raw.hasPrefix("http://")),
                       let url = URL(string: raw) {
                        DispatchQueue.main.async {
                            UIApplication.shared.open(url, options: [:]) { opened in
                                result(opened)
                            }
                        }
                    } else {
                        result(false)
                    }
                case "discoverWifiPeers":
                    let ms = (args["durationMs"] as? Int) ?? 2400
                    self.peerBridge.discoverWifiPeers(durationMs: ms) { peers in
                        DispatchQueue.main.async { result(peers) }
                    }
                case "listBluetoothPeers":
                    let ms = (args["scanBleMs"] as? Int) ?? 1800
                    self.peerBridge.listBluetoothPeers(scanMs: ms) { listing in
                        DispatchQueue.main.async { result(listing) }
                    }
                case "connectBluetoothPeer":
                    guard let address = args["address"] as? String else {
                        result(FlutterError(code: "bad_args", message: "Missing address", details: nil))
                        return
                    }
                    self.peerBridge.connectBluetoothPeer(address: address) { status in
                        DispatchQueue.main.async { result(status) }
                    }
                case "disconnectPeerTunnel":
                    result(self.peerBridge.disconnect())
                case "peerTunnelStatus":
                    result(self.peerBridge.status())
                default:
                    result(FlutterMethodNotImplemented)
                }
            }
        }

        return super.application(application, didFinishLaunchingWithOptions: launchOptions)
    }
}
