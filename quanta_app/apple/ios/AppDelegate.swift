// AppDelegate.swift — Reference FlutterAppDelegate for iOS / iPadOS builds of Tarkh.
// Wires TarkhPeerBridge onto the exact same `dev.quanta/native_engine` MethodChannel
// used by `quanta_app/lib/data/services/native_engine.dart`, enabling:
//   - Bonjour `_tarkh._tcp.` Wi-Fi/Hotspot discovery of Android/iOS Tarkh servers
//   - CoreBluetooth BLE L2CAP CoC client (`CBL2CAPChannel`, zero MFi!) to Android phones

import Flutter
import UIKit

@main
@objc class AppDelegate: FlutterAppDelegate {
    private let peerBridge = TarkhPeerBridge()

    override func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
    ) -> Bool {
        GeneratedPluginRegistrant.register(with: self)

        if let controller = window?.rootViewController as? FlutterViewController {
            let channel = FlutterMethodChannel(
                name: "dev.quanta/native_engine",
                binaryMessenger: controller.binaryMessenger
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
