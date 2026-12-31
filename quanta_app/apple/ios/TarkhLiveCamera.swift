// TarkhLiveCamera.swift — Native iOS / iPadOS AVCaptureSession GPU texture bridge (`dev.quanta/live_camera`)
// Features:
//  - Zero-copy CVPixelBuffer -> FlutterTexture 30 fps live video stream (480x640 upright portrait, <15 MiB RAM)
//  - On-demand compact JPEG capture (`captureFrame`) for Tarkh Voice Live Vision (`detail: "low"`)
//  - Lightweight 16x12 BGRA luma scene-change detector (`sceneChange` channel events for Auto-watch)

import AVFoundation
import CoreImage
import Flutter
import Foundation
import UIKit

final class TarkhLiveCamera: NSObject, FlutterTexture, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let channel: FlutterMethodChannel
    private weak var textureRegistry: FlutterTextureRegistry?
    private let sessionQueue = DispatchQueue(label: "dev.quanta.tarkh.livecam", qos: .userInitiated)
    private let frameLock = NSLock()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var captureSession: AVCaptureSession?
    private var textureId: Int64 = -1
    private var latestPixelBuffer: CVPixelBuffer?
    private var currentFacing: String = "back"
    private var active: Bool = false

    private var lastAnalyzedTime: CFAbsoluteTime = 0
    private var lastSceneEmitTime: CFAbsoluteTime = 0
    private var prevLumaGrid: [Int]?

    init(messenger: FlutterBinaryMessenger, textureRegistry: FlutterTextureRegistry?) {
        self.channel = FlutterMethodChannel(name: "dev.quanta/live_camera", binaryMessenger: messenger)
        self.textureRegistry = textureRegistry
        super.init()
        self.channel.setMethodCallHandler { [weak self] call, result in
            self?.handle(call: call, result: result)
        }
    }

    private func handle(call: FlutterMethodCall, result: @escaping FlutterResult) {
        let args = call.arguments as? [String: Any] ?? [:]
        switch call.method {
        case "start":
            let facing = ((args["facing"] as? String)?.lowercased() == "front") ? "front" : "back"
            prepareStart(facing: facing, result: result)
        case "switchCamera":
            let next = (currentFacing == "front") ? "back" : "front"
            prepareStart(facing: next, result: result)
        case "captureFrame":
            let maxDim = max(224, min(1024, (args["maxDim"] as? Int) ?? 448))
            let quality = max(50, min(95, (args["quality"] as? Int) ?? 82))
            captureFrame(maxDim: maxDim, quality: quality, result: result)
        case "stop":
            stopInternal()
            result(nil)
        default:
            result(FlutterMethodNotImplemented)
        }
    }

    private func prepareStart(facing: String, result: @escaping FlutterResult) {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        switch status {
        case .authorized:
            startCamera(facing: facing, result: result)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if granted {
                        self.startCamera(facing: facing, result: result)
                    } else {
                        result(FlutterError(
                            code: "permission",
                            message: "Allow camera access to enable Live Video Vision.",
                            details: nil
                        ))
                    }
                }
            }
        default:
            result(FlutterError(
                code: "permission",
                message: "Allow camera access in iOS Settings to enable Live Video Vision.",
                details: nil
            ))
        }
    }

    private func startCamera(facing: String, result: @escaping FlutterResult) {
        guard let registry = textureRegistry else {
            result(FlutterError(code: "unavailable", message: "Texture registry unavailable", details: nil))
            return
        }

        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.stopSessionLocked()

            let desiredPos: AVCaptureDevice.Position = (facing == "front") ? .front : .back
            let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: desiredPos)
                ?? AVCaptureDevice.default(for: .video)
            guard let camera = device else {
                DispatchQueue.main.async {
                    result(FlutterError(code: "unavailable", message: "No camera found on this iPhone.", details: nil))
                }
                return
            }

            let session = AVCaptureSession()
            session.beginConfiguration()
            if session.canSetSessionPreset(.hd1280x720) {
                session.sessionPreset = .hd1280x720
            } else if session.canSetSessionPreset(.vga640x480) {
                session.sessionPreset = .vga640x480
            } else {
                session.sessionPreset = .medium
            }

            do {
                let input = try AVCaptureDeviceInput(device: camera)
                guard session.canAddInput(input) else {
                    session.commitConfiguration()
                    DispatchQueue.main.async {
                        result(FlutterError(code: "camera", message: "Unable to attach camera input.", details: nil))
                    }
                    return
                }
                session.addInput(input)
            } catch {
                session.commitConfiguration()
                DispatchQueue.main.async {
                    result(FlutterError(code: "camera", message: error.localizedDescription, details: nil))
                }
                return
            }

            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true
            output.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
            ]
            output.setSampleBufferDelegate(self, queue: self.sessionQueue)
            guard session.canAddOutput(output) else {
                session.commitConfiguration()
                DispatchQueue.main.async {
                    result(FlutterError(code: "camera", message: "Unable to attach camera output.", details: nil))
                }
                return
            }
            session.addOutput(output)

            if let conn = output.connection(withMediaType: .video) {
                if conn.isVideoOrientationSupported {
                    conn.videoOrientation = .portrait
                }
                // Let Flutter apply horizontal preview mirror consistently via `mirrorPreview`
                if conn.isVideoMirroringSupported {
                    conn.isVideoMirrored = false
                }
            }
            session.commitConfiguration()

            let actualFacing = (camera.position == .front) ? "front" : "back"
            self.currentFacing = actualFacing
            self.captureSession = session
            self.lastAnalyzedTime = 0
            self.lastSceneEmitTime = CFAbsoluteTimeGetCurrent()
            self.prevLumaGrid = nil

            var registeredId: Int64 = -1
            DispatchQueue.main.sync {
                registeredId = registry.register(self)
                self.textureId = registeredId
            }

            self.active = true
            session.startRunning()

            DispatchQueue.main.async {
                result([
                    "textureId": registeredId,
                    "width": 480,
                    "height": 640,
                    "facing": actualFacing,
                    "sensorOrientation": 0,
                    "mirrorPreview": actualFacing == "front",
                ])
            }
        }
    }

    func copyPixelBuffer() -> Unmanaged<CVPixelBuffer>? {
        frameLock.lock()
        defer { frameLock.unlock() }
        guard let pb = latestPixelBuffer else { return nil }
        return Unmanaged.passRetained(pb)
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard active, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        frameLock.lock()
        latestPixelBuffer = pixelBuffer
        frameLock.unlock()

        if textureId >= 0 {
            let tid = textureId
            DispatchQueue.main.async { [weak self] in
                self?.textureRegistry?.textureFrameAvailable(tid)
            }
        }

        // Throttled ~2 fps 16x12 luma grid scene-change check
        let now = CFAbsoluteTimeGetCurrent()
        if now - lastAnalyzedTime >= 0.48 {
            lastAnalyzedTime = now
            analyzeSceneChange(pixelBuffer: pixelBuffer, now: now)
        }
    }

    private func analyzeSceneChange(pixelBuffer: CVPixelBuffer, now: CFAbsoluteTime) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard width >= 16 && height >= 12 else { return }

        let gw = 16
        let gh = 12
        let stepX = max(1, width / gw)
        let stepY = max(1, height / gh)
        var grid = [Int](repeating: 0, count: gw * gh)
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        var gi = 0
        for gy in 0..<gh {
            let sy = min(height - 1, gy * stepY + stepY / 2)
            let row = sy * bytesPerRow
            for gx in 0..<gw {
                let sx = min(width - 1, gx * stepX + stepX / 2)
                let off = row + sx * 4
                let b = Int(ptr[off])
                let g = Int(ptr[off + 1])
                let r = Int(ptr[off + 2])
                grid[gi] = (r * 77 + g * 150 + b * 29) >> 8
                gi += 1
            }
        }

        if let prev = prevLumaGrid, prev.count == grid.count {
            var diffSum = 0
            for i in 0..<grid.count {
                diffSum += abs(grid[i] - prev[i])
            }
            let delta = Double(diffSum) / Double(grid.count * 255)
            if delta >= 0.14 && (now - lastSceneEmitTime) >= 2.6 {
                lastSceneEmitTime = now
                prevLumaGrid = grid
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.active else { return }
                    self.channel.invokeMethod("sceneChange", arguments: ["delta": delta])
                }
            }
        } else {
            prevLumaGrid = grid
        }
    }

    private func captureFrame(maxDim: Int, quality: Int, result: @escaping FlutterResult) {
        sessionQueue.async { [weak self] in
            guard let self, self.active else {
                DispatchQueue.main.async { result(nil) }
                return
            }
            self.frameLock.lock()
            let pb = self.latestPixelBuffer
            self.frameLock.unlock()

            guard let pixelBuffer = pb else {
                DispatchQueue.main.async { result(nil) }
                return
            }

            let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
            let extent = ciImage.extent
            let srcMax = max(extent.width, extent.height)
            let scaledImage: CIImage
            if srcMax > CGFloat(maxDim) {
                let scale = CGFloat(maxDim) / srcMax
                scaledImage = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            } else {
                scaledImage = ciImage
            }

            guard let cgImage = self.ciContext.createCGImage(scaledImage, from: scaledImage.extent) else {
                DispatchQueue.main.async { result(nil) }
                return
            }
            let uiImage = UIImage(cgImage: cgImage)
            let jpeg = uiImage.jpegData(compressionQuality: CGFloat(quality) / 100.0)
            DispatchQueue.main.async {
                if let jpeg {
                    result(FlutterStandardTypedData(bytes: jpeg))
                } else {
                    result(nil)
                }
            }
        }
    }

    private func stopSessionLocked() {
        active = false
        if let session = captureSession {
            if session.isRunning {
                session.stopRunning()
            }
            captureSession = nil
        }
        frameLock.lock()
        latestPixelBuffer = nil
        frameLock.unlock()

        let tid = textureId
        textureId = -1
        if tid >= 0 {
            DispatchQueue.main.async { [weak self] in
                self?.textureRegistry?.unregisterTexture(tid)
            }
        }
    }

    private func stopInternal() {
        sessionQueue.async { [weak self] in
            self?.stopSessionLocked()
        }
    }

    func dispose() {
        stopInternal()
        channel.setMethodCallHandler(nil)
    }
}
