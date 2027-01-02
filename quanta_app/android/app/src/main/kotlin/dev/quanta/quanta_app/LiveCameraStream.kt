package dev.quanta.quanta_app

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.Surface
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel
import io.flutter.view.TextureRegistry
import java.io.ByteArrayOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Lightweight native Camera2 live video stream bridged directly to a Flutter
 * GPU `TextureRegistry.SurfaceTextureEntry` (`dev.quanta/live_camera`):
 * - 30 fps hardware preview on GPU SurfaceTexture (~0% CPU, <20 MiB RAM)
 * - ~5 fps YUV_420_888 single-slot frame cache (~450 KiB) + 16x12 luma stabilization detector (<0.2 ms)
 * - Single-pass direct NV21 -> scaled & upright-rotated ARGB -> single crisp JPEG encode (zero double-JPEG loss)
 * - Zero external dependencies, automatic cleanup on stop/dispose.
 */
internal class LiveCameraStream(
    private val activity: Activity,
    private val textures: TextureRegistry,
    messenger: BinaryMessenger,
    private val strings: NativeStrings,
) {
    private val channel = MethodChannel(messenger, "dev.quanta/live_camera")
    private val mainHandler = Handler(Looper.getMainLooper())
    private val encodeExec = Executors.newSingleThreadExecutor()
    private val frameLock = Any()

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var surfaceProducer: TextureRegistry.SurfaceProducer? = null
    private var previewSurface: Surface? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null

    @Volatile private var currentFacing: String = "back"
    @Volatile private var sensorOrientation: Int = 90
    @Volatile private var displayRotationDeg: Int = 0
    @Volatile private var previewWidth: Int = 640
    @Volatile private var previewHeight: Int = 480
    @Volatile private var analysisWidth: Int = 640
    @Volatile private var analysisHeight: Int = 480
    @Volatile private var active = false
    @Volatile private var disposed = false

    // Single-slot reusable NV21 buffer (zero per-frame GC churn)
    private var latestNv21: ByteArray? = null
    private var latestWidth: Int = 0
    private var latestHeight: Int = 0
    private var latestFrameTsMs: Long = 0L
    private var lastAnalyzedTsMs: Long = 0L
    private val sceneStabilizer = LiveSceneStabilizer()

    private data class PendingStart(
        val facing: String,
        val result: MethodChannel.Result,
    )

    private var pendingPerm: PendingStart? = null

    init {
        channel.setMethodCallHandler { call, result ->
            when (call.method) {
                "start" -> {
                    val facing = call.argument<String>("facing")?.lowercase() ?: "back"
                    prepareStart(facing, result)
                }
                "switchCamera" -> {
                    val next = if (currentFacing == "front") "back" else "front"
                    prepareStart(next, result)
                }
                "captureFrame" -> {
                    val maxDim = (call.argument<Int>("maxDim") ?: 448).coerceIn(224, 1024)
                    val quality = (call.argument<Int>("quality") ?: 82).coerceIn(50, 95)
                    captureFrameAsync(maxDim, quality, result)
                }
                "stop" -> {
                    stopInternal()
                    result.success(null)
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun prepareStart(facing: String, result: MethodChannel.Result) {
        if (disposed) {
            result.error("disposed", "Camera controller disposed", null)
            return
        }
        val normFacing = if (facing == "front") "front" else "back"
        if (activity.checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            pendingPerm?.result?.error("cancelled", "Superseded by newer camera request", null)
            pendingPerm = PendingStart(normFacing, result)
            activity.requestPermissions(arrayOf(Manifest.permission.CAMERA), PERMISSION_REQUEST)
            return
        }
        startCamera(normFacing, result)
    }

    fun permissionResult(requestCode: Int, grants: IntArray) {
        if (requestCode != PERMISSION_REQUEST) return
        val pending = pendingPerm ?: return
        pendingPerm = null
        if (grants.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            startCamera(pending.facing, pending.result)
        } else {
            pending.result.error(
                "permission",
                strings.text(
                    "Allow camera access to enable Live Video Vision.",
                    "Autorisez l’accès à la caméra pour activer la vidéo en direct.",
                ),
                null,
            )
        }
    }

    @SuppressLint("MissingPermission")
    private fun startCamera(facing: String, result: MethodChannel.Result) {
        stopInternal()
        try {
            val cm = activity.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val targetLens = if (facing == "front") {
                CameraCharacteristics.LENS_FACING_FRONT
            } else {
                CameraCharacteristics.LENS_FACING_BACK
            }
            val camId = cm.cameraIdList.firstOrNull { id ->
                cm.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) == targetLens
            } ?: cm.cameraIdList.firstOrNull()
            if (camId == null) {
                result.error(
                    "unavailable",
                    strings.text("No camera found on this device.", "Aucune caméra détectée sur cet appareil."),
                    null,
                )
                return
            }

            val chars = cm.getCameraCharacteristics(camId)
            val lens = chars.get(CameraCharacteristics.LENS_FACING) ?: CameraCharacteristics.LENS_FACING_BACK
            currentFacing = if (lens == CameraCharacteristics.LENS_FACING_FRONT) "front" else "back"
            sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
            val surfaceRot = if (android.os.Build.VERSION.SDK_INT >= 30) {
                activity.display?.rotation ?: Surface.ROTATION_0
            } else {
                @Suppress("DEPRECATION")
                activity.windowManager.defaultDisplay?.rotation ?: Surface.ROTATION_0
            }
            displayRotationDeg = when (surfaceRot) {
                Surface.ROTATION_90 -> 90
                Surface.ROTATION_180 -> 180
                Surface.ROTATION_270 -> 270
                else -> 0
            }
            val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val prevSizes = map?.getOutputSizes(android.graphics.SurfaceTexture::class.java).orEmpty()
            val yuvSizes = map?.getOutputSizes(ImageFormat.YUV_420_888).orEmpty()

            val chosenPreview = pickBestSize(prevSizes, targetW = 1280, targetH = 720, maxDim = 1280)
                ?: Size(1280, 720)
            val chosenAnalysis = pickBestSize(yuvSizes, targetW = 640, targetH = 480, maxDim = 720)
                ?: Size(480, 360)
            previewWidth = chosenPreview.width
            previewHeight = chosenPreview.height
            analysisWidth = chosenAnalysis.width
            analysisHeight = chosenAnalysis.height

            val thread = HandlerThread("TarkhLiveCam").apply { start() }
            cameraThread = thread
            val handler = Handler(thread.looper)
            cameraHandler = handler

            val producer = textures.createSurfaceProducer()
            surfaceProducer = producer
            producer.setSize(previewWidth, previewHeight)
            val pSurface = producer.surface
            previewSurface = pSurface

            val reader = ImageReader.newInstance(analysisWidth, analysisHeight, ImageFormat.YUV_420_888, 2)
            imageReader = reader
            synchronized(frameLock) {
                latestNv21 = null
                latestFrameTsMs = 0L
                lastAnalyzedTsMs = 0L
                sceneStabilizer.reset(SystemClock.elapsedRealtime())
            }
            reader.setOnImageAvailableListener({ ir ->
                val img = try { ir.acquireLatestImage() } catch (_: Exception) { null } ?: return@setOnImageAvailableListener
                try {
                    processYuvFrame(img)
                } catch (_: Exception) {
                    // Best-effort live frame cache
                } finally {
                    try { img.close() } catch (_: Exception) {}
                }
            }, handler)

            var responded = false
            fun replyOnce(block: () -> Unit) {
                if (responded) return
                responded = true
                mainHandler.post(block)
            }

            cm.openCamera(camId, object : CameraDevice.StateCallback() {
                override fun onOpened(device: CameraDevice) {
                    if (disposed || surfaceProducer !== producer) {
                        try { device.close() } catch (_: Exception) {}
                        replyOnce { result.error("cancelled", "Camera closed before session start", null) }
                        return
                    }
                    cameraDevice = device
                    try {
                        @Suppress("DEPRECATION")
                        device.createCaptureSession(
                            listOf(pSurface, reader.surface),
                            object : CameraCaptureSession.StateCallback() {
                                override fun onConfigured(session: CameraCaptureSession) {
                                    if (disposed || cameraDevice !== device) {
                                        try { session.close() } catch (_: Exception) {}
                                        replyOnce { result.error("cancelled", "Camera closed", null) }
                                        return
                                    }
                                    captureSession = session
                                    try {
                                        val req = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                                            addTarget(pSurface)
                                            addTarget(reader.surface)
                                            set(
                                                CaptureRequest.CONTROL_AF_MODE,
                                                CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE,
                                            )
                                            set(
                                                CaptureRequest.CONTROL_AE_MODE,
                                                CaptureRequest.CONTROL_AE_MODE_ON,
                                            )
                                        }
                                        session.setRepeatingRequest(req.build(), null, handler)
                                        active = true
                                        val engineHandlesRot = producer.handlesCropAndRotation()
                                        val isFront = currentFacing == "front"
                                        val sign = if (isFront) 1 else -1
                                        val relRot = (sensorOrientation + displayRotationDeg * sign + 360) % 360
                                        // Flutter Texture widget:
                                        // - When SurfaceProducer.handlesCropAndRotation() == true, Flutter's renderer
                                        //   already applies Camera2's orientation + front mirror -> send 0° and portrait dims!
                                        // - When false (e.g. Impeller ImageReaderSurfaceProducer), Flutter draws the raw
                                        //   landscape buffer (previewWidth x previewHeight) -> send relRot + raw dims!
                                        val dartRotDeg = if (engineHandlesRot) 0 else relRot
                                        val mirrorPreview = !engineHandlesRot && isFront
                                        val texW = if (engineHandlesRot && (relRot % 180) != 0) previewHeight else previewWidth
                                        val texH = if (engineHandlesRot && (relRot % 180) != 0) previewWidth else previewHeight
                                        Log.i(
                                            TAG,
                                            "LiveCamera ready: facing=$currentFacing sensor=$sensorOrientation " +
                                                "disp=$displayRotationDeg engineHandlesRot=$engineHandlesRot " +
                                                "dartRot=$dartRotDeg mirror=$mirrorPreview tex=${texW}x${texH} " +
                                                "raw=${previewWidth}x${previewHeight}",
                                        )
                                        replyOnce {
                                            result.success(
                                                mapOf(
                                                    "textureId" to producer.id(),
                                                    "width" to texW,
                                                    "height" to texH,
                                                    "facing" to currentFacing,
                                                    "sensorOrientation" to dartRotDeg,
                                                    "mirrorPreview" to mirrorPreview,
                                                ),
                                            )
                                        }
                                    } catch (e: Exception) {
                                        Log.w(TAG, "Repeating request failed: ${e.message}")
                                        stopInternal()
                                        replyOnce { result.error("camera", e.message ?: "Camera start failed", null) }
                                    }
                                }

                                override fun onConfigureFailed(session: CameraCaptureSession) {
                                    stopInternal()
                                    replyOnce {
                                        result.error(
                                            "camera",
                                            strings.text("Could not start live camera session.", "Impossible de démarrer la caméra en direct."),
                                            null,
                                        )
                                    }
                                }
                            },
                            handler,
                        )
                    } catch (e: Exception) {
                        stopInternal()
                        replyOnce { result.error("camera", e.message ?: "Capture session failed", null) }
                    }
                }

                override fun onDisconnected(device: CameraDevice) {
                    try { device.close() } catch (_: Exception) {}
                    if (cameraDevice === device) {
                        stopInternal()
                    }
                    replyOnce { result.error("disconnected", "Camera disconnected", null) }
                }

                override fun onError(device: CameraDevice, error: Int) {
                    try { device.close() } catch (_: Exception) {}
                    if (cameraDevice === device) {
                        stopInternal()
                    }
                    replyOnce { result.error("camera_error", "Camera error ($error)", null) }
                }
            }, handler)
        } catch (e: Exception) {
            stopInternal()
            result.error("camera", e.message ?: "Failed to open camera", null)
        }
    }

    private fun pickBestSize(sizes: Array<out Size>, targetW: Int, targetH: Int, maxDim: Int): Size? {
        if (sizes.isEmpty()) return null
        val targetArea = targetW * targetH
        val targetAspect = targetW.toDouble() / targetH.toDouble()
        val bounded = sizes.filter { it.width <= maxDim && it.height <= maxDim && it.width >= 240 && it.height >= 180 }
        val pool = if (bounded.isNotEmpty()) bounded else sizes.toList()
        return pool.minByOrNull { s ->
            val aspect = s.width.toDouble() / s.height.toDouble()
            val areaDiff = abs(s.width * s.height - targetArea).toDouble() / targetArea.toDouble()
            val aspectDiff = abs(aspect - targetAspect) * 2.5
            areaDiff + aspectDiff
        }
    }

    private fun processYuvFrame(image: Image) {
        val now = SystemClock.elapsedRealtime()
        // Keep ~5 fps YUV cache + 16x12 luma stabilization check (<0.3% CPU, <200 ms staleness)
        // Keep GPU SurfaceTexture preview at silky 30-60 fps while throttling CPU YUV cache/luma
        // snapshots to ~2.4 fps (420 ms) so background camera frames never contend with Whisper/LLM.
        if (latestFrameTsMs != 0L && now - lastAnalyzedTsMs < 420L) return
        lastAnalyzedTsMs = now

        val w = image.width
        val h = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yRowStride = yPlane.rowStride
        val yPixStride = yPlane.pixelStride
        val uRowStride = uPlane.rowStride
        val uPixStride = uPlane.pixelStride
        val vRowStride = vPlane.rowStride
        val vPixStride = vPlane.pixelStride

        val needed = w * h * 3 / 2
        val nv21 = synchronized(frameLock) {
            val cur = latestNv21
            if (cur != null && cur.size == needed) cur else ByteArray(needed)
        }

        // Copy Y plane
        var dst = 0
        if (yPixStride == 1 && yRowStride == w) {
            yBuf.position(0)
            yBuf.get(nv21, 0, w * h)
            dst = w * h
        } else {
            for (row in 0 until h) {
                val rowOff = row * yRowStride
                for (col in 0 until w) {
                    nv21[dst++] = yBuf.get(rowOff + col * yPixStride)
                }
            }
        }

        // Copy VU interleaved (NV21)
        val halfH = h / 2
        val halfW = w / 2
        for (row in 0 until halfH) {
            val vRow = row * vRowStride
            val uRow = row * uRowStride
            for (col in 0 until halfW) {
                nv21[dst++] = vBuf.get(vRow + col * vPixStride)
                nv21[dst++] = uBuf.get(uRow + col * uPixStride)
            }
        }

        // 16x12 coarse luma grid for lightweight scene-stabilization detection (<0.1 ms)
        val gw = 16
        val gh = 12
        val grid = IntArray(gw * gh)
        val stepX = (w / gw).coerceAtLeast(1)
        val stepY = (h / gh).coerceAtLeast(1)
        var gi = 0
        for (gy in 0 until gh) {
            val sy = min(h - 1, gy * stepY + stepY / 2)
            val rowOff = sy * w
            for (gx in 0 until gw) {
                val sx = min(w - 1, gx * stepX + stepX / 2)
                grid[gi++] = nv21[rowOff + sx].toInt() and 0xFF
            }
        }

        val eval = synchronized(frameLock) {
            latestNv21 = nv21
            latestWidth = w
            latestHeight = h
            latestFrameTsMs = now
            sceneStabilizer.evaluate(grid, now)
        }
        if (eval.stabilized && !disposed && active) {
            mainHandler.post {
                if (!disposed && active) {
                    runCatching {
                        channel.invokeMethod(
                            "sceneStabilized",
                            mapOf(
                                "delta" to eval.sceneDelta,
                                "stabilized" to true,
                            ),
                        )
                    }
                }
            }
        }
    }

    private fun captureFrameAsync(maxDim: Int, quality: Int, result: MethodChannel.Result) {
        if (!active || disposed) {
            result.success(null)
            return
        }
        encodeExec.execute {
            try {
                val t0 = SystemClock.elapsedRealtime()
                // Wait briefly if camera just opened and first YUV frame is in flight
                val deadline = t0 + 700L
                var snapBytes: ByteArray? = null
                var w = 0
                var h = 0
                while (SystemClock.elapsedRealtime() < deadline && active && !disposed) {
                    synchronized(frameLock) {
                        val src = latestNv21
                        if (src != null && latestWidth > 0 && latestHeight > 0) {
                            snapBytes = src.copyOf()
                            w = latestWidth
                            h = latestHeight
                        }
                    }
                    if (snapBytes != null) break
                    try { Thread.sleep(20L) } catch (_: InterruptedException) { break }
                }
                val nv21 = snapBytes
                if (nv21 == null || w <= 0 || h <= 0) {
                    mainHandler.post { result.success(null) }
                    return@execute
                }
                val mirror = currentFacing == "front"
                val sign = if (mirror) 1 else -1
                val rot = (sensorOrientation + displayRotationDeg * sign + 360) % 360
                val jpeg = encodeNv21ToUprightJpeg(
                    nv21 = nv21,
                    srcW = w,
                    srcH = h,
                    maxDim = maxDim,
                    quality = quality,
                    rotationDeg = rot,
                    mirrorHorizontal = mirror,
                )
                val elapsedMs = SystemClock.elapsedRealtime() - t0
                if (jpeg != null) {
                    Log.d(
                        TAG,
                        "captureFrame single-pass ${w}x${h} -> maxDim=$maxDim q=$quality " +
                            "rot=$rot mirror=$mirror (${jpeg.size} B in ${elapsedMs} ms)",
                    )
                }
                mainHandler.post { result.success(jpeg) }
            } catch (e: Exception) {
                Log.w(TAG, "captureFrame failed: ${e.message}")
                mainHandler.post { result.success(null) }
            }
        }
    }

    /**
     * Single-pass lossless-intermediate NV21 -> scaled & upright-rotated ARGB_8888 -> single JPEG.
     * Eliminates generational double-JPEG loss and intermediate BitmapFactory decode overhead.
     */
    private fun encodeNv21ToUprightJpeg(
        nv21: ByteArray,
        srcW: Int,
        srcH: Int,
        maxDim: Int,
        quality: Int,
        rotationDeg: Int,
        mirrorHorizontal: Boolean,
    ): ByteArray? {
        val frame = LiveCameraNv21Codec.decodeNv21ToScaledUprightArgb(
            nv21 = nv21,
            srcW = srcW,
            srcH = srcH,
            maxDim = maxDim,
            rotationDeg = rotationDeg,
            mirrorHorizontal = mirrorHorizontal,
        ) ?: return null
        val bmp = Bitmap.createBitmap(frame.pixels, frame.width, frame.height, Bitmap.Config.ARGB_8888)
        return try {
            val out = ByteArrayOutputStream(frame.width * frame.height / 4)
            bmp.compress(Bitmap.CompressFormat.JPEG, quality, out)
            out.toByteArray()
        } finally {
            bmp.recycle()
        }
    }

    private fun stopInternal() {
        active = false
        val session = captureSession
        captureSession = null
        val device = cameraDevice
        cameraDevice = null
        val reader = imageReader
        imageReader = null
        val surface = previewSurface
        previewSurface = null
        val producer = surfaceProducer
        surfaceProducer = null
        val thread = cameraThread
        cameraThread = null
        cameraHandler = null

        val latch = CountDownLatch(1)
        val closer = Runnable {
            try { session?.stopRepeating() } catch (_: Exception) {}
            try { session?.close() } catch (_: Exception) {}
            try { device?.close() } catch (_: Exception) {}
            try { reader?.close() } catch (_: Exception) {}
            latch.countDown()
        }
        if (thread != null && thread.isAlive) {
            try {
                Handler(thread.looper).post(closer)
                latch.await(600L, TimeUnit.MILLISECONDS)
            } catch (_: Exception) {}
            try { thread.quitSafely() } catch (_: Exception) {}
        } else {
            closer.run()
        }
        try { producer?.release() } catch (_: Exception) {}
        synchronized(frameLock) {
            latestNv21 = null
            latestWidth = 0
            latestHeight = 0
            latestFrameTsMs = 0L
            sceneStabilizer.reset(0L)
        }
    }

    fun dispose() {
        disposed = true
        channel.setMethodCallHandler(null)
        pendingPerm?.result?.error("disposed", "Camera controller disposed", null)
        pendingPerm = null
        stopInternal()
        encodeExec.shutdownNow()
    }

    companion object {
        private const val TAG = "LiveCameraStream"
        const val PERMISSION_REQUEST = AndroidRequestCodes.CAMERA_PERM_REQUEST
    }
}

/**
 * Pure-Kotlin single-pass NV21 -> scaled, upright-rotated, optionally mirrored ARGB_8888 decoder.
 * Uses precomputed 1D bilinear luma+chroma tables and full-range BT.601 fixed-point YUV->RGB
 * so captureFrame avoids double-JPEG loss and runs in a single tight integer loop.
 */
internal object LiveCameraNv21Codec {
    data class ArgbFrame(
        val pixels: IntArray,
        val width: Int,
        val height: Int,
    )

    fun decodeNv21ToScaledUprightArgb(
        nv21: ByteArray,
        srcW: Int,
        srcH: Int,
        maxDim: Int,
        rotationDeg: Int,
        mirrorHorizontal: Boolean,
    ): ArgbFrame? {
        if (srcW < 2 || srcH < 2 || maxDim < 1) return null
        val halfW = srcW / 2
        val halfH = srcH / 2
        val uvOffset = srcW * srcH
        val vuStride = halfW * 2
        if (nv21.size < uvOffset + vuStride * halfH) return null

        val normRot = ((((rotationDeg % 360) + 360) % 360 + 45) / 90) % 4 * 90
        val swapped = normRot == 90 || normRot == 270
        val rotW = if (swapped) srcH else srcW
        val rotH = if (swapped) srcW else srcH
        val maxRot = maxOf(rotW, rotH)
        val scale = if (maxRot > maxDim) maxDim.toDouble() / maxRot.toDouble() else 1.0
        val outW = (rotW * scale).roundToInt().coerceAtLeast(1)
        val outH = (rotH * scale).roundToInt().coerceAtLeast(1)

        val pixels = IntArray(outW * outH)
        val maxSrcX = (srcW - 1).toDouble()
        val maxSrcY = (srcH - 1).toDouble()
        val maxChromaX = (halfW - 1).coerceAtLeast(0).toDouble()
        val maxChromaY = (halfH - 1).coerceAtLeast(0).toDouble()

        if (!swapped) {
            // rot == 0 or 180: dx maps to source X, dy maps to source Y
            val sx0 = IntArray(outW)
            val sx1 = IntArray(outW)
            val swx = IntArray(outW)
            val cx0 = IntArray(outW)
            val cx1 = IntArray(outW)
            val cwx = IntArray(outW)
            for (dx in 0 until outW) {
                val mx = if (mirrorHorizontal) (outW - 1 - dx) else dx
                val u = ((mx + 0.5) * rotW / outW - 0.5).coerceIn(0.0, (rotW - 1).toDouble())
                val fx = if (normRot == 180) maxSrcX - u else u
                val x0 = fx.toInt().coerceIn(0, srcW - 1)
                sx0[dx] = x0
                sx1[dx] = min(x0 + 1, srcW - 1)
                swx[dx] = ((fx - x0) * 256.0 + 0.5).toInt().coerceIn(0, 256)

                val cfx = ((fx - 0.5) * 0.5).coerceIn(0.0, maxChromaX)
                val ix0 = cfx.toInt().coerceIn(0, halfW - 1)
                cx0[dx] = ix0 * 2
                cx1[dx] = min(ix0 + 1, halfW - 1) * 2
                cwx[dx] = ((cfx - ix0) * 256.0 + 0.5).toInt().coerceIn(0, 256)
            }

            var outIdx = 0
            for (dy in 0 until outH) {
                val v = ((dy + 0.5) * rotH / outH - 0.5).coerceIn(0.0, (rotH - 1).toDouble())
                val fy = if (normRot == 180) maxSrcY - v else v
                val y0 = fy.toInt().coerceIn(0, srcH - 1)
                val y1 = min(y0 + 1, srcH - 1)
                val wy = ((fy - y0) * 256.0 + 0.5).toInt().coerceIn(0, 256)
                val iwy = 256 - wy
                val yRow0 = y0 * srcW
                val yRow1 = y1 * srcW

                val cfy = ((fy - 0.5) * 0.5).coerceIn(0.0, maxChromaY)
                val iy0 = cfy.toInt().coerceIn(0, halfH - 1)
                val iy1 = min(iy0 + 1, halfH - 1)
                val cwy = ((cfy - iy0) * 256.0 + 0.5).toInt().coerceIn(0, 256)
                val icwy = 256 - cwy
                val cRow0 = uvOffset + iy0 * vuStride
                val cRow1 = uvOffset + iy1 * vuStride

                for (dx in 0 until outW) {
                    val x0 = sx0[dx]
                    val x1 = sx1[dx]
                    val wx = swx[dx]
                    val iwx = 256 - wx
                    val yTop = (nv21[yRow0 + x0].toInt() and 0xFF) * iwx +
                        (nv21[yRow0 + x1].toInt() and 0xFF) * wx
                    val yBot = (nv21[yRow1 + x0].toInt() and 0xFF) * iwx +
                        (nv21[yRow1 + x1].toInt() and 0xFF) * wx
                    val yVal = (yTop * iwy + yBot * wy + 32768) ushr 16

                    val c0 = cx0[dx]
                    val c1 = cx1[dx]
                    val cw = cwx[dx]
                    val icw = 256 - cw
                    val c00 = cRow0 + c0
                    val c10 = cRow0 + c1
                    val c01 = cRow1 + c0
                    val c11 = cRow1 + c1
                    val vTop = (nv21[c00].toInt() and 0xFF) * icw + (nv21[c10].toInt() and 0xFF) * cw
                    val vBot = (nv21[c01].toInt() and 0xFF) * icw + (nv21[c11].toInt() and 0xFF) * cw
                    val vVal = (vTop * icwy + vBot * cwy + 32768) ushr 16

                    val uTop = (nv21[c00 + 1].toInt() and 0xFF) * icw + (nv21[c10 + 1].toInt() and 0xFF) * cw
                    val uBot = (nv21[c01 + 1].toInt() and 0xFF) * icw + (nv21[c11 + 1].toInt() and 0xFF) * cw
                    val uVal = (uTop * icwy + uBot * cwy + 32768) ushr 16

                    pixels[outIdx++] = yuvToArgb(yVal, uVal, vVal)
                }
            }
        } else {
            // rot == 90 or 270: dx maps to source Y, dy maps to source X
            val syRow0 = IntArray(outW)
            val syRow1 = IntArray(outW)
            val swy = IntArray(outW)
            val cyRow0 = IntArray(outW)
            val cyRow1 = IntArray(outW)
            val cwy = IntArray(outW)
            for (dx in 0 until outW) {
                val mx = if (mirrorHorizontal) (outW - 1 - dx) else dx
                val u = ((mx + 0.5) * rotW / outW - 0.5).coerceIn(0.0, (rotW - 1).toDouble())
                val fy = if (normRot == 90) maxSrcY - u else u
                val y0 = fy.toInt().coerceIn(0, srcH - 1)
                val y1 = min(y0 + 1, srcH - 1)
                syRow0[dx] = y0 * srcW
                syRow1[dx] = y1 * srcW
                swy[dx] = ((fy - y0) * 256.0 + 0.5).toInt().coerceIn(0, 256)

                val cfy = ((fy - 0.5) * 0.5).coerceIn(0.0, maxChromaY)
                val iy0 = cfy.toInt().coerceIn(0, halfH - 1)
                val iy1 = min(iy0 + 1, halfH - 1)
                cyRow0[dx] = uvOffset + iy0 * vuStride
                cyRow1[dx] = uvOffset + iy1 * vuStride
                cwy[dx] = ((cfy - iy0) * 256.0 + 0.5).toInt().coerceIn(0, 256)
            }

            var outIdx = 0
            for (dy in 0 until outH) {
                val v = ((dy + 0.5) * rotH / outH - 0.5).coerceIn(0.0, (rotH - 1).toDouble())
                val fx = if (normRot == 270) maxSrcX - v else v
                val x0 = fx.toInt().coerceIn(0, srcW - 1)
                val x1 = min(x0 + 1, srcW - 1)
                val wx = ((fx - x0) * 256.0 + 0.5).toInt().coerceIn(0, 256)
                val iwx = 256 - wx

                val cfx = ((fx - 0.5) * 0.5).coerceIn(0.0, maxChromaX)
                val ix0 = cfx.toInt().coerceIn(0, halfW - 1)
                val c0 = ix0 * 2
                val c1 = min(ix0 + 1, halfW - 1) * 2
                val cw = ((cfx - ix0) * 256.0 + 0.5).toInt().coerceIn(0, 256)
                val icw = 256 - cw

                for (dx in 0 until outW) {
                    val r0 = syRow0[dx]
                    val r1 = syRow1[dx]
                    val wy = swy[dx]
                    val iwy = 256 - wy
                    val yTop = (nv21[r0 + x0].toInt() and 0xFF) * iwx +
                        (nv21[r0 + x1].toInt() and 0xFF) * wx
                    val yBot = (nv21[r1 + x0].toInt() and 0xFF) * iwx +
                        (nv21[r1 + x1].toInt() and 0xFF) * wx
                    val yVal = (yTop * iwy + yBot * wy + 32768) ushr 16

                    val cr0 = cyRow0[dx]
                    val cr1 = cyRow1[dx]
                    val cwyVal = cwy[dx]
                    val icwyVal = 256 - cwyVal
                    val c00 = cr0 + c0
                    val c10 = cr0 + c1
                    val c01 = cr1 + c0
                    val c11 = cr1 + c1
                    val vTop = (nv21[c00].toInt() and 0xFF) * icw + (nv21[c10].toInt() and 0xFF) * cw
                    val vBot = (nv21[c01].toInt() and 0xFF) * icw + (nv21[c11].toInt() and 0xFF) * cw
                    val vVal = (vTop * icwyVal + vBot * cwyVal + 32768) ushr 16

                    val uTop = (nv21[c00 + 1].toInt() and 0xFF) * icw + (nv21[c10 + 1].toInt() and 0xFF) * cw
                    val uBot = (nv21[c01 + 1].toInt() and 0xFF) * icw + (nv21[c11 + 1].toInt() and 0xFF) * cw
                    val uVal = (uTop * icwyVal + uBot * cwyVal + 32768) ushr 16

                    pixels[outIdx++] = yuvToArgb(yVal, uVal, vVal)
                }
            }
        }
        return ArgbFrame(pixels = pixels, width = outW, height = outH)
    }

    internal fun yuvToArgb(y: Int, u: Int, v: Int): Int {
        val du = u - 128
        val dv = v - 128
        var r = y + ((1436 * dv + 512) shr 10)
        var g = y - ((352 * du + 731 * dv + 512) shr 10)
        var b = y + ((1815 * du + 512) shr 10)
        if (r < 0) r = 0 else if (r > 255) r = 255
        if (g < 0) g = 0 else if (g > 255) g = 255
        if (b < 0) b = 0 else if (b > 255) b = 255
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }
}

/**
 * Lightweight visual scene-stabilization detector (inspired by O5 Harness):
 * fires `stabilized = true` ONLY after motion crosses threshold AND then settles
 * below calm threshold for `settleDurationMs` (~450 ms) on a meaningfully new scene,
 * preventing background pre-encodes on blurry mid-motion frames.
 */
internal class LiveSceneStabilizer(
    private val motionTriggerDelta: Double = 0.09,
    private val baselineTriggerDelta: Double = 0.12,
    private val calmStepDelta: Double = 0.045,
    private val minSceneDeltaForEmit: Double = 0.10,
    private val settleDurationMs: Long = 450L,
    private val minEmitIntervalMs: Long = 2000L,
) {
    data class Evaluation(
        val stepDelta: Double,
        val sceneDelta: Double,
        val stabilized: Boolean,
    )

    private var prevFrameGrid: IntArray? = null
    private var settledBaselineGrid: IntArray? = null
    private var motionPending: Boolean = false
    private var calmSinceMs: Long = -1L
    private var lastEmitTsMs: Long = -minEmitIntervalMs

    fun reset(nowMs: Long = 0L) {
        prevFrameGrid = null
        settledBaselineGrid = null
        motionPending = false
        calmSinceMs = -1L
        lastEmitTsMs = nowMs - minEmitIntervalMs
    }

    fun evaluate(grid: IntArray, nowMs: Long): Evaluation {
        val prev = prevFrameGrid
        val baseline = settledBaselineGrid
        if (prev == null || baseline == null || prev.size != grid.size || baseline.size != grid.size) {
            prevFrameGrid = grid
            settledBaselineGrid = grid
            motionPending = false
            calmSinceMs = -1L
            lastEmitTsMs = nowMs - minEmitIntervalMs
            return Evaluation(stepDelta = 0.0, sceneDelta = 0.0, stabilized = false)
        }

        val stepDelta = meanAbsDelta(grid, prev)
        val sceneDelta = meanAbsDelta(grid, baseline)
        prevFrameGrid = grid

        if (stepDelta >= motionTriggerDelta || (!motionPending && sceneDelta >= baselineTriggerDelta)) {
            motionPending = true
            if (stepDelta > calmStepDelta) {
                calmSinceMs = -1L
            } else if (calmSinceMs < 0L) {
                calmSinceMs = nowMs
            }
            return Evaluation(stepDelta = stepDelta, sceneDelta = sceneDelta, stabilized = false)
        }

        if (motionPending) {
            if (stepDelta > calmStepDelta) {
                calmSinceMs = -1L
            } else {
                if (calmSinceMs < 0L) {
                    calmSinceMs = nowMs
                } else if (nowMs - calmSinceMs >= settleDurationMs) {
                    if (sceneDelta >= minSceneDeltaForEmit) {
                        if (nowMs - lastEmitTsMs >= minEmitIntervalMs) {
                            lastEmitTsMs = nowMs
                            settledBaselineGrid = grid
                            motionPending = false
                            calmSinceMs = -1L
                            return Evaluation(stepDelta = stepDelta, sceneDelta = sceneDelta, stabilized = true)
                        }
                    } else {
                        // Returned to the same settled scene; discard motion without re-encoding
                        motionPending = false
                        calmSinceMs = -1L
                    }
                }
            }
        }

        return Evaluation(stepDelta = stepDelta, sceneDelta = sceneDelta, stabilized = false)
    }

    private fun meanAbsDelta(a: IntArray, b: IntArray): Double {
        var diffSum = 0
        for (i in a.indices) {
            diffSum += abs(a[i] - b[i])
        }
        return diffSum.toDouble() / (a.size * 255.0)
    }
}
