package dev.quanta.quanta_app

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : FlutterActivity() {
    private val strings = NativeStrings()
    private val worker = Executors.newSingleThreadExecutor()
    private val library by lazy { ModelLibrary(applicationContext, strings) }
    private val engine by lazy { EngineProcess(applicationContext, strings) }
    private val bridge by lazy { RemoteBridge(applicationContext, strings) }
    private val cancelled = AtomicBoolean()
    private var importResult: MethodChannel.Result? = null
    private var btPermResult: MethodChannel.Result? = null
    private lateinit var channel: MethodChannel
    private var voice: VoiceInput? = null
    private var wakeLock: PowerManager.WakeLock? = null

    private fun setKeepAwake(enabled: Boolean) {
        if (enabled) {
            val lock = wakeLock ?: applicationContext.getSystemService(PowerManager::class.java)
                ?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "quanta:inference")
                ?.apply { setReferenceCounted(false) }
                ?.also { wakeLock = it }
            if (lock != null && !lock.isHeld) {
                runCatching { lock.acquire(30L * 60L * 1000L) }
            }
        } else {
            wakeLock?.let { lock ->
                if (lock.isHeld) runCatching { lock.release() }
            }
        }
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        val messenger = flutterEngine.dartExecutor.binaryMessenger
        voice = VoiceInput(this, messenger, strings)
        channel = MethodChannel(messenger, "dev.quanta/native_engine")
        worker.execute { library.removeIncompleteImports() }
        channel.setMethodCallHandler { call, result ->
            when (call.method) {
                "available" -> result.success(engine.available)
                "language" -> { strings.french = call.arguments == "fr"; result.success(null) }
                "extractDocument" -> run(result) {
                    val extension = requireNotNull(call.argument<String>("extension"))
                    require(extension == "pdf" || extension == "docx" || extension == "pptx")
                    DocumentText.extract(
                        applicationContext, requireNotNull(call.argument<ByteArray>("bytes")), extension, strings,
                    )
                }
                "compressImage" -> run(result) {
                    val bytes = requireNotNull(call.argument<ByteArray>("bytes"))
                    val maxDim = (call.argument<Int>("maxDim") ?: 1024).coerceIn(256, 2048)
                    val quality = (call.argument<Int>("quality") ?: 82).coerceIn(45, 95)
                    ImageCompressor.compress(bytes, maxDim, quality)
                }
                "exportDeliverable" -> run(result) {
                    DeliverableExporter.exportAndShare(
                        applicationContext,
                        requireNotNull(call.argument<String>("format")),
                        call.argument<String>("title") ?: "Tarkh Document",
                        requireNotNull(call.argument<String>("content")),
                        call.argument<String>("language"),
                        strings,
                    )
                }
                "calibrate" -> run(result) { engine.calibrate() }
                "chatDirectory" -> result.success(
                    java.io.File(noBackupFilesDir, "chats").apply { mkdirs() }.path,
                )
                "chooseFiles" -> pickModels(result)
                "cancelImport" -> { cancelled.set(true); result.success(null) }
                "list" -> run(result) { library.entries().map { it.toMap() } }
                "modelDirectories" -> run(result) { library.directoryInfo() }
                "delete" -> run(result) {
                    val id = requireNotNull(call.argument<String>("id"))
                    check(!engine.uses(id)) { strings.text("Unload the model before removing a file it uses.", "Déchargez le modèle avant de supprimer un fichier utilisé.") }
                    library.delete(id)
                }
                "start" -> run(result) {
                    val model = library.requireEntry(requireNotNull(call.argument<String>("id")), false)
                    val projector = when (val id = call.argument<String>("projector")) {
                        null -> library.autoProjector(model)
                        "" -> null
                        else -> library.requireEntry(id, true)
                    }
                    val started = engine.start(
                        model, projector,
                        (call.argument<Int>("context") ?: 4096).coerceIn(512, 131072),
                        (call.argument<Int>("threads") ?: 4).coerceIn(1, 16),
                        (call.argument<Int>("prefillThreads") ?: 0).coerceIn(0, 16),
                        call.argument<String>("kvCacheFormat"),
                        call.argument<Boolean>("useGpuPrefill") ?: false,
                        call.argument<Boolean>("longContextTurbo") ?: false,
                        call.argument<String>("codecSpec") ?: "full",
                        (call.argument<Int>("ramReserveGib") ?: -1).coerceIn(-1, 12),
                        library.companionSearchDirs(model),
                    )
                    val p = (started["port"] as? Number)?.toInt() ?: 8080
                    bridge.updateTarget(p, model.file.nameWithoutExtension)
                    started
                }
                "status" -> run(result) { engine.status() }
                "bridgeStatus" -> run(result) { bridge.status() }
                "setWifiBridge" -> run(result) {
                    val enabled = call.argument<Boolean>("enabled") ?: false
                    bridge.setWifiEnabled(enabled)
                }
                "setBluetoothBridge" -> {
                    val enabled = call.argument<Boolean>("enabled") ?: false
                    if (enabled && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && !bridge.hasBluetoothPermission()) {
                        if (btPermResult != null) {
                            result.error("busy", "Bluetooth permission request already in progress", null)
                        } else {
                            btPermResult = result
                            requestPermissions(arrayOf(Manifest.permission.BLUETOOTH_CONNECT), BT_PERM_REQUEST)
                        }
                    } else {
                        run(result) { bridge.setBluetoothEnabled(enabled) }
                    }
                }
                "openBluetoothSettings" -> {
                    val opened = runCatching {
                        startActivity(Intent(Settings.ACTION_BLUETOOTH_SETTINGS))
                        true
                    }.getOrDefault(false)
                    result.success(opened)
                }
                "saveCache" -> run(result) { engine.saveCache(requireNotNull(call.argument<String>("chat"))) }
                "restoreCache" -> run(result) { engine.restoreCache(requireNotNull(call.argument<String>("chat"))) }
                "deleteChatCache" -> run(result) { engine.deleteChatCache(requireNotNull(call.argument<String>("chat"))) }
                "purgeCache" -> run(result) { engine.purgeCache() }
                "memory" -> run(result) { engine.memory() }
                "purgeRam" -> run(result) { engine.purgeBackgroundRam() }
                "rotateApiKey" -> run(result) { engine.rotateApiKey() }
                "openAirplaneSettings" -> {
                    val opened = runCatching {
                        startActivity(Intent(Settings.ACTION_AIRPLANE_MODE_SETTINGS))
                        true
                    }.getOrElse {
                        runCatching {
                            startActivity(Intent(Settings.ACTION_WIRELESS_SETTINGS))
                            true
                        }.getOrDefault(false)
                    }
                    result.success(opened)
                }
                "isIgnoringBatteryOptimizations" -> {
                    val ignoring = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                        runCatching {
                            applicationContext.getSystemService(PowerManager::class.java)
                                ?.isIgnoringBatteryOptimizations(packageName) ?: false
                        }.getOrDefault(false)
                    } else true
                    result.success(ignoring)
                }
                "requestIgnoreBatteryOptimizations" -> {
                    var launched = false
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                        launched = runCatching {
                            val intent = Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS).apply {
                                data = Uri.parse("package:$packageName")
                            }
                            startActivity(intent)
                            true
                        }.getOrElse {
                            runCatching {
                                startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
                                true
                            }.getOrDefault(false)
                        }
                    }
                    result.success(launched)
                }
                "keepAwake" -> {
                    setKeepAwake(call.arguments == true)
                    result.success(null)
                }
                "stop" -> run(result) {
                    runOnUiThread { setKeepAwake(false) }
                    bridge.stopAll()
                    engine.stop()
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun pickModels(result: MethodChannel.Result) {
        if (importResult != null) {
            result.error("busy", strings.text("An import is already running.", "Un import est déjà en cours."), null)
            return
        }
        importResult = result
        cancelled.set(false)
        val picker = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            // Explicitly advertise application/octet-stream alongside */* so OEM document pickers
            // (e.g. Xiaomi HyperOS / MIUI File Manager) treat .gguf and .pack binaries directly
            // instead of prompting the user to pick a generic file type.
            putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("application/octet-stream", "*/*"))
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
            putExtra(Intent.EXTRA_LOCAL_ONLY, true)
        }
        try {
            startActivityForResult(picker, GGUF_PICKER)
        } catch (error: Exception) {
            importResult = null
            result.error("picker", error.message, null)
        }
    }

    @Deprecated("Result is supplied by Android's document picker.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != GGUF_PICKER) return
        val result = importResult ?: return
        val uris = mutableListOf<Uri>()
        if (resultCode == Activity.RESULT_OK) {
            data?.data?.let(uris::add)
            data?.clipData?.let { clip ->
                for (index in 0 until clip.itemCount) clip.getItemAt(index).uri?.let(uris::add)
            }
        }
        if (uris.isEmpty()) {
            importResult = null
            result.success(emptyList<Map<String, Any>>())
            return
        }
        run(result, onComplete = { importResult = null }) {
            library.import(uris, cancelled) { name, bytes, total ->
                runOnUiThread {
                    channel.invokeMethod("importProgress", mapOf("name" to name, "bytes" to bytes, "total" to total))
                }
            }.map { it.toMap() }
        }
    }

    private fun run(
        result: MethodChannel.Result,
        onComplete: () -> Unit = {},
        work: () -> Any?,
    ) {
        worker.execute {
            val outcome = runCatching(work)
            runOnUiThread {
                onComplete()
                outcome.fold(
                    onSuccess = { result.success(if (it == Unit) null else it) },
                    onFailure = { result.error("native_engine", it.message ?: it.javaClass.simpleName, null) },
                )
            }
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == BT_PERM_REQUEST) {
            val pending = btPermResult
            btPermResult = null
            if (pending != null) {
                val granted = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
                run(pending) { bridge.setBluetoothEnabled(granted) }
            }
            return
        }
        voice?.permissionResult(requestCode, grantResults)
    }

    override fun onStop() {
        voice?.cancelActive()
        super.onStop()
    }

    override fun onDestroy() {
        setKeepAwake(false)
        wakeLock = null
        voice?.dispose()
        voice = null
        cancelled.set(true)
        worker.execute {
            runCatching { bridge.stopAll() }
            runCatching { engine.stop() }
        }
        worker.shutdown()
        super.onDestroy()
    }

    private companion object {
        const val GGUF_PICKER = 5201
        const val BT_PERM_REQUEST = 5202
    }
}
