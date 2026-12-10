package dev.quanta.quanta_app

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.bluetooth.BluetoothAdapter
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class MainActivity : FlutterActivity() {
    private val strings = NativeStrings()
    private val worker = Executors.newSingleThreadExecutor()
    private val imageWorker = Executors.newSingleThreadExecutor()
    private val downloadWorker = Executors.newSingleThreadExecutor()
    private val library by lazy { ModelLibrary(applicationContext, strings) }
    private val engine by lazy { EngineProcess(applicationContext, strings) }
    private val imageEngine by lazy { ImageEngineProcess(applicationContext, library, strings) }
    private val bridge by lazy { RemoteBridge(applicationContext, strings) }
    private val peerClient by lazy { PeerClientBridge(applicationContext, strings) }
    private val cancelled = AtomicBoolean()
    private val downloadCancelled = AtomicBoolean(false)
    private val downloadActive = AtomicBoolean(false)
    @Volatile private var downloadFileName: String = ""
    private val downloadBytes = AtomicLong(0L)
    private val downloadTotal = AtomicLong(0L)
    @Volatile private var downloadError: String? = null
    @Volatile private var activeModelId: String? = null
    @Volatile private var activeModelName: String = ""
    private var importResult: MethodChannel.Result? = null
    private var btPermResult: MethodChannel.Result? = null
    private var btPermAction: String = "server"
    private var btDiscoverableResult: MethodChannel.Result? = null
    private var btDiscoverableDuration: Int = 120
    private var btEnableResult: MethodChannel.Result? = null
    private lateinit var channel: MethodChannel
    private var voice: VoiceInput? = null
    private var browserBridge: BrowserUseBridge? = null
    private var wakeLock: PowerManager.WakeLock? = null
    @Volatile private var pendingDeepLink: String? = null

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
        browserBridge = BrowserUseBridge(applicationContext, messenger).also { br ->
            flutterEngine.platformViewsController.registry.registerViewFactory(
                BrowserUseBridge.VIEW_TYPE,
                br.platformViewFactory(),
            )
        }
        channel = MethodChannel(messenger, "dev.quanta/native_engine")
        pendingDeepLink = extractDeepLink(intent)
        bridge.updateApiKey(engine.ensureApiKey())
        bridge.setCallbacks(
            onShutdown = { reason ->
                worker.execute {
                    runCatching { imageEngine.cancel() }
                    runCatching { bridge.stopAll(keepUsb = true) }
                    runCatching { engine.stop() }
                    activeModelId = null
                    activeModelName = ""
                    runOnUiThread {
                        setKeepAwake(false)
                        if (::channel.isInitialized) {
                            channel.invokeMethod("remoteShutdown", mapOf("reason" to reason))
                        }
                    }
                }
            },
            onChanged = { st ->
                runOnUiThread {
                    if (::channel.isInitialized) {
                        channel.invokeMethod("bridgeChanged", st)
                    }
                }
            },
            engineAlive = { engine.isRunning() },
            listModels = { buildRemoteModelsJson() },
            loadModel = { modelId, ctx, codec -> loadModelFromRemote(modelId, ctx, codec) },
            downloadModel = { url, fileName -> startRemoteDownload(url, fileName) },
            cancelDownload = {
                downloadCancelled.set(true)
                downloadActive.get()
            },
        )
        worker.execute {
            library.removeIncompleteImports()
            runCatching { bridge.ensureUsbReady() }
        }
        channel.setMethodCallHandler { call, result ->
            when (call.method) {
                "available" -> result.success(engine.available)
                "language" -> { strings.setLanguage(call.arguments as? String ?: "en"); result.success(null) }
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
                    val k = started["key"] as? String ?: ""
                    activeModelId = model.id
                    activeModelName = model.file.nameWithoutExtension
                    bridge.updateTarget(p, model.file.nameWithoutExtension, k)
                    val bridgeSnap = bridge.status()
                    runOnUiThread {
                        if (::channel.isInitialized) {
                            channel.invokeMethod("bridgeChanged", bridgeSnap)
                        }
                    }
                    started
                }
                "status" -> run(result) { engine.status() }
                "bridgeStatus" -> run(result) { bridge.status() }
                "triggerHandoff" -> run(result) {
                    val title = call.argument<String>("title") ?: "Tarkh"
                    val messagesJson = call.argument<String>("messagesJson") ?: "[]"
                    val targetName = call.argument<String>("targetName")
                    val autoUnload = call.argument<Boolean>("autoUnload") ?: true
                    bridge.triggerHandoff(title, messagesJson, targetName, autoUnload)
                }
                "reclaimHandoff" -> run(result) { bridge.reclaimHandoff() }
                "setAutoUnloadOnExit" -> run(result) {
                    val enabled = call.argument<Boolean>("enabled") ?: true
                    bridge.setAutoUnloadOnExit(enabled)
                }
                "getInitialDeepLink" -> {
                    val link = pendingDeepLink
                    pendingDeepLink = null
                    result.success(link)
                }
                "setWifiBridge" -> run(result) {
                    val enabled = call.argument<Boolean>("enabled") ?: false
                    bridge.setWifiEnabled(enabled)
                }
                "setBluetoothBridge" -> {
                    val enabled = call.argument<Boolean>("enabled") ?: false
                    if (enabled && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                        (!bridge.hasBluetoothPermission() || !bridge.hasBluetoothAdvertisePermission())
                    ) {
                        if (btPermResult != null) {
                            result.error("busy", "Bluetooth permission request already in progress", null)
                        } else {
                            btPermResult = result
                            btPermAction = "server"
                            requestPermissions(
                                arrayOf(
                                    Manifest.permission.BLUETOOTH_CONNECT,
                                    Manifest.permission.BLUETOOTH_ADVERTISE,
                                ),
                                BT_PERM_REQUEST,
                            )
                        }
                    } else {
                        run(result) { bridge.setBluetoothEnabled(enabled) }
                    }
                }
                "discoverWifiPeers" -> {
                    val ms = (call.argument<Int>("durationMs") ?: 2400).toLong()
                    run(result) { peerClient.discoverWifiPeers(ms) }
                }
                "listBluetoothPeers" -> {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && !peerClient.hasBluetoothConnectPermission()) {
                        if (btPermResult != null) {
                            result.error("busy", "Bluetooth permission request already in progress", null)
                        } else {
                            btPermResult = result
                            btPermAction = "listPeers"
                            requestPermissions(
                                arrayOf(
                                    Manifest.permission.BLUETOOTH_CONNECT,
                                    Manifest.permission.BLUETOOTH_SCAN,
                                ),
                                BT_PERM_REQUEST,
                            )
                        }
                    } else {
                        val ms = (call.argument<Int>("scanBleMs") ?: 1600).toLong()
                        run(result) { peerClient.listBluetoothPeers(ms) }
                    }
                }
                "connectBluetoothPeer" -> {
                    val address = requireNotNull(call.argument<String>("address"))
                    val transport = call.argument<String>("transport") ?: "auto"
                    val psm = call.argument<Int>("psm") ?: 0
                    run(result) { peerClient.connectBluetoothPeer(address, transport, psm) }
                }
                "disconnectPeerTunnel" -> run(result) { peerClient.disconnect() }
                "peerTunnelStatus" -> run(result) { peerClient.status() }
                "openBluetoothSettings" -> {
                    val opened = runCatching {
                        startActivity(Intent(Settings.ACTION_BLUETOOTH_SETTINGS))
                        true
                    }.getOrDefault(false)
                    result.success(opened)
                }
                "requestBluetoothDiscoverable" -> {
                    val durationSec = (call.argument<Int>("durationSeconds") ?: 120).coerceIn(30, 300)
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                        (!bridge.hasBluetoothAdvertisePermission() || !bridge.hasBluetoothPermission())
                    ) {
                        if (btPermResult != null) {
                            result.error("busy", "Bluetooth permission request already in progress", null)
                        } else {
                            btPermResult = result
                            btPermAction = "discoverable"
                            btDiscoverableDuration = durationSec
                            requestPermissions(
                                arrayOf(
                                    Manifest.permission.BLUETOOTH_CONNECT,
                                    Manifest.permission.BLUETOOTH_ADVERTISE,
                                ),
                                BT_PERM_REQUEST,
                            )
                        }
                    } else {
                        launchBluetoothDiscoverable(result, durationSec)
                    }
                }
                "requestEnableBluetooth" -> {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && !bridge.hasBluetoothPermission()) {
                        if (btPermResult != null) {
                            result.error("busy", "Bluetooth permission request already in progress", null)
                        } else {
                            btPermResult = result
                            btPermAction = "enableBt"
                            requestPermissions(
                                arrayOf(Manifest.permission.BLUETOOTH_CONNECT),
                                BT_PERM_REQUEST,
                            )
                        }
                    } else {
                        launchEnableBluetooth(result)
                    }
                }
                "openUrl" -> {
                    val url = call.argument<String>("url")?.trim().orEmpty()
                    val opened = if (url.startsWith("http://") || url.startsWith("https://")) {
                        runCatching {
                            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
                            true
                        }.getOrDefault(false)
                    } else {
                        false
                    }
                    result.success(opened)
                }
                "shareText" -> {
                    val text = call.argument<String>("text")?.trim().orEmpty()
                    val subject = call.argument<String>("subject")?.trim().orEmpty()
                    val shared = if (text.isNotEmpty()) {
                        runCatching {
                            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                                type = "text/plain"
                                putExtra(Intent.EXTRA_TEXT, text)
                                if (subject.isNotEmpty()) putExtra(Intent.EXTRA_SUBJECT, subject)
                            }
                            startActivity(Intent.createChooser(sendIntent, subject.ifEmpty { "Tarkh" }))
                            true
                        }.getOrDefault(false)
                    } else {
                        false
                    }
                    result.success(shared)
                }
                "saveCache" -> run(result) { engine.saveCache(requireNotNull(call.argument<String>("chat"))) }
                "restoreCache" -> run(result) { engine.restoreCache(requireNotNull(call.argument<String>("chat"))) }
                "deleteChatCache" -> run(result) { engine.deleteChatCache(requireNotNull(call.argument<String>("chat"))) }
                "purgeCache" -> run(result) { engine.purgeCache() }
                "memory" -> run(result) { engine.memory() }
                "purgeRam" -> run(result) { engine.purgeBackgroundRam() }
                "rotateApiKey" -> run(result) {
                    val rotated = engine.rotateApiKey()
                    // Keep RemoteBridge auth aligned with the live engine process's LLAMA_API_KEY
                    // while a model is running; the rotated key activates cleanly on next model load.
                    if (engine.activeKey() == null && rotated.isNotEmpty()) {
                        bridge.updateApiKey(rotated)
                    }
                    rotated
                }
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
                "imageEngineStatus" -> run(result) { imageEngine.status() }
                "cancelImageGeneration" -> {
                    result.success(imageEngine.cancel())
                }
                "generateImageLocal" -> {
                    val prompt = call.argument<String>("prompt")?.trim().orEmpty()
                    val width = call.argument<Int>("width") ?: 768
                    val height = call.argument<Int>("height") ?: 768
                    val steps = call.argument<Int>("steps") ?: 4
                    val seed = (call.argument<Number>("seed")?.toLong()) ?: (System.currentTimeMillis() and 0x7fffffffL)
                    val transparent = call.argument<Boolean>("transparent") ?: false
                    if (prompt.isEmpty()) {
                        result.error("invalid_prompt", strings.text("Prompt cannot be empty.", "Le prompt ne peut pas être vide."), null)
                    } else {
                        imageWorker.execute {
                            try {
                                val out = imageEngine.generate(
                                    prompt = prompt,
                                    width = width,
                                    height = height,
                                    steps = steps,
                                    seed = seed,
                                    transparent = transparent,
                                ) { stage, step, total ->
                                    runOnUiThread {
                                        channel.invokeMethod(
                                            "imageProgress",
                                            mapOf("stage" to stage, "step" to step, "total" to total),
                                        )
                                    }
                                }
                                runOnUiThread { result.success(out) }
                            } catch (t: Throwable) {
                                runOnUiThread {
                                    result.error("image_error", t.message ?: t.toString(), null)
                                }
                            }
                        }
                    }
                }
                "stop" -> run(result) {
                    runOnUiThread { setKeepAwake(false) }
                    imageEngine.cancel()
                    activeModelId = null
                    activeModelName = ""
                    bridge.stopAll(keepUsb = true)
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

    @SuppressLint("MissingPermission")
    private fun launchBluetoothDiscoverable(result: MethodChannel.Result, durationSec: Int) {
        if (btDiscoverableResult != null) {
            result.error("busy", "Bluetooth discoverable prompt already open", null)
            return
        }
        btDiscoverableResult = result
        try {
            val intent = Intent(BluetoothAdapter.ACTION_REQUEST_DISCOVERABLE).apply {
                putExtra(BluetoothAdapter.EXTRA_DISCOVERABLE_DURATION, durationSec)
            }
            @Suppress("DEPRECATION")
            startActivityForResult(intent, BT_DISCOVERABLE_REQUEST)
        } catch (_: Exception) {
            btDiscoverableResult = null
            result.success(false)
        }
    }

    @SuppressLint("MissingPermission")
    private fun launchEnableBluetooth(result: MethodChannel.Result) {
        if (btEnableResult != null) {
            result.error("busy", "Bluetooth enable prompt already open", null)
            return
        }
        btEnableResult = result
        try {
            @Suppress("DEPRECATION")
            startActivityForResult(Intent(BluetoothAdapter.ACTION_REQUEST_ENABLE), BT_ENABLE_REQUEST)
        } catch (_: Exception) {
            btEnableResult = null
            result.success(false)
        }
    }

    @Deprecated("Result is supplied by Android's document picker.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == BT_DISCOVERABLE_REQUEST) {
            val pending = btDiscoverableResult
            btDiscoverableResult = null
            val ok = resultCode != Activity.RESULT_CANCELED
            pending?.success(ok)
            worker.execute {
                val st = bridge.status()
                runOnUiThread {
                    if (::channel.isInitialized) channel.invokeMethod("bridgeChanged", st)
                }
            }
            return
        }
        if (requestCode == BT_ENABLE_REQUEST) {
            val pending = btEnableResult
            btEnableResult = null
            val ok = resultCode == Activity.RESULT_OK
            pending?.success(ok)
            worker.execute {
                val st = bridge.status()
                runOnUiThread {
                    if (::channel.isInitialized) channel.invokeMethod("bridgeChanged", st)
                }
            }
            return
        }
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
            val action = btPermAction
            btPermResult = null
            if (pending != null) {
                val connectGranted = bridge.hasBluetoothPermission() ||
                    permissions.indices.any { i ->
                        permissions[i] == Manifest.permission.BLUETOOTH_CONNECT &&
                            grantResults.getOrNull(i) == PackageManager.PERMISSION_GRANTED
                    }
                val advertiseGranted = bridge.hasBluetoothAdvertisePermission() ||
                    permissions.indices.any { i ->
                        permissions[i] == Manifest.permission.BLUETOOTH_ADVERTISE &&
                            grantResults.getOrNull(i) == PackageManager.PERMISSION_GRANTED
                    }
                when (action) {
                    "listPeers" -> run(pending) { peerClient.listBluetoothPeers(1600L) }
                    "discoverable" -> {
                        if (connectGranted && advertiseGranted) {
                            launchBluetoothDiscoverable(pending, btDiscoverableDuration)
                        } else {
                            worker.execute {
                                val st = bridge.setBluetoothError(
                                    strings.text(
                                        "Bluetooth permission denied. Allow Nearby Devices in Android settings to make this phone visible.",
                                        "Autorisation Bluetooth refusée. Autorisez « Appareils à proximité » dans Android pour rendre ce téléphone visible.",
                                    ),
                                )
                                runOnUiThread {
                                    if (::channel.isInitialized) channel.invokeMethod("bridgeChanged", st)
                                    pending.success(false)
                                }
                            }
                        }
                    }
                    "enableBt" -> {
                        if (connectGranted) {
                            launchEnableBluetooth(pending)
                        } else {
                            worker.execute {
                                val st = bridge.setBluetoothError(
                                    strings.text(
                                        "Bluetooth permission denied. Allow Nearby Devices in Android settings.",
                                        "Autorisation Bluetooth refusée. Autorisez « Appareils à proximité » dans les réglages Android.",
                                    ),
                                )
                                runOnUiThread {
                                    if (::channel.isInitialized) channel.invokeMethod("bridgeChanged", st)
                                    pending.success(false)
                                }
                            }
                        }
                    }
                    else -> {
                        if (!connectGranted) {
                            // Surface a clear error instead of silently snapping the Switch OFF!
                            run(pending) {
                                bridge.setBluetoothError(
                                    strings.text(
                                        "Bluetooth permission denied. Allow Nearby Devices in Android settings.",
                                        "Autorisation Bluetooth refusée. Autorisez « Appareils à proximité » dans les réglages Android.",
                                    ),
                                )
                            }
                        } else {
                            run(pending) { bridge.setBluetoothEnabled(true) }
                        }
                    }
                }
            }
            return
        }
        voice?.permissionResult(requestCode, grantResults)
    }

    private fun extractDeepLink(intent: Intent?): String? {
        val data = intent?.dataString?.trim().orEmpty()
        if (data.startsWith("tarkh://", ignoreCase = true)) return data
        return null
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        val link = extractDeepLink(intent) ?: return
        if (::channel.isInitialized) {
            runOnUiThread { channel.invokeMethod("deepLink", link) }
        } else {
            pendingDeepLink = link
        }
    }

    override fun onStop() {
        voice?.cancelActive()
        super.onStop()
    }

    private fun buildRemoteModelsJson(): String {
        val mem = runCatching { engine.memory() }.getOrDefault(emptyMap())
        val totalBytes = (mem["total"] as? Number)?.toLong() ?: 0L
        val availBytes = (mem["available"] as? Number)?.toLong() ?: 0L
        val isa = (mem["quantaCoreIsa"] as? String) ?: "dotprod"
        val alive = engine.isRunning()
        val entries = library.entries().filter { !it.projector && !it.companion }
        val projectors = library.entries().filter { it.projector && !it.companion }

        val installedArr = JSONArray()
        for (e in entries) {
            val sizeBytes = e.parts.sumOf { it.length() }
            val proj = library.autoProjector(e)
            installedArr.put(
                JSONObject()
                    .put("id", e.id)
                    .put("name", e.file.nameWithoutExtension)
                    .put("fileName", e.file.name)
                    .put("bytes", sizeBytes)
                    .put("sizeGb", kotlin.math.round(sizeBytes / 10737418.24) / 100.0)
                    .put("source", e.source)
                    .put("active", alive && activeModelId == e.id)
                    .put("tarkhNative", ModelLibrary.requiresQuantaCore(e.file.name))
                    .put("hasVision", proj != null),
            )
        }

        val catalog = listOf(
            arrayOf("nanbeige_4_3_3b", "Nanbeige4.3-3B (Looped 44L)", "Nanbeige · Tarkh Engine", "3B (2×22L)", "Q4_K_M / GSQ-Q4_0", "2.46", "6", "44L Looped · 0% pruned · DFlash2", "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q4_K_M.gguf", "Nanbeige4.3-3B-Q4_K_M.gguf", "nanbeige"),
            arrayOf("qwen3_4b_tarkh_apex", "Qwen3-4B · Tarkh Apex RCO", "Alibaba Qwen · Tarkh", "4B", "RCO-Q4_0", "2.30", "6", "95.5 TPAI · +13.4 vs Unsloth", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-4B-Tarkh-Apex-Soup-RCO-Mobile-Q4_0.gguf", "Qwen3-4B-Tarkh-Apex-Soup-RCO-Mobile-Q4_0.gguf", "qwen3-4b"),
            arrayOf("qwen3_5_4b", "Qwen3.5-4B · Tarkh QAT-V5", "Alibaba Qwen · Tarkh", "4B", "Q4_0 QAT", "2.55", "8", "94.8 TPAI · PPL 8.40", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3.5-4B-Tarkh-QAT-DistillV5-Soup80-Q4_0.gguf", "Qwen3.5-4B-Tarkh-QAT-DistillV5-Soup80-Q4_0.gguf", "qwen3.5-4b"),
            arrayOf("ministral_3_3b", "Ministral-3-3B · Tarkh DistillV5", "Mistral AI · Tarkh", "3B", "Q4_K_M", "2.15", "6", "94.0 TPAI · Top FR & Agents", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Ministral-3-3B-Tarkh-DistillV5-Soup75-Q4_K_M.gguf", "Ministral-3-3B-Tarkh-DistillV5-Soup75-Q4_K_M.gguf", "ministral-3-3b"),
            arrayOf("qwen3_5_2b_omega", "Qwen3.5-2B · Tarkh Omega", "Alibaba Qwen · Tarkh", "2B", "Q4_K_M", "1.29", "6", "Ultra-léger · Agents & Code", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3.5-2B-Tarkh-Omega-Q4_K_M.gguf", "Qwen3.5-2B-Tarkh-Omega-Q4_K_M.gguf", "qwen3.5-2b"),
            arrayOf("qwen3_1_7b_rco", "Qwen3-1.7B · Tarkh RCO-0.9G", "Alibaba Qwen · Tarkh", "1.7B", "RCO-Q4_0", "0.84", "4", "Ultra-rapide · 4 Go RAM", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-1.7B-Tarkh-RCO-0.9G.gguf", "Qwen3-1.7B-Tarkh-RCO-0.9G.gguf", "qwen3-1.7b"),
            arrayOf("tarkh_slides_0_8b", "Tarkh-Slides-0.8B (PPTX)", "Tarkh · Bureautique", "0.8B", "Q4_K_M", "0.50", "4", "Présentations PPTX · 4 Go RAM", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Tarkh-Slides-0.8B-Q4_K_M.gguf", "Tarkh-Slides-0.8B-Q4_K_M.gguf", "tarkh-slides"),
            arrayOf("qwen3_0_6b", "Qwen3-0.6B · Tarkh Ultra-Hybrid", "Alibaba Qwen · Tarkh", "0.6B", "Q4_0", "0.40", "4", "Instantané · 4 Go RAM", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-0.6B-Tarkh-Ultra-Hybrid-Q4_0.gguf", "Qwen3-0.6B-Tarkh-Ultra-Hybrid-Q4_0.gguf", "qwen3-0.6b"),
            arrayOf("minicpm5_15b", "MiniCPM5-15B-A2.5B", "OpenBMB · Tarkh MoE", "2.5B act./15B", "GEMQ / 2D-VQ16", "5.60", "12", "160E Non-pruné · MoE Tarkh", "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF", "", "minicpm5"),
            arrayOf("inkling_2_mini", "Inkling-2-Mini (128E)", "Tarkh Flagship MoE", "128E Unpruned", "Q4Core · 2D-VQ16", "7.30", "12", "128E Non-pruné · 80.2% Top-1", "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile", "", "inkling"),
            arrayOf("qwen4_35b_a3b", "Qwen4-35B-A3B (Flash-Next)", "Alibaba Qwen · Tarkh MoE", "3.8B act./35B", "IQ4XS / SymQ2", "12.50", "12", "256E Non-pruné · Vision Native + MTP", "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF", "", "qwen4"),
        )
        val catalogArr = JSONArray()
        for (c in catalog) {
            val matchKey = c[10].lowercase()
            val matched = entries.firstOrNull { it.file.name.lowercase().replace('_', '-').contains(matchKey) }
            catalogArr.put(
                JSONObject()
                    .put("id", c[0])
                    .put("name", c[1])
                    .put("provider", c[2])
                    .put("params", c[3])
                    .put("quant", c[4])
                    .put("sizeGb", c[5].toDouble())
                    .put("minRamGb", c[6].toInt())
                    .put("badge", c[7])
                    .put("url", c[8])
                    .put("fileName", c[9])
                    .put("directDownload", c[9].endsWith(".gguf"))
                    .put("installedId", matched?.id ?: JSONObject.NULL)
                    .put("installedName", matched?.file?.nameWithoutExtension ?: JSONObject.NULL)
                    .put("active", alive && matched != null && activeModelId == matched.id),
            )
        }

        val dlObj = JSONObject()
            .put("active", downloadActive.get())
            .put("fileName", downloadFileName)
            .put("bytes", downloadBytes.get())
            .put("total", downloadTotal.get())
            .put("error", downloadError ?: JSONObject.NULL)

        return JSONObject()
            .put("running", alive)
            .put("activeModelId", activeModelId ?: JSONObject.NULL)
            .put("activeModelName", if (alive) activeModelName else "")
            .put("deviceName", Build.MODEL)
            .put("isa", isa)
            .put("totalRamGb", kotlin.math.round(totalBytes / 107374182.4) / 10.0)
            .put("freeRamGb", kotlin.math.round(availBytes / 107374182.4) / 10.0)
            .put("projectorCount", projectors.size)
            .put("dropFolder", library.dropRoot.path)
            .put("download", dlObj)
            .put("installed", installedArr)
            .put("catalog", catalogArr)
            .toString()
    }

    private fun loadModelFromRemote(modelId: String, contextSize: Int, codecSpec: String): Map<String, Any?> {
        val model = library.requireEntry(modelId, false)
        val projector = library.autoProjector(model)
        val cores = Runtime.getRuntime().availableProcessors()
        val defaultThreads = if (cores >= 8) 6 else 4
        val started = engine.start(
            model,
            projector,
            contextSize.coerceIn(512, 32768),
            defaultThreads,
            0,
            null,
            false,
            false,
            codecSpec,
            -1,
            library.companionSearchDirs(model),
        )
        val p = (started["port"] as? Number)?.toInt() ?: 8080
        val k = started["key"] as? String ?: ""
        activeModelId = model.id
        activeModelName = model.file.nameWithoutExtension
        bridge.updateTarget(p, model.file.nameWithoutExtension, k)
        val bridgeSnap = bridge.status()
        runOnUiThread {
            setKeepAwake(true)
            if (::channel.isInitialized) {
                channel.invokeMethod("bridgeChanged", bridgeSnap)
            }
        }
        return mapOf(
            "ok" to true,
            "id" to model.id,
            "model" to model.file.nameWithoutExtension,
            "port" to p,
            "engine" to (started["engine"] ?: "quanta_core"),
        )
    }

    private fun startRemoteDownload(urlStr: String, rawFileName: String): Map<String, Any?> {
        val safeName = File(rawFileName).name.replace(Regex("[^A-Za-z0-9._-]"), "_")
        require(safeName.endsWith(".gguf", ignoreCase = true) && safeName.length > 5) {
            "Invalid GGUF filename"
        }
        if (!downloadActive.compareAndSet(false, true)) {
            return mapOf("ok" to false, "error" to "A download is already in progress ($downloadFileName)")
        }
        downloadCancelled.set(false)
        downloadFileName = safeName
        downloadBytes.set(0L)
        downloadTotal.set(0L)
        downloadError = null
        downloadWorker.execute {
            val dest = File(library.dropRoot, safeName)
            val part = File(library.dropRoot, ".$safeName.part")
            try {
                library.dropRoot.mkdirs()
                var currentUrl = urlStr
                var conn: HttpURLConnection? = null
                for (hop in 0 until 6) {
                    val c = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                        instanceFollowRedirects = false
                        connectTimeout = 20_000
                        readTimeout = 30_000
                        setRequestProperty("User-Agent", "Tarkh/1.3.0")
                    }
                    val code = c.responseCode
                    if (code in 300..399) {
                        val loc = c.getHeaderField("Location") ?: error("Redirect missing Location")
                        c.disconnect()
                        currentUrl = URL(URL(currentUrl), loc).toString()
                        continue
                    }
                    require(code == 200) { "HTTP $code" }
                    conn = c
                    break
                }
                val activeConn = requireNotNull(conn) { "Too many redirects" }
                val total = activeConn.contentLengthLong
                if (total > 0L) downloadTotal.set(total)
                activeConn.inputStream.use { inp ->
                    FileOutputStream(part).use { out ->
                        val buf = ByteArray(256 * 1024)
                        while (true) {
                            if (downloadCancelled.get()) error("cancelled")
                            val n = inp.read(buf)
                            if (n < 0) break
                            out.write(buf, 0, n)
                            downloadBytes.addAndGet(n.toLong())
                        }
                        out.fd.sync()
                    }
                }
                activeConn.disconnect()
                if (dest.exists()) dest.delete()
                check(part.renameTo(dest)) { "Could not finalize $safeName" }
            } catch (t: Throwable) {
                runCatching { part.delete() }
                if (!downloadCancelled.get()) {
                    downloadError = t.message ?: t.toString()
                }
            } finally {
                downloadActive.set(false)
            }
        }
        return mapOf("ok" to true, "fileName" to safeName, "status" to "downloading")
    }

    override fun onDestroy() {
        setKeepAwake(false)
        wakeLock = null
        voice?.dispose()
        voice = null
        browserBridge?.dispose()
        browserBridge = null
        cancelled.set(true)
        downloadCancelled.set(true)
        worker.execute {
            runCatching { imageEngine.cancel() }
            runCatching { peerClient.disconnect() }
            runCatching { bridge.destroy() }
            runCatching { engine.stop() }
        }
        worker.shutdown()
        imageWorker.shutdownNow()
        downloadWorker.shutdownNow()
        super.onDestroy()
    }

    private companion object {
        const val GGUF_PICKER = 5201
        const val BT_PERM_REQUEST = 5202
        const val BT_DISCOVERABLE_REQUEST = 5203
        const val BT_ENABLE_REQUEST = 5204
    }
}
