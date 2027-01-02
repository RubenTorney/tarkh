package dev.quanta.quanta_app

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.bluetooth.BluetoothAdapter
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.os.StatFs
import android.provider.Settings
import android.view.WindowManager
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.lang.ref.WeakReference
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

class MainActivity : FlutterActivity() {
    // Share engine, bridge, library, and serialized workers process-wide so Activity recreation
    // or notification/deep-link re-entry can never spawn a second native engine process.
    private val runtime by lazy { runtimeFor(applicationContext) }
    private val strings get() = runtime.strings
    private val worker get() = runtime.worker
    private val imageWorker get() = runtime.imageWorker
    private val updateWorker get() = runtime.updateWorker
    private val library get() = runtime.library
    private val engine get() = runtime.engine
    private val imageEngine get() = runtime.imageEngine
    private val bridge get() = runtime.bridge
    private val peerClient get() = runtime.peerClient
    private val updateInstaller get() = runtime.updateInstaller
    private val cancelled = AtomicBoolean()
    private val pendingDownloadResult = AtomicReference<MethodChannel.Result?>(null)
    private var activeModelId: String?
        get() = runtime.activeModelId
        set(value) { runtime.activeModelId = value }
    private var activeModelName: String
        get() = runtime.activeModelName
        set(value) { runtime.activeModelName = value }
    private var importResult: MethodChannel.Result? = null
    private var btPermResult: MethodChannel.Result? = null
    private var btPermAction: String = "server"
    private var btDiscoverableResult: MethodChannel.Result? = null
    private var btDiscoverableDuration: Int = 120
    private var btEnableResult: MethodChannel.Result? = null
    private data class PendingBundleStart(
        val modelId: String,
        val modelName: String,
        val rawFiles: List<Map<String, Any?>>,
        val downloadSource: DownloadSource,
        val result: MethodChannel.Result,
    )
    private var pendingNotifDownload: PendingBundleStart? = null
    private var notifPermissionPrompted: Boolean = false
    private lateinit var channel: MethodChannel
    private var voice: VoiceInput? = null
    private var voiceOut: VoiceOutput? = null
    private var liveCamera: LiveCameraStream? = null
    private var liveScreen: LiveScreenStream? = null
    private var inAppBrowser: InAppBrowser? = null
    private var browserBridge: BrowserUseBridge? = null
    private var wakeLock: PowerManager.WakeLock? = null
    @Volatile private var pendingDeepLink: String? = null
    @Volatile private var pendingConfirmStopServer: Boolean = false
    @Volatile private var keepAwakeEnabled: Boolean = false
    @Volatile private var oledServerLockEnabled: Boolean = false
    @Volatile private var apiBusyKeepAwake: Boolean = false

    private fun applyWindowKeepAwakeState() {
        val stayAwake = keepAwakeEnabled || oledServerLockEnabled || apiBusyKeepAwake
        val dimOled = oledServerLockEnabled
        runOnUiThread {
            runCatching {
                if (stayAwake) {
                    window?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                } else {
                    window?.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                    setShowWhenLocked(stayAwake)
                }
                val attrs = window?.attributes
                if (attrs != null) {
                    val targetBrightness = if (dimOled) 0.01f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
                    if (attrs.screenBrightness != targetBrightness) {
                        attrs.screenBrightness = targetBrightness
                        window?.attributes = attrs
                    }
                }
            }
        }
    }

    private fun setKeepAwake(enabled: Boolean) {
        keepAwakeEnabled = enabled
        val holdCpu = keepAwakeEnabled || oledServerLockEnabled || apiBusyKeepAwake
        if (holdCpu) {
            val lock = wakeLock ?: applicationContext.getSystemService(PowerManager::class.java)
                ?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "quanta:inference")
                ?.apply { setReferenceCounted(false) }
                ?.also { wakeLock = it }
            if (lock != null && !lock.isHeld) {
                runCatching { lock.acquire(4L * 60L * 60L * 1000L) }
            }
        } else {
            wakeLock?.let { lock ->
                if (lock.isHeld) runCatching { lock.release() }
            }
        }
        // Keep the display awake & lock-accessible while generating or serving USB-C/BT Compute
        // so OEM schedulers (e.g. Samsung One UI cpuset:/moderate on screen-off) never clamp
        // quanta_core onto little background cores.
        applyWindowKeepAwakeState()
    }

    private fun setOledServerLock(enabled: Boolean) {
        oledServerLockEnabled = enabled
        setKeepAwake(keepAwakeEnabled)
    }

    private fun setApiBusyKeepAwake(busy: Boolean) {
        apiBusyKeepAwake = busy
        setKeepAwake(keepAwakeEnabled)
    }

    private fun isConfirmStopIntent(intent: Intent?): Boolean {
        if (intent == null) return false
        return intent.action == EngineForegroundService.ACTION_CONFIRM_STOP_SERVER ||
            intent.getBooleanExtra(EngineForegroundService.EXTRA_CONFIRM_STOP_SERVER, false)
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        activeActivityRef.set(WeakReference(this))
        val messenger = flutterEngine.dartExecutor.binaryMessenger
        val sharedNeuralStt = NeuralStt(applicationContext)
        voice = VoiceInput(this, messenger, strings, sharedNeuralStt)
        voiceOut = VoiceOutput(this, messenger, sharedNeuralStt)
        liveCamera = LiveCameraStream(this, flutterEngine.renderer, messenger, strings)
        liveScreen = LiveScreenStream(this, messenger, strings)
        inAppBrowser = InAppBrowser(this, strings)
        browserBridge = BrowserUseBridge(applicationContext, messenger).also { br ->
            flutterEngine.platformViewsController.registry.registerViewFactory(
                BrowserUseBridge.VIEW_TYPE,
                br.platformViewFactory(),
            )
        }
        channel = MethodChannel(messenger, "dev.quanta/native_engine")
        pendingDeepLink = extractDeepLink(intent)
        if (isConfirmStopIntent(intent)) {
            pendingConfirmStopServer = true
        }
        bridge.updateApiKey(engine.ensureApiKey())
        ModelDownloadService.setProgressListener { event ->
            runOnUiThread {
                if (::channel.isInitialized && !isDestroyed) {
                    channel.invokeMethod("bundleDownloadProgress", event.toMap())
                }
            }
        }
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
                        if (::channel.isInitialized && !isDestroyed) {
                            channel.invokeMethod("remoteShutdown", mapOf("reason" to reason))
                        }
                    }
                }
            },
            onChanged = { st ->
                runOnUiThread {
                    if (::channel.isInitialized && !isDestroyed) {
                        channel.invokeMethod("bridgeChanged", st)
                    }
                }
            },
            engineAlive = { engine.isRunning() },
            listModels = { buildRemoteModelsJson() },
            loadModel = { modelId, ctx, codec -> loadModelFromRemote(modelId, ctx, codec) },
            downloadModel = { url, fileName -> startForegroundSingleDownload(url, fileName) },
            cancelDownload = { ModelDownloadService.cancelActive() },
            pairingRequest = { payload ->
                runOnUiThread {
                    if (::channel.isInitialized && !isDestroyed) {
                        channel.invokeMethod("pairingRequest", payload)
                    }
                }
            },
            apiBusyChanged = { busy ->
                setApiBusyKeepAwake(busy)
            },
        )
        worker.execute {
            library.removeIncompleteImports()
            runCatching { bridge.ensureUsbReady() }
        }
        channel.setMethodCallHandler { call, result ->
            when (call.method) {
                "available" -> result.success(engine.available)
                "language" -> {
                    val lang = call.arguments as? String ?: "en"
                    strings.setLanguage(lang)
                    DownloadSourceStore.setLanguageCode(applicationContext, strings.langCode)
                    result.success(null)
                }
                "downloadSource" -> {
                    val src = DownloadSource.fromCode(call.arguments as? String)
                    DownloadSourceStore.set(applicationContext, src)
                    result.success(src.code)
                }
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
                "storageStats" -> run(result) { library.storageStats() }
                "delete" -> run(result) {
                    val id = requireNotNull(call.argument<String>("id"))
                    check(!engine.uses(id)) { strings.text("Unload the model before removing a file it uses.", "Déchargez le modèle avant de supprimer un fichier utilisé.") }
                    library.delete(id)
                }
                "deleteBundle" -> run(result) {
                    val id = requireNotNull(call.argument<String>("id"))
                    library.deleteBundle(
                        id = id,
                        inUseCheck = engine::uses,
                        clearPromptCache = engine::deleteModelCache,
                    )
                }
                "cleanupOrphans" -> run(result) {
                    val dryRun = call.argument<Boolean>("dryRun") ?: false
                    library.cleanupOrphans(
                        dryRun = dryRun,
                        activeDownloadFile = if (ModelDownloadService.isActive()) ModelDownloadService.currentFileName() else null,
                        inUseCheck = engine::uses,
                    )
                }
                "hasEnoughSpaceForBundle" -> run(result) {
                    val totalBytes = (call.argument<Number>("totalBytes")?.toLong() ?: 0L).coerceAtLeast(0L)
                    val fileNames = (call.argument<List<*>>("fileNames").orEmpty())
                        .mapNotNull { it as? String }
                    val dl = ResumableDownloader(
                        strings = strings,
                        freeBytesProvider = { dir ->
                            runCatching { StatFs(dir.apply { mkdirs() }.path).availableBytes }.getOrDefault(0L)
                        },
                    )
                    val check = dl.hasEnoughSpaceForBytes(library.dropRoot, totalBytes, fileNames)
                    mapOf(
                        "hasEnoughSpace" to check.hasEnoughSpace,
                        "requiredBytes" to check.requiredBytes,
                        "remainingBytes" to check.remainingBytes,
                        "availableBytes" to check.availableBytes,
                        "headroomBytes" to check.headroomBytes,
                    )
                }
                "activeDownloadProgress" -> {
                    result.success(ModelDownloadService.currentProgress()?.toMap())
                }
                "consumeTerminalDownloadState" -> {
                    result.success(ModelDownloadService.consumeTerminalState(applicationContext)?.toMap())
                }
                "downloadBundle" -> {
                    val modelId = call.argument<String>("modelId")?.trim().orEmpty()
                    val modelName = call.argument<String>("modelName")?.trim().orEmpty()
                    val rawFiles = call.argument<List<Map<String, Any?>>>("files").orEmpty()
                    val rawSource = call.argument<String>("downloadSource")
                    val downloadSource = if (rawSource != null) {
                        DownloadSource.fromCode(rawSource).also {
                            DownloadSourceStore.set(applicationContext, it)
                        }
                    } else {
                        DownloadSourceStore.get(applicationContext)
                    }
                    val needsNotifPerm = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                        checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED &&
                        !notifPermissionPrompted &&
                        pendingNotifDownload == null
                    if (needsNotifPerm) {
                        notifPermissionPrompted = true
                        pendingNotifDownload = PendingBundleStart(modelId, modelName, rawFiles, downloadSource, result)
                        requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), NOTIF_PERM_REQUEST)
                    } else {
                        startBundleDownload(modelId, modelName, rawFiles, downloadSource, result)
                    }
                }
                "cancelBundleDownload" -> {
                    result.success(ModelDownloadService.cancelActive())
                }
                "respondPairingRequest" -> run(result) {
                    val requestId = requireNotNull(call.argument<String>("requestId"))
                    val approved = call.argument<Boolean>("approved") ?: false
                    val code = call.argument<String>("code")
                    bridge.respondPairingRequest(requestId, approved, code)
                }
                "listPairedClients" -> run(result) {
                    bridge.listPairedClients()
                }
                "revokePairedClient" -> run(result) {
                    val id = requireNotNull(call.argument<String>("id"))
                    bridge.revokePairedClient(id)
                }
                "revokePairedClients" -> run(result) {
                    bridge.revokeAllPairedClients()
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
                        (call.argument<Int>("context") ?: 4096).coerceIn(512, 262144),
                        (call.argument<Int>("threads") ?: 0).coerceIn(0, 16),
                        (call.argument<Int>("prefillThreads") ?: 0).coerceIn(0, 16),
                        call.argument<String>("kvCacheFormat"),
                        call.argument<Boolean>("useGpuPrefill") ?: false,
                        call.argument<Boolean>("longContextTurbo") ?: false,
                        call.argument<String>("codecSpec") ?: "full",
                        (call.argument<Int>("ramReserveGib") ?: -1).coerceIn(-1, 12),
                        library.companionSearchDirs(model),
                        call.argument<String>("powerProfile") ?: "sweetSpot",
                        (call.argument<Int>("cpuCapPercent") ?: 85).coerceIn(50, 100),
                        (call.argument<Int>("gpuCapPercent") ?: 80).coerceIn(0, 100),
                        call.argument<Boolean>("adaptiveSpeculative") ?: true,
                        call.argument<Boolean>("adaptiveThermal") ?: true,
                        useVkDecode = call.argument<Boolean>("useVkDecode") ?: false,
                    )
                    val p = (started["port"] as? Number)?.toInt() ?: 8080
                    val k = started["key"] as? String ?: ""
                    activeModelId = model.id
                    activeModelName = model.cleanStem
                    bridge.updateTarget(p, model.cleanStem, k)
                    val bridgeSnap = bridge.status()
                    runOnUiThread {
                        if (::channel.isInitialized) {
                            channel.invokeMethod("bridgeChanged", bridgeSnap)
                        }
                    }
                    started
                }
                "status" -> run(result) { engine.status() }
                "engineLogs" -> run(result) {
                    val limit = call.argument<Int>("limit") ?: 400
                    engine.recentLogs(limit)
                }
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
                    val port = call.argument<Int>("port")
                    val allowlist = call.argument<String>("allowlist")
                    bridge.setWifiEnabled(enabled, port = port, allowlist = allowlist)
                }
                "updateLanConfig" -> run(result) {
                    val port = call.argument<Int>("port") ?: LanAccessPolicy.DEFAULT_LAN_PORT
                    val allowlist = call.argument<String>("allowlist") ?: ""
                    bridge.updateLanConfig(port, allowlist)
                }
                "generateLanToken" -> run(result) {
                    val label = call.argument<String>("label") ?: LanAccessPolicy.DEFAULT_LAN_TOKEN_LABEL
                    val rotate = call.argument<Boolean>("rotate") ?: false
                    bridge.generateLanToken(label = label, rotate = rotate)
                }
                "revokeLanTokens" -> run(result) {
                    bridge.revokeLanTokens()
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
                "getAppVersion" -> {
                    result.success(updateInstaller.getAppVersion())
                }
                "getUpdateDownloadState" -> {
                    result.success(updateInstaller.getDownloadState())
                }
                "cancelUpdateDownload" -> {
                    result.success(updateInstaller.cancelDownload())
                }
                "downloadAndInstallUpdate" -> {
                    val apkUrl = call.argument<String>("apkUrl")?.trim().orEmpty()
                    val fileName = call.argument<String>("fileName")?.trim()
                    val expectedSha256 = call.argument<String>("expectedSha256")?.trim()
                    updateWorker.execute {
                        val outcome = updateInstaller.downloadAndInstallUpdate(
                            apkUrl = apkUrl,
                            fileName = fileName,
                            expectedSha256 = expectedSha256,
                        ) { event ->
                            runOnUiThread {
                                if (::channel.isInitialized && !isDestroyed) {
                                    channel.invokeMethod("updateDownloadProgress", event)
                                }
                            }
                        }
                        runOnUiThread {
                            if (!isDestroyed) {
                                runCatching { result.success(outcome) }
                            }
                        }
                    }
                }
                "openInAppBrowser" -> {
                    val url = call.argument<String>("url")?.trim().orEmpty()
                    val title = call.argument<String>("title")?.trim()
                    val dark = call.argument<Boolean>("dark") ?: false
                    val browser = inAppBrowser ?: InAppBrowser(this, strings).also { inAppBrowser = it }
                    val opened = if (url.startsWith("http://") || url.startsWith("https://")) {
                        runCatching { browser.open(url, title = title, dark = dark) }.getOrDefault(false)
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
                "setOledServerLock" -> {
                    setOledServerLock(call.arguments == true)
                    result.success(null)
                }
                "moveToBackground" -> {
                    val moved = runCatching { moveTaskToBack(true) }.getOrDefault(false)
                    result.success(moved)
                }
                "consumeConfirmStopServer" -> {
                    val pending = pendingConfirmStopServer
                    pendingConfirmStopServer = false
                    result.success(pending)
                }
                "requestNotificationPermission" -> {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                        val granted = checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) ==
                            PackageManager.PERMISSION_GRANTED
                        if (!granted && !notifPermissionPrompted && pendingNotifDownload == null) {
                            notifPermissionPrompted = true
                            requestPermissions(
                                arrayOf(Manifest.permission.POST_NOTIFICATIONS),
                                NOTIF_PERM_REQUEST,
                            )
                        }
                        result.success(granted)
                    } else {
                        result.success(true)
                    }
                }
                "showResearchReadyNotification" -> {
                    val title = call.argument<String>("title")?.trim().orEmpty()
                        .ifEmpty { strings.text("Deep Research ready", "Deep Research terminée") }
                    val body = call.argument<String>("body")?.trim().orEmpty()
                        .ifEmpty { strings.text("Your answer is ready in Tarkh.", "Votre réponse est prête dans Tarkh.") }
                    result.success(showResearchReadyNotification(title, body))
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
        if (liveScreen?.handleActivityResult(requestCode, resultCode, data) == true) {
            return
        }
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
        if (requestCode == LiveCameraStream.PERMISSION_REQUEST) {
            liveCamera?.permissionResult(requestCode, grantResults)
            return
        }
        if (requestCode == VoiceInput.PERMISSION_REQUEST) {
            voice?.permissionResult(requestCode, grantResults)
            return
        }
        if (requestCode == NOTIF_PERM_REQUEST) {
            val pending = pendingNotifDownload
            pendingNotifDownload = null
            if (pending != null) {
                // Gracefully proceed even if POST_NOTIFICATIONS was denied: the foreground
                // download still runs; when granted, Android 13+ shows the live progress + Cancel action.
                startBundleDownload(pending.modelId, pending.modelName, pending.rawFiles, pending.downloadSource, pending.result)
            }
            return
        }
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
        if (isConfirmStopIntent(intent)) {
            if (::channel.isInitialized && !isDestroyed) {
                runOnUiThread { runCatching { channel.invokeMethod("confirmStopServer", null) } }
            } else {
                pendingConfirmStopServer = true
            }
            return
        }
        val link = extractDeepLink(intent) ?: return
        if (::channel.isInitialized) {
            runOnUiThread { channel.invokeMethod("deepLink", link) }
        } else {
            pendingDeepLink = link
        }
    }

    override fun onResume() {
        super.onResume()
        activeActivityRef.set(WeakReference(this))
        liveScreen?.onActivityResumed()
        applyWindowKeepAwakeState()
        // Automatically restore any previously active Bluetooth peer tunnel after phone wake / Doze.
        peerClient.reconnectIfNeededAsync()
        if (::channel.isInitialized && !isDestroyed) {
            runOnUiThread {
                runCatching { channel.invokeMethod("appResumed", null) }
            }
        }
    }

    override fun onStop() {
        // Keep microphone capture alive when Live Screen Share is running in the background
        // (protected by ScreenShareService FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION|MICROPHONE).
        if (liveScreen?.isActive() == true) {
            liveScreen?.onActivityStopped()
        } else {
            voice?.cancelActive()
        }
        super.onStop()
    }

    private fun visionCompanionJsonFor(modelName: String): JSONObject? {
        val norm = modelName.lowercase().replace(Regex("[^a-z0-9.]+"), " ").trim()
        val spec = when {
            norm.contains("qwen4") || norm.contains("qwen 4") -> Triple(
                "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                0.57,
            )
            norm.contains("minicpm o") || norm.contains("minicpmo") -> Triple(
                "MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf",
                "https://huggingface.co/RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf",
                0.56,
            )
            (norm.contains("qwen3.5") || norm.contains("qwen3 5")) && norm.contains("9b") -> Triple(
                "mmproj-Qwen3.5-9B-F16.gguf",
                "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/mmproj-F16.gguf",
                0.86,
            )
            (norm.contains("qwen3.5") || norm.contains("qwen3 5")) && norm.contains("4b") -> Triple(
                "mmproj-Qwen3.5-4B-F16.gguf",
                "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf",
                0.63,
            )
            (norm.contains("qwen3.5") || norm.contains("qwen3 5")) && norm.contains("2b") -> Triple(
                "mmproj-Qwen3.5-2B-F16.gguf",
                "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf",
                0.62,
            )
            (norm.contains("gemma 4") || norm.contains("gemma4")) && norm.contains("e4b") -> Triple(
                "mmproj-Gemma-4-E4B-F16.gguf",
                "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/mmproj-F16.gguf",
                0.92,
            )
            (norm.contains("gemma 4") || norm.contains("gemma4")) && norm.contains("e2b") -> Triple(
                "mmproj-Gemma-4-E2B-F16.gguf",
                "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf",
                0.92,
            )
            norm.contains("ministral 3") && norm.contains("3b") -> Triple(
                "mmproj-Ministral-3-3B-F16.gguf",
                "https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/mmproj-F16.gguf",
                0.78,
            )
            else -> null
        } ?: return null
        return JSONObject()
            .put("fileName", spec.first)
            .put("url", spec.second)
            .put("sizeGb", spec.third)
    }

    private data class RemoteCompanionSpec(
        val fileName: String,
        val url: String,
        val sizeGb: Double,
        val kind: String,
        val label: String,
    ) {
        val expectedBytes: Long get() = (sizeGb * 1073741824.0).toLong()
        fun toJson(): JSONObject = JSONObject()
            .put("fileName", fileName)
            .put("url", url)
            .put("sizeGb", sizeGb)
            .put("kind", kind)
            .put("label", label)
    }

    private fun remoteBundleCompanionsById(): Map<String, List<RemoteCompanionSpec>> {
        val qwen4V21Companions = listOf(
            RemoteCompanionSpec(
                fileName = "qwen4_ple.tarkh",
                url = "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh",
                sizeGb = 5.07,
                kind = "ple",
                label = "PLE pread Table",
            ),
            RemoteCompanionSpec(
                fileName = "qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack",
                url = "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack",
                sizeGb = 0.21,
                kind = "drafter",
                label = "DFLASH-2 v2.4 (Prexon v9 + TarkhSel)",
            ),
            RemoteCompanionSpec(
                fileName = "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                url = "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                sizeGb = 0.57,
                kind = "vision",
                label = "Vision module (mmproj Q8_0)",
            ),
        )
        val minicpm5E3Companions = listOf(
            RemoteCompanionSpec(
                fileName = "minicpm5-15b-dspark-tarkh-q4-hot16k.dspk",
                url = "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk",
                sizeGb = 0.26,
                kind = "drafter",
                label = "DSpark-Q4 Hot-16K Drafter",
            ),
        )
        val inklingDf2Companions = listOf(
            RemoteCompanionSpec(
                fileName = "inkling2-mini-dflash2-tarkh-v2.pack",
                url = "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack",
                sizeGb = 0.21,
                kind = "drafter",
                label = "DFLASH-2 16K QAT Drafter",
            ),
        )
        return mapOf(
        "qwen4_35b_tarkh_v2" to qwen4V21Companions,
        "qwen4_35b_tarkh_v2_m" to qwen4V21Companions,
        "qwen4_35b_tarkh_v2_l" to qwen4V21Companions,
        "qwen4_35b_tarkh_v2_xl" to qwen4V21Companions,
        "inkling_2_mini_tarkh_v2_s" to inklingDf2Companions,
        "inkling_2_mini_tarkh_v2_l" to inklingDf2Companions,
        "inkling_2_mini_tarkh_v2" to inklingDf2Companions,
        "minicpm5_15b_tarkh_v2_s" to minicpm5E3Companions,
        "minicpm5_15b_tarkh_v2_l" to minicpm5E3Companions,
        "minicpm5_15b_tarkh_v2" to minicpm5E3Companions,
        "nanbeige_4_3_tarkh_v2" to listOf(
            RemoteCompanionSpec(
                fileName = "nanbeige43-3b-dflash2-tarkh-v2.pack",
                url = "https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2/resolve/main/nanbeige43-3b-dflash2-tarkh-v2.pack",
                sizeGb = 0.26,
                kind = "drafter",
                label = "DFLASH-2 16K Drafter",
            ),
        ),
        )
    }

    private fun remoteBundleCatalogRows(): List<Array<String>> = listOf(
        // Columns: id, name, provider, params, quant, sizeGb, minRamGb, badge, url, fileName, matchKey, tier, drafter
        arrayOf("qwen4_35b_tarkh_v2", "Qwen4-35B-A3B · Tarkh v2.1", "Alibaba Qwen · Tarkh Native", "3.8B act./35B", "TARKH-VQ · 2.15 bpw", "8.79", "12", "0% pruned · 50.2 t/s · 256K · Vision · DFLASH-2 v2.1", "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.tarkh", "Qwen4-35B-A3B-Tarkh-v2.tarkh", "qwen4-35b-a3b-tarkh-v2.tarkh", ModelLibrary.TIER_TARKH_NATIVE, "DFLASH-2"),
        arrayOf("qwen4_35b_tarkh_v2_l", "Qwen4-35B-A3B · Tarkh v2.1-L", "Alibaba Qwen · Tarkh Native", "3.8B act./35B", "TARKH-VQ L · 2.77 bpw", "11.33", "16", "0% pruned · 98% BF16 · 83% GSM8K · 16/16 TC · DFLASH-2 v2.1", "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2-L.tarkh", "Qwen4-35B-A3B-Tarkh-v2-L.tarkh", "qwen4-35b-a3b-tarkh-v2-l", ModelLibrary.TIER_TARKH_NATIVE, "DFLASH-2"),
        arrayOf("qwen4_35b_tarkh_v2_xl", "Qwen4-35B-A3B · Tarkh v2.1-XL", "Alibaba Qwen · Tarkh Native", "3.8B act./35B", "TARKH-VQ XL · 3.63 bpw", "14.84", "24", "0% pruned · 99.2% BF16 · 81.7% HumanEval · 16/16 TC · DFLASH-2 v2.1", "https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2-XL.tarkh", "Qwen4-35B-A3B-Tarkh-v2-XL.tarkh", "qwen4-35b-a3b-tarkh-v2-xl", ModelLibrary.TIER_TARKH_NATIVE, "DFLASH-2"),
        arrayOf("minicpm5_15b_tarkh_v2_s", "MiniCPM5-15B-A2.5B · Tarkh v2.1-S", "OpenBMB · Tarkh Native", "2.5B act./15B", "TARKH-VQ S · 1.98 bpw", "3.66", "6", "40.4 t/s S24U (153 pp) · 25.5 t/s Pi 5 · DSpark-Q4", "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh", "MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh", "minicpm5-15b-a2.5b-tarkh-v2-s", ModelLibrary.TIER_TARKH_NATIVE, "DSpark-Q4"),
        arrayOf("minicpm5_15b_tarkh_v2_l", "MiniCPM5-15B-A2.5B · Tarkh v2.1-L", "OpenBMB · Tarkh Native", "2.5B act./15B", "TARKH-VQ L · 3.12 bpw", "5.65", "8", "36.3 t/s S24U · 66.6% 4-Bench (96.8% BF16) · DSpark-Q4", "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh", "MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh", "minicpm5-15b-a2.5b-tarkh-v2-l", ModelLibrary.TIER_TARKH_NATIVE, "DSpark-Q4"),
        arrayOf("minicpm5_15b_tarkh_v2", "MiniCPM5-15B-A2.5B · Tarkh v2.0", "OpenBMB · Tarkh Native", "2.5B act./15B", "TARKH-VQ · 2.31 bpw", "4.04", "8", "58.6 t/s · 42.3 @ 128K · DSpark-Q4", "https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh", "MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh", "minicpm5-15b-a2.5b-tarkh-v2.tarkh", ModelLibrary.TIER_TARKH_NATIVE, "DSpark-Q4"),
        arrayOf("inkling_2_mini_tarkh_v2_s", "Inkling-2-Mini · Tarkh v2.1-S", "Thinking Machines · Tarkh Native", "26.1B 3-Loop", "TARKH-VQ S · 1.85 bpw", "5.79", "8", "5.79 GiB · 69.7% 4-Bench · WT2 8.11 · 6.58 t/s Pi 5", "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Tarkh-v2-S.tarkh", "Inkling-2-Mini-Tarkh-v2-S.tarkh", "inkling-2-mini-tarkh-v2-s", ModelLibrary.TIER_TARKH_NATIVE, "DFLASH-2"),
        arrayOf("inkling_2_mini_tarkh_v2_l", "Inkling-2-Mini · Tarkh v2.1-L", "Thinking Machines · Tarkh Native", "26.1B 3-Loop", "TARKH-VQ L · 3.00 bpw", "9.36", "16", "98.75% BF16 · 74.0% 4-Bench · 5.84 t/s Pi 5", "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Tarkh-v2-L.tarkh", "Inkling-2-Mini-Tarkh-v2-L.tarkh", "inkling-2-mini-tarkh-v2-l", ModelLibrary.TIER_TARKH_NATIVE, "DFLASH-2"),
        arrayOf("inkling_2_mini_tarkh_v2", "Inkling-2-Mini · Tarkh v2.0", "Thinking Machines · Tarkh Native", "26.1B 3-Loop", "TARKH-VQ · 2.18 bpw", "6.63", "12", "0% pruned · 14/16 TC · Exact K=8 · 27.2 t/s", "https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Tarkh-v2.tarkh", "Inkling-2-Mini-Tarkh-v2.tarkh", "inkling-2-mini-tarkh-v2.tarkh", ModelLibrary.TIER_TARKH_NATIVE, "DFLASH-2"),
        arrayOf("nanbeige_4_3_tarkh_v2", "Nanbeige4.3-3B · Tarkh v2.0", "Nanbeige · Tarkh Native", "4.17B (2×22L)", "TARKH-VQ · 3.40 bpw", "1.65", "6", "0% pruned · 16/16 TC (100%) · 22.6 t/s", "https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2/resolve/main/Nanbeige4.3-3B-Tarkh-v2.tarkh", "Nanbeige4.3-3B-Tarkh-v2.tarkh", "nanbeige4.3-3b-tarkh", ModelLibrary.TIER_TARKH_NATIVE, "DFLASH-2"),
        arrayOf("nanbeige_4_3_3b", "Nanbeige4.3-3B · Tarkh Boost", "Nanbeige · Tarkh Engine", "3B (2×22L)", "GSQ-Q4_0", "2.46", "6", "44L Looped · 0% pruned · DFlash2", "https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf", "Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf", "nanbeige", ModelLibrary.TIER_TARKH_SAUCE, "DFLASH-2"),
        arrayOf("qwen3_4b_tarkh_apex", "Qwen3-4B · Tarkh Apex RCO", "Alibaba Qwen · Tarkh", "4B", "RCO-Q4_0", "2.30", "6", "95.5 TPAI · +13.4 vs Unsloth", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-4B-Tarkh-Apex-Soup-RCO-Mobile-Q4_0.gguf", "Qwen3-4B-Tarkh-Apex-Soup-RCO-Mobile-Q4_0.gguf", "qwen3-4b", ModelLibrary.TIER_TARKH_SAUCE, ""),
        arrayOf("qwen3_5_4b", "Qwen3.5-4B · Tarkh QAT-V5", "Alibaba Qwen · Tarkh", "4B", "Q4_0 QAT", "2.55", "8", "94.8 TPAI · PPL 8.40", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3.5-4B-Tarkh-QAT-DistillV5-Soup80-Q4_0.gguf", "Qwen3.5-4B-Tarkh-QAT-DistillV5-Soup80-Q4_0.gguf", "qwen3.5-4b", ModelLibrary.TIER_TARKH_SAUCE, ""),
        arrayOf("ministral_3_3b", "Ministral-3-3B · Tarkh DistillV5", "Mistral AI · Tarkh", "3B", "Q4_K_M", "2.15", "6", "94.0 TPAI · Top FR & Agents", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Ministral-3-3B-Tarkh-DistillV5-Soup75-Q4_K_M.gguf", "Ministral-3-3B-Tarkh-DistillV5-Soup75-Q4_K_M.gguf", "ministral-3-3b", ModelLibrary.TIER_TARKH_SAUCE, ""),
        arrayOf("qwen3_5_2b_omega", "Qwen3.5-2B · Tarkh Omega", "Alibaba Qwen · Tarkh", "2B", "Q4_K_M", "1.29", "6", "76.3 TPAI · 100% Browser", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3.5-2B-Tarkh-Omega-Hybrid-Soup-Q4_K_M.gguf", "Qwen3.5-2B-Tarkh-Omega-Hybrid-Soup-Q4_K_M.gguf", "qwen3.5-2b", ModelLibrary.TIER_TARKH_SAUCE, ""),
        arrayOf("qwen3_1_7b_rco", "Qwen3-1.7B · Tarkh RCO-0.9G", "Alibaba Qwen · Tarkh", "1.7B", "RCO-IQ3", "0.84", "4", "74.5 TPAI · < 900 MB", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-1.7B-Tarkh-Ultra-Hybrid-Soup-RCO-Mobile-0.9GB.gguf", "Qwen3-1.7B-Tarkh-Ultra-Hybrid-Soup-RCO-Mobile-0.9GB.gguf", "qwen3-1.7b", ModelLibrary.TIER_TARKH_SAUCE, ""),
        arrayOf("tarkh_slides_0_8b", "Tarkh-Slides-0.8B (PPTX)", "Tarkh Lab · Qwen3.5", "0.8B", "Q4_0", "0.50", "4", "89.2 PPTX · 48 tok/s", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Tarkh-Slides-0.8B-v1-Q4_0.gguf", "Tarkh-Slides-0.8B-v1-Q4_0.gguf", "tarkh-slides", ModelLibrary.TIER_TARKH_SAUCE, ""),
        arrayOf("qwen3_0_6b", "Qwen3-0.6B · Tarkh Ultra-Hybrid", "Alibaba Qwen · Tarkh", "0.6B", "Q4_K_M", "0.40", "4", "68.8 TPAI · 62 tok/s", "https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-0.6B-Tarkh-Ultra-Hybrid-Soup-Q4_K_M.gguf", "Qwen3-0.6B-Tarkh-Ultra-Hybrid-Soup-Q4_K_M.gguf", "qwen3-0.6b", ModelLibrary.TIER_TARKH_SAUCE, ""),
        arrayOf("gemma_4_e2b", "Gemma 4 E2B", "Google", "2B act./5B", "Q4_K_M", "2.80", "8", "Multimodal · Text + Vision + Audio", "https://huggingface.co/models?search=gemma-4-E2B+GGUF&sort=downloads", "", "gemma-4-e2b", ModelLibrary.TIER_GGUF_STANDARD, ""),
        arrayOf("granite_4_h_tiny", "Granite-4.0-H-Tiny", "IBM", "1B act./7B", "Q4_K_M", "4.30", "8", "Hybrid Mamba-2 MoE · Tools", "https://huggingface.co/models?search=granite-4.0-h-tiny+GGUF&sort=downloads", "", "granite-4.0-h-tiny", ModelLibrary.TIER_GGUF_STANDARD, ""),
        arrayOf("gemma_4_e4b", "Gemma 4 E4B", "Google", "4B act./7B", "Q4_K_M", "4.80", "12", "Multimodal · Text + Vision + Audio", "https://huggingface.co/models?search=gemma-4-E4B+GGUF&sort=downloads", "", "gemma-4-e4b", ModelLibrary.TIER_GGUF_STANDARD, ""),
        arrayOf("qwen3_5_9b", "Qwen3.5-9B", "Alibaba Qwen", "9B", "Q4_K_M", "5.70", "12", "Dense 9B · Code & Reasoning", "https://huggingface.co/models?search=Qwen3.5-9B+GGUF&sort=downloads", "", "qwen3.5-9b", ModelLibrary.TIER_GGUF_STANDARD, ""),
        arrayOf("qwen3_5_35b_a3b", "Qwen3.5-35B-A3B", "Alibaba Qwen", "3B act./35B", "IQ3 / Q4", "14.50", "20", "Sparse MoE 35B · Standard GGUF", "https://huggingface.co/models?search=Qwen3.5-35B-A3B+GGUF&sort=downloads", "", "qwen3.5-35b", ModelLibrary.TIER_GGUF_STANDARD, ""),
    )

    private fun buildRemoteModelsJson(): String {
        val mem = runCatching { engine.memory() }.getOrDefault(emptyMap())
        val totalBytes = (mem["total"] as? Number)?.toLong() ?: 0L
        val availBytes = (mem["available"] as? Number)?.toLong() ?: 0L
        val isa = (mem["quantaCoreIsa"] as? String) ?: "dotprod"
        val alive = engine.isRunning()
        val entries = library.entries().filter { !it.projector && !it.companion }
        val projectors = library.entries().filter { it.projector && !it.companion }

        val installedRows = entries.map { e ->
            val sizeBytes = e.parts.sumOf { it.length() }
            val proj = library.autoProjector(e)
            val paired = library.pairedCompanions(e)
            val drafterTag = ModelLibrary.detectDrafterTag(paired)
            val tier = ModelLibrary.classifyTier(
                displayName = e.displayName,
                fileName = e.file.name,
                parentDir = e.parentDirName,
                hasDrafter = drafterTag.isNotEmpty(),
            )
            val reqQc = ModelLibrary.requiresQuantaCore(e.displayName)
            val supportsLocalVision = !reqQc || ModelLibrary.isQwen4Model(e.displayName)
            val missingVision = if (supportsLocalVision && proj == null) {
                visionCompanionJsonFor(e.displayName)
            } else {
                null
            }
            Triple(
                ModelLibrary.tierRank(tier),
                e.cleanStem.lowercase(),
                JSONObject()
                    .put("id", e.id)
                    .put("name", e.cleanStem)
                    .put("displayName", e.displayName)
                    .put("fileName", e.file.name)
                    .put("parentDir", e.parentDirName)
                    .put("directory", e.file.parentFile?.path ?: "")
                    .put("format", e.format)
                    .put("tier", tier)
                    .put("drafter", drafterTag)
                    .put("bytes", sizeBytes)
                    .put("sizeGb", kotlin.math.round(sizeBytes / 10737418.24) / 100.0)
                    .put("source", e.source)
                    .put("active", alive && activeModelId == e.id)
                    .put("tarkhNative", reqQc)
                    .put("hasVision", proj != null)
                    .put("supportsLocalVision", supportsLocalVision)
                    .put("missingVision", missingVision ?: JSONObject.NULL),
            )
        }.sortedWith(compareBy({ it.first }, { it.second }))
        val installedArr = JSONArray()
        for (row in installedRows) {
            installedArr.put(row.third)
        }

        val catalog = remoteBundleCatalogRows()
        val companionsById = remoteBundleCompanionsById()
        val catalogArr = JSONArray()
        for (c in catalog) {
            val matchKey = c[10].lowercase()
            val fileExt = if (c[9].endsWith(".tarkh", ignoreCase = true)) "tarkh" else "gguf"
            val matched = entries.firstOrNull {
                it.format.equals(fileExt, ignoreCase = true) &&
                    (it.displayName.lowercase().replace('_', '-').contains(matchKey) ||
                        it.cleanStem.lowercase().replace('_', '-').contains(matchKey))
            }
            val directOk = c[9].endsWith(".gguf", ignoreCase = true) ||
                c[9].endsWith(".tarkh", ignoreCase = true)
            val visionComp = visionCompanionJsonFor(c[1])
            val bundleCompanions = companionsById[c[0]].orEmpty()
            val companionsArr = JSONArray()
            for (comp in bundleCompanions) {
                companionsArr.put(comp.toJson())
            }
            val baseSizeGb = c[5].toDouble()
            val totalBundleSizeGb = kotlin.math.round(
                (baseSizeGb + bundleCompanions.sumOf { it.sizeGb }) * 100.0,
            ) / 100.0
            catalogArr.put(
                JSONObject()
                    .put("id", c[0])
                    .put("name", c[1])
                    .put("provider", c[2])
                    .put("params", c[3])
                    .put("quant", c[4])
                    .put("sizeGb", baseSizeGb)
                    .put("totalBundleSizeGb", totalBundleSizeGb)
                    .put("minRamGb", c[6].toInt())
                    .put("badge", c[7])
                    .put("url", c[8])
                    .put("fileName", c[9])
                    .put("format", fileExt)
                    .put("tier", c[11])
                    .put("drafter", c[12])
                    .put("companions", companionsArr)
                    .put("tarkhNative", c[11] != ModelLibrary.TIER_GGUF_STANDARD)
                    .put("hasVision", visionComp != null || bundleCompanions.any { it.kind == "vision" })
                    .put("visionCompanion", visionComp ?: JSONObject.NULL)
                    .put("directDownload", directOk)
                    .put("installedId", matched?.id ?: JSONObject.NULL)
                    .put("installedName", matched?.cleanStem ?: JSONObject.NULL)
                    .put("active", alive && matched != null && activeModelId == matched.id),
            )
        }

        val dlObj = JSONObject()
            .put("active", ModelDownloadService.isActive())
            .put("fileName", ModelDownloadService.currentFileName())
            .put("activeSource", ModelDownloadService.currentActiveSource() ?: JSONObject.NULL)
            .put("downloadSource", DownloadSourceStore.get(applicationContext).code)
            .put("bytes", ModelDownloadService.currentBytes())
            .put("total", ModelDownloadService.currentTotal())
            .put("error", ModelDownloadService.lastError() ?: JSONObject.NULL)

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
        return try {
            worker.submit(
                Callable<Map<String, Any?>> {
                    val model = library.requireEntry(modelId, false)
                    val projector = library.autoProjector(model)
                    val cores = Runtime.getRuntime().availableProcessors()
                    val defaultThreads = if (cores >= 8) 6 else 4
                    val started = engine.start(
                        model,
                        projector,
                        contextSize.coerceIn(512, 262144),
                        defaultThreads,
                        0,
                        null,
                        false,
                        false,
                        codecSpec,
                        -1,
                        library.companionSearchDirs(model),
                        powerProfile = "sweetSpot",
                        cpuCapPercent = 85,
                        gpuCapPercent = 80,
                    )
                    val p = (started["port"] as? Number)?.toInt() ?: 8080
                    val k = started["key"] as? String ?: ""
                    val engineKind = (started["engine"] as? String)
                        ?.takeIf { it.isNotBlank() }
                        ?: "quanta_core"
                    // Wait for the spawned engine's local HTTP server to become ready before returning to Web UI/Desktop.
                    val deadline = System.currentTimeMillis() + 30_000L
                    var ready = false
                    while (System.currentTimeMillis() < deadline) {
                        if (!engine.isRunning()) {
                            val st = engine.status()
                            error((st["error"] as? String) ?: "Engine stopped while loading model")
                        }
                        val code = runCatching {
                            val conn = (URL("http://127.0.0.1:$p/health").openConnection() as HttpURLConnection).apply {
                                connectTimeout = 500
                                readTimeout = 500
                                setRequestProperty("Authorization", "Bearer $k")
                            }
                            try {
                                conn.responseCode
                            } finally {
                                conn.disconnect()
                            }
                        }.getOrDefault(0)
                        if (code == 200) {
                            ready = true
                            break
                        }
                        runCatching { Thread.sleep(250) }
                    }
                    if (!ready && !engine.isRunning()) {
                        val st = engine.status()
                        error((st["error"] as? String) ?: "Engine failed to start")
                    }
                    activeModelId = model.id
                    activeModelName = model.cleanStem
                    bridge.updateTarget(p, model.cleanStem, k)
                    val bridgeSnap = bridge.status()
                    runOnUiThread {
                        setKeepAwake(true)
                        if (::channel.isInitialized) {
                            channel.invokeMethod("bridgeChanged", bridgeSnap)
                        }
                    }
                    mapOf(
                        "ok" to true,
                        "id" to model.id,
                        "model" to model.cleanStem,
                        "port" to p,
                        "engine" to engineKind,
                    )
                },
            ).get()
        } catch (e: ExecutionException) {
            throw (e.cause ?: e)
        }
    }

    private fun startBundleDownload(
        modelId: String,
        modelName: String,
        rawFiles: List<Map<String, Any?>>,
        downloadSource: DownloadSource,
        result: MethodChannel.Result,
    ) {
        val items = rawFiles.mapNotNull { entry ->
            val url = (entry["url"] as? String)?.trim().orEmpty()
            val rawName = (entry["fileName"] as? String)?.trim().orEmpty()
            val expectedBytes = (entry["expectedBytes"] as? Number)?.toLong() ?: -1L
            val safeName = File(rawName).name.replace(Regex("[^A-Za-z0-9._-]"), "_")
            if ((url.startsWith("https://") || url.startsWith("http://")) &&
                library.isSupportedBundleFileName(safeName)
            ) {
                DownloadFileSpec(url = url, safeName = safeName, expectedBytes = expectedBytes)
            } else null
        }
        if (items.isEmpty()) {
            result.error(
                "invalid_bundle",
                strings.text("No valid model files to download.", "Aucun fichier de modèle valide à télécharger."),
                null,
            )
            return
        }
        pendingDownloadResult.set(result)
        val startRes = ModelDownloadService.startBundleDownload(
            context = applicationContext,
            destDir = library.dropRoot,
            modelId = modelId,
            modelName = modelName.ifBlank { items.first().safeName },
            languageCode = strings.langCode,
            items = items,
            downloadSource = downloadSource,
            preferChinaMirrors = DownloadSourceResolver.prefersChinaMirrors(strings.langCode),
            onSuccess = { outcome ->
                val pending = pendingDownloadResult.getAndSet(null)
                runOnUiThread {
                    if (pending != null && !isDestroyed) {
                        runCatching {
                            pending.success(
                                mapOf(
                                    "ok" to outcome.ok,
                                    "downloadedCount" to outcome.downloadedCount,
                                    "totalBytes" to outcome.totalBytes,
                                    "activeSource" to outcome.activeSource,
                                ),
                            )
                        }
                    }
                }
            },
            onFailure = { code, message ->
                val pending = pendingDownloadResult.getAndSet(null)
                runOnUiThread {
                    if (pending != null && !isDestroyed) {
                        runCatching { pending.error(code, message, null) }
                    }
                }
            },
        )
        if (!startRes.started) {
            pendingDownloadResult.compareAndSet(result, null)
            result.error(
                startRes.errorCode ?: "service_error",
                startRes.errorMessage ?: strings.text(
                    "Could not start background download service.",
                    "Impossible de démarrer le service de téléchargement.",
                ),
                null,
            )
        }
    }

    private fun startForegroundSingleDownload(urlStr: String, rawFileName: String): Map<String, Any?> {
        val safeName = File(rawFileName).name.replace(Regex("[^A-Za-z0-9._-]"), "_")
        require(library.isSupportedBundleFileName(safeName)) {
            strings.text("Invalid model filename.", "Nom de fichier modèle invalide.")
        }
        val matchedRow = remoteBundleCatalogRows().firstOrNull { row ->
            (row[9].isNotEmpty() && row[9].equals(safeName, ignoreCase = true)) ||
                row[8].equals(urlStr.trim(), ignoreCase = true)
        }
        val companions = matchedRow?.let { remoteBundleCompanionsById()[it[0]] }.orEmpty()
        val baseExpectedBytes = matchedRow?.get(5)?.toDoubleOrNull()?.let { (it * 1073741824.0).toLong() } ?: -1L
        val items = buildList {
            add(DownloadFileSpec(url = urlStr, safeName = safeName, expectedBytes = baseExpectedBytes))
            for (comp in companions) {
                val compSafeName = File(comp.fileName).name.replace(Regex("[^A-Za-z0-9._-]"), "_")
                if (library.isSupportedBundleFileName(compSafeName)) {
                    add(
                        DownloadFileSpec(
                            url = comp.url,
                            safeName = compSafeName,
                            expectedBytes = comp.expectedBytes,
                        ),
                    )
                }
            }
        }
        val downloadSource = DownloadSourceStore.get(applicationContext)
        val startRes = ModelDownloadService.startBundleDownload(
            context = applicationContext,
            destDir = library.dropRoot,
            modelId = matchedRow?.get(0) ?: safeName,
            modelName = matchedRow?.get(1) ?: safeName,
            languageCode = strings.langCode,
            items = items,
            downloadSource = downloadSource,
            preferChinaMirrors = DownloadSourceResolver.prefersChinaMirrors(strings.langCode),
            onSuccess = {},
            onFailure = { _, _ -> },
        )
        if (!startRes.started) {
            return mapOf(
                "ok" to false,
                "error" to (startRes.errorMessage ?: strings.text(
                    "Could not start download service.",
                    "Impossible de démarrer le service de téléchargement.",
                )),
            )
        }
        return mapOf(
            "ok" to true,
            "fileName" to safeName,
            "fileCount" to items.size,
            "status" to "downloading",
        )
    }

    override fun onDestroy() {
        oledServerLockEnabled = false
        apiBusyKeepAwake = false
        setKeepAwake(false)
        wakeLock = null
        voice?.dispose()
        voice = null
        voiceOut?.dispose()
        voiceOut = null
        liveCamera?.dispose()
        liveCamera = null
        liveScreen?.dispose()
        liveScreen = null
        inAppBrowser?.dismiss()
        inAppBrowser = null
        browserBridge?.dispose()
        browserBridge = null
        cancelled.set(true)
        pendingNotifDownload = null
        // Detach UI callbacks only — NEVER cancel active foreground downloads on Activity destroy!
        pendingDownloadResult.set(null)
        val isActive = activeActivityRef.get()?.get() === this
        if (isActive) {
            ModelDownloadService.setProgressListener(null)
            activeActivityRef.set(null)
        }
        // Only tear down the process-wide engine & bridge when the active MainActivity truly finishes.
        // Keep shared singleton executors & bridge pools alive so relaunching in the same process is clean.
        if (isFinishing && isActive) {
            worker.execute {
                if (activeActivityRef.get()?.get() != null) return@execute
                runCatching { imageEngine.cancel() }
                runCatching { peerClient.disconnect() }
                runCatching { bridge.stopAll(keepUsb = false) }
                runCatching { engine.stop() }
                activeModelId = null
                activeModelName = ""
            }
        }
        super.onDestroy()
    }

    private fun showResearchReadyNotification(title: String, body: String): Boolean {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            return false
        }
        return runCatching {
            val nm = applicationContext.getSystemService(NotificationManager::class.java)
                ?: return false
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O &&
                nm.getNotificationChannel(RESEARCH_CHANNEL_ID) == null
            ) {
                val channel = NotificationChannel(
                    RESEARCH_CHANNEL_ID,
                    strings.text("Deep Research", "Deep Research"),
                    NotificationManager.IMPORTANCE_DEFAULT,
                ).apply {
                    description = strings.text(
                        "Notifies you when a Deep Research answer finishes.",
                        "Vous avertit lorsqu'une réponse Deep Research est prête.",
                    )
                }
                nm.createNotificationChannel(channel)
            }
            val launchIntent = Intent(this, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            }
            val pendingFlags = PendingIntent.FLAG_UPDATE_CURRENT or
                (if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) PendingIntent.FLAG_IMMUTABLE else 0)
            val pending = PendingIntent.getActivity(this, RESEARCH_NOTIF_ID, launchIntent, pendingFlags)
            val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                Notification.Builder(this, RESEARCH_CHANNEL_ID)
            } else {
                @Suppress("DEPRECATION")
                Notification.Builder(this)
            }
            val notification = builder
                .setContentTitle(title)
                .setContentText(body)
                .setStyle(Notification.BigTextStyle().bigText(body))
                .setSmallIcon(R.mipmap.ic_launcher)
                .setAutoCancel(true)
                .setContentIntent(pending)
                .build()
            nm.notify(RESEARCH_NOTIF_ID, notification)
            true
        }.getOrDefault(false)
    }

    internal companion object {
        private class RuntimeHolder(appContext: Context) {
            val strings = NativeStrings()
            val worker = Executors.newSingleThreadExecutor()
            val imageWorker = Executors.newSingleThreadExecutor()
            val updateWorker = Executors.newSingleThreadExecutor()
            val library = ModelLibrary(appContext, strings)
            val engine = EngineProcess(appContext, strings)
            val imageEngine = ImageEngineProcess(appContext, library, strings)
            val bridge = RemoteBridge(appContext, strings)
            val peerClient = PeerClientBridge(appContext, strings)
            val updateInstaller = AppUpdateInstaller(appContext, strings)
            @Volatile var activeModelId: String? = null
            @Volatile var activeModelName: String = ""
        }

        @Volatile private var sharedRuntime: RuntimeHolder? = null
        private val runtimeLock = Any()
        private val activeActivityRef = AtomicReference<WeakReference<MainActivity>?>(null)

        private fun runtimeFor(context: Context): RuntimeHolder {
            sharedRuntime?.let { return it }
            return synchronized(runtimeLock) {
                sharedRuntime ?: RuntimeHolder(context.applicationContext).also { sharedRuntime = it }
            }
        }

        // All Activity request codes are centralized in AndroidRequestCodes to prevent collisions.
        internal const val GGUF_PICKER = AndroidRequestCodes.GGUF_PICKER
        internal const val BT_PERM_REQUEST = AndroidRequestCodes.BT_PERM_REQUEST
        internal const val BT_DISCOVERABLE_REQUEST = AndroidRequestCodes.BT_DISCOVERABLE_REQUEST
        internal const val BT_ENABLE_REQUEST = AndroidRequestCodes.BT_ENABLE_REQUEST
        internal const val NOTIF_PERM_REQUEST = AndroidRequestCodes.NOTIF_PERM_REQUEST
        private const val RESEARCH_CHANNEL_ID = "tarkh_research_ready"
        private const val RESEARCH_NOTIF_ID = 4111
    }
}
