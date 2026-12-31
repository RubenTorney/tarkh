package dev.quanta.quanta_app

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import android.util.Log
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel
import java.text.Normalizer
import java.util.ArrayDeque
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.sqrt

/**
 * Lightweight native Android speech output channel (`dev.quanta/voice_output`):
 * - Studio-grade offline Supertonic 3 ONNX neural voices (10 voices F1..F5 + M1..M5,
 *   31 languages natively, 44.1 kHz PCM streamed with 20 Hz RMS energy for the 3D Orb)
 * - Smart Android Neural TTS fallback (automatic Samsung One UI `com.samsung.SMT` bypass
 *   to `com.google.android.tts` + automatic selection of the best offline neural voice)
 * - Hardware AEC voice barge-in monitor aligned with `USAGE_VOICE_COMMUNICATION`
 * - Direct 16-bit PCM AudioTrack playback (e.g. 24 kHz MiniCPM-o 5.5 Token2Wav streams)
 */
internal class VoiceOutput(
    private val context: Context,
    messenger: BinaryMessenger,
    private val neuralStt: NeuralStt? = null,
) {
    private data class PendingSpeak(
        val text: String,
        val language: String,
        val rate: Float,
        val flush: Boolean,
        val voiceOverride: String?,
        val allowBargeIn: Boolean,
        val isPreview: Boolean,
        val gen: Long,
    )

    private data class UtteranceMeta(
        val allowBargeIn: Boolean,
        val isPreview: Boolean,
        val gen: Long,
    )

    private sealed class PlaybackItem {
        abstract val gen: Long

        data class Prepare(
            val sampleRate: Int,
            override val gen: Long,
            val allowBargeIn: Boolean,
        ) : PlaybackItem()

        data class Start(
            val id: String,
            override val gen: Long,
            val allowBargeIn: Boolean,
            val isPreview: Boolean,
        ) : PlaybackItem()

        data class PcmChunk(
            val pcm: ByteArray,
            val sampleRate: Int,
            override val gen: Long,
            val allowBargeIn: Boolean,
            val isPreview: Boolean,
        ) : PlaybackItem()

        data class Done(
            val id: String,
            override val gen: Long,
            val cancelled: Boolean,
            val isPreview: Boolean,
        ) : PlaybackItem()
    }

    private val channel = MethodChannel(messenger, "dev.quanta/voice_output")
    private val mainHandler = Handler(Looper.getMainLooper())
    private val synthExec = Executors.newSingleThreadExecutor()
    private val playExec = Executors.newSingleThreadExecutor()
    private val playQueue = LinkedBlockingQueue<PlaybackItem>(12)
    private val downloadExec = Executors.newSingleThreadExecutor()
    private val bargeInExec = Executors.newSingleThreadExecutor()
    private val bargeInPartialExec = Executors.newSingleThreadExecutor()
    private val volumeExec = Executors.newSingleThreadExecutor()
    private val nextUttId = AtomicInteger(1)
    private val activeSynthTasks = AtomicInteger(0)
    private val pcmStopFlag = AtomicBoolean(false)
    private val bargeInStopFlag = AtomicBoolean(true)
    private val bargeInGen = AtomicLong(0L)
    private val speakGen = AtomicLong(0L)
    private val lastSynthGen = AtomicLong(-1L)
    private val synthSeqInGen = AtomicInteger(0)
    private val duckRampGen = AtomicLong(0L)
    private val duckPauseLock = ReentrantLock()
    private val duckResumedCond = duckPauseLock.newCondition()

    private val pendingLock = Any()
    private val pendingSpeaks = ArrayDeque<PendingSpeak>()
    private val trackLock = Any()
    private val recordLock = Any()
    private val utteranceMeta = ConcurrentHashMap<String, UtteranceMeta>()

    private val prefs = context.getSharedPreferences("tarkh_voice_prefs", Context.MODE_PRIVATE)
    private val audioManager = context.applicationContext.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
    private val supertonic = SupertonicTts(context.applicationContext)

    @Volatile private var selectedVoiceId: String = prefs.getString("voice_id", "F1") ?: "F1"
    @Volatile private var speakerphoneEnabled: Boolean = prefs.getBoolean("speakerphone_enabled", true)
    @Volatile private var audioRouteActive = false
    @Volatile private var activeLanguage: String = Locale.getDefault().toLanguageTag()
    @Volatile private var currentPlaybackRms: Double = 0.0
    @Volatile private var ducked: Boolean = false
    @Volatile private var currentVolume: Float = 1.0f
    @Volatile private var bargeInCapturingSpeech: Boolean = false
    @Volatile private var bargeInActiveForGen: Long = -1L
    @Volatile private var bargeInSpeakingMode: Boolean = false
    private val spokenContextLock = Any()
    private val spokenContextBuf = StringBuilder()
    @Volatile private var tts: TextToSpeech? = null
    @Volatile private var ttsReady = false
    @Volatile private var ttsInitInProgress = false
    @Volatile private var activeEngineName: String? = null
    @Volatile private var activeTrack: AudioTrack? = null
    @Volatile private var activeRecord: AudioRecord? = null
    @Volatile private var disposed = false

    init {
        startPlaybackWorker()
        channel.setMethodCallHandler { call, result ->
            when (call.method) {
                "init" -> {
                    ensureTts()
                    supertonic.setKeepWarm(true)
                    applyAudioRouting(active = true)
                    result.success(true)
                }
                "getSpeakerphone" -> {
                    result.success(speakerphoneEnabled)
                }
                "setSpeakerphone" -> {
                    val enabled = call.argument<Boolean>("enabled") ?: true
                    speakerphoneEnabled = enabled
                    prefs.edit().putBoolean("speakerphone_enabled", enabled).apply()
                    applyAudioRouting(active = true, force = true)
                    result.success(speakerphoneEnabled)
                }
                "voicePackStatus" -> {
                    result.success(supertonic.statusMap(selectedVoiceId))
                }
                "setVoice" -> {
                    val v = call.argument<String>("voiceId")?.trim().orEmpty()
                    if (v.isNotEmpty()) {
                        selectedVoiceId = v
                        prefs.edit().putString("voice_id", v).apply()
                    }
                    result.success(supertonic.statusMap(selectedVoiceId))
                }
                "downloadVoicePack" -> {
                    if (supertonic.isInstalled()) {
                        result.success(true)
                    } else {
                        downloadExec.execute {
                            supertonic.downloadPack { pct, dlMb, totalMb, status ->
                                emitEvent(
                                    "packProgress",
                                    mapOf(
                                        "progress" to pct,
                                        "downloadedMb" to ((dlMb * 10).toInt() / 10.0),
                                        "totalMb" to ((totalMb * 10).toInt() / 10.0),
                                        "status" to status,
                                        "installed" to (status == "ready"),
                                    ),
                                )
                            }
                        }
                        result.success(true)
                    }
                }
                "cancelVoicePackDownload" -> {
                    supertonic.cancelDownload()
                    result.success(true)
                }
                "deleteVoicePack" -> {
                    stopAll()
                    supertonic.cancelDownload()
                    downloadExec.execute {
                        supertonic.deletePack()
                        val status = supertonic.statusMap(selectedVoiceId)
                        mainHandler.post { result.success(status) }
                    }
                }
                "previewVoice" -> {
                    val voiceId = call.argument<String>("voiceId")?.trim().orEmpty().ifEmpty { selectedVoiceId }
                    val lang = call.argument<String>("language") ?: Locale.getDefault().toLanguageTag()
                    val sample = previewSampleForLanguage(lang)
                    speakInternal(
                        text = sample,
                        language = lang,
                        rate = 1.05f,
                        flush = true,
                        voiceOverride = voiceId,
                        allowBargeIn = false,
                        isPreview = true,
                    )
                    result.success(true)
                }
                "speak" -> {
                    val text = call.argument<String>("text")?.trim().orEmpty()
                    val lang = call.argument<String>("language") ?: Locale.getDefault().toLanguageTag()
                    val rate = (call.argument<Double>("rate") ?: 1.04).toFloat().coerceIn(0.6f, 1.8f)
                    val flush = call.argument<Boolean>("flush") ?: false
                    val allowBargeIn = call.argument<Boolean>("allowBargeIn") ?: false
                    if (text.isEmpty()) {
                        result.success(false)
                    } else {
                        speakInternal(
                            text = text,
                            language = lang,
                            rate = rate,
                            flush = flush,
                            voiceOverride = null,
                            allowBargeIn = allowBargeIn,
                            isPreview = false,
                        )
                        result.success(true)
                    }
                }
                "playPcm" -> {
                    val pcm = call.argument<ByteArray>("pcm")
                    val sampleRate = (call.argument<Int>("sampleRate") ?: 24000).coerceIn(8000, 48000)
                    if (pcm == null || pcm.size < 2) {
                        result.success(false)
                    } else {
                        playPcm16(pcm, sampleRate, flush = true, allowBargeIn = true)
                        result.success(true)
                    }
                }
                "startThinkingBargeIn" -> {
                    val lang = call.argument<String>("language")
                    if (!lang.isNullOrBlank()) activeLanguage = lang
                    synchronized(spokenContextLock) { spokenContextBuf.setLength(0) }
                    startBargeInMonitor(speakGen.get(), speakingMode = false)
                    result.success(true)
                }
                "stopBargeIn" -> {
                    stopBargeInMonitor()
                    result.success(null)
                }
                "setDucking" -> {
                    val enabled = call.argument<Boolean>("ducked") ?: false
                    setDucking(enabled)
                    result.success(ducked)
                }
                "stop" -> {
                    stopAll()
                    result.success(null)
                }
                "releaseSessions" -> {
                    stopAll()
                    applyAudioRouting(active = false)
                    supertonic.setKeepWarm(false)
                    supertonic.unloadSessionsAsync()
                    result.success(null)
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun previewSampleForLanguage(language: String): String {
        val code = language.trim().lowercase().split('-', '_').firstOrNull().orEmpty()
        return when (code) {
            "fr" -> "Bonjour, je suis Tarkh, votre assistant vocal entièrement local."
            "es" -> "Hola, soy Tarkh, tu asistente de voz completamente local."
            "de" -> "Hallo, ich bin Tarkh, dein lokaler Sprachassistent."
            "it" -> "Ciao, sono Tarkh, il tuo assistente vocale locale."
            "pt" -> "Olá, eu sou o Tarkh, seu assistente de voz local."
            "ja" -> "こんにちは、ローカル音声アシスタントのタークです。"
            "ko" -> "안녕하세요, 오프라인 음성 비서 타르크입니다."
            "ru" -> "Привет, я Тарх, твой локальный голосовой помощник."
            "ar" -> "مرحباً، أنا تارخ، مساعدك الصوتي المحلي."
            "hi" -> "नमस्ते, मैं टार्ख हूँ, आपका लोकल वॉइस असिस्टेंट।"
            "vi" -> "Xin chào, tôi là Tarkh, trợ lý giọng nói cục bộ của bạn."
            "id" -> "Halo, saya Tarkh, asisten suara lokal Anda."
            "zh" -> "你好，我是 Tarkh，你的本地语音助手。"
            "th" -> "สวัสดี ฉันคือ Tarkh ผู้ช่วยเสียงแบบออฟไลน์ของคุณ"
            else -> "Hello, I am Tarkh, your private on-device voice assistant."
        }
    }

    private fun buildCandidateEngines(): List<String?> {
        val candidates = mutableListOf<String?>()
        val defaultSynth = try {
            Settings.Secure.getString(context.contentResolver, "tts_default_synth")
        } catch (_: Exception) {
            null
        }
        val exported = try {
            val intent = Intent(TextToSpeech.Engine.INTENT_ACTION_TTS_SERVICE)
            context.packageManager.queryIntentServices(intent, 0)
                .mapNotNull { ri ->
                    val si = ri.serviceInfo ?: return@mapNotNull null
                    if (si.enabled && si.exported) si.packageName else null
                }
                .distinct()
        } catch (_: Exception) {
            emptyList()
        }
        // Samsung One UI `com.samsung.SMT` (exported=false) and other private OEM engines reject third-party apps.
        val defaultIsPrivateOrBroken = defaultSynth != null && (
            defaultSynth.equals("com.samsung.SMT", ignoreCase = true) ||
                (exported.isNotEmpty() && !exported.contains(defaultSynth))
            )
        if (defaultIsPrivateOrBroken && exported.contains("com.google.android.tts")) {
            candidates.add("com.google.android.tts")
        }
        if (!defaultIsPrivateOrBroken) {
            candidates.add(null)
        }
        if (!candidates.contains("com.google.android.tts") && exported.contains("com.google.android.tts")) {
            candidates.add("com.google.android.tts")
        }
        for (pkg in exported) {
            if (!pkg.equals("com.samsung.SMT", ignoreCase = true) && !candidates.contains(pkg)) {
                candidates.add(pkg)
            }
        }
        if (!candidates.contains(null)) {
            candidates.add(null)
        }
        return candidates
    }

    private fun ensureTts() {
        if (disposed || ttsReady || ttsInitInProgress) return
        ttsInitInProgress = true
        val candidates = buildCandidateEngines()
        tryInitEngine(candidates, 0)
    }

    private fun tryInitEngine(candidates: List<String?>, index: Int) {
        if (disposed) {
            ttsInitInProgress = false
            return
        }
        if (index >= candidates.size) {
            ttsInitInProgress = false
            ttsReady = false
            Log.w(TAG, "No usable Android TTS engine available (tried ${candidates.size} candidates)")
            val drained = drainPendingSpeaks()
            for (item in drained) {
                emitEvent(
                    "done",
                    mapOf(
                        "error" to true,
                        "cancelled" to (speakGen.get() != item.gen),
                        "preview" to item.isPreview,
                    ),
                )
            }
            return
        }
        val enginePkg = candidates[index]
        try {
            var created: TextToSpeech? = null
            val listener = TextToSpeech.OnInitListener { status ->
                if (disposed) {
                    try { created?.shutdown() } catch (_: Exception) {}
                    return@OnInitListener
                }
                if (status == TextToSpeech.SUCCESS) {
                    val readyEngine = created ?: tts
                    tts = readyEngine
                    activeEngineName = enginePkg ?: readyEngine?.defaultEngine ?: "default"
                    ttsReady = true
                    ttsInitInProgress = false
                    Log.i(TAG, "Fallback TTS ready using engine=$activeEngineName")
                    readyEngine?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                        override fun onStart(utteranceId: String?) {
                            val id = utteranceId.orEmpty()
                            val meta = utteranceMeta[id]
                            if (meta != null && meta.allowBargeIn && speakGen.get() == meta.gen) {
                                startBargeInMonitor(meta.gen)
                            }
                            emitEvent(
                                "start",
                                mapOf(
                                    "id" to id,
                                    "preview" to (meta?.isPreview == true),
                                ),
                            )
                        }

                        override fun onDone(utteranceId: String?) {
                            val id = utteranceId.orEmpty()
                            val meta = utteranceMeta.remove(id)
                            stopBargeInMonitor()
                            emitEvent(
                                "done",
                                mapOf(
                                    "id" to id,
                                    "preview" to (meta?.isPreview == true),
                                    "cancelled" to (meta != null && speakGen.get() != meta.gen),
                                ),
                            )
                        }

                        override fun onStop(utteranceId: String?, interrupted: Boolean) {
                            val id = utteranceId.orEmpty()
                            val meta = utteranceMeta.remove(id)
                            stopBargeInMonitor()
                            emitEvent(
                                "done",
                                mapOf(
                                    "id" to id,
                                    "preview" to (meta?.isPreview == true),
                                    "cancelled" to true,
                                ),
                            )
                        }

                        @Deprecated("Deprecated in Java")
                        override fun onError(utteranceId: String?) {
                            val id = utteranceId.orEmpty()
                            val meta = utteranceMeta.remove(id)
                            stopBargeInMonitor()
                            emitEvent(
                                "done",
                                mapOf(
                                    "id" to id,
                                    "error" to true,
                                    "preview" to (meta?.isPreview == true),
                                    "cancelled" to (meta != null && speakGen.get() != meta.gen),
                                ),
                            )
                        }

                        override fun onError(utteranceId: String?, errorCode: Int) {
                            val id = utteranceId.orEmpty()
                            val meta = utteranceMeta.remove(id)
                            stopBargeInMonitor()
                            emitEvent(
                                "done",
                                mapOf(
                                    "id" to id,
                                    "error" to true,
                                    "preview" to (meta?.isPreview == true),
                                    "cancelled" to (meta != null && speakGen.get() != meta.gen),
                                ),
                            )
                        }

                        override fun onRangeStart(utteranceId: String?, start: Int, end: Int, frame: Int) {
                            val id = utteranceId.orEmpty()
                            val meta = utteranceMeta[id]
                            emitEvent(
                                "pulse",
                                mapOf(
                                    "id" to id,
                                    "level" to 0.78,
                                    "preview" to (meta?.isPreview == true),
                                ),
                            )
                        }
                    })
                    val drained = drainPendingSpeaks()
                    for (item in drained) {
                        if (speakGen.get() == item.gen && !disposed) {
                            speakWithSystemTts(
                                text = item.text,
                                language = item.language,
                                rate = item.rate,
                                flush = item.flush,
                                voiceOverride = item.voiceOverride,
                                allowBargeIn = item.allowBargeIn,
                                isPreview = item.isPreview,
                                gen = item.gen,
                            )
                        }
                    }
                } else {
                    Log.w(TAG, "TTS init failed for engine=${enginePkg ?: "default"} (status=$status), trying fallback")
                    val failed = created ?: tts
                    if (tts === failed) tts = null
                    ttsReady = false
                    mainHandler.post {
                        try { failed?.shutdown() } catch (_: Exception) {}
                        tryInitEngine(candidates, index + 1)
                    }
                }
            }
            created = if (enginePkg == null) {
                TextToSpeech(context.applicationContext, listener)
            } else {
                TextToSpeech(context.applicationContext, listener, enginePkg)
            }
            tts = created
        } catch (e: Exception) {
            Log.w(TAG, "TTS init threw for engine=${enginePkg ?: "default"}: ${e.message}")
            tts = null
            ttsReady = false
            mainHandler.post {
                tryInitEngine(candidates, index + 1)
            }
        }
    }

    private fun drainPendingSpeaks(): List<PendingSpeak> = synchronized(pendingLock) {
        if (pendingSpeaks.isEmpty()) return emptyList()
        val copy = ArrayList<PendingSpeak>(pendingSpeaks.size)
        while (pendingSpeaks.isNotEmpty()) {
            copy.add(pendingSpeaks.removeFirst())
        }
        copy
    }

    private fun pickBestSystemVoice(engine: TextToSpeech, locale: Locale, voiceId: String): Voice? {
        return try {
            val all = engine.voices ?: return null
            val targetLang = locale.language.lowercase()
            val targetCountry = locale.country.lowercase()
            val wantMale = voiceId.startsWith("M", ignoreCase = true)
            val allMatching = all.filter { v ->
                v.locale.language.equals(targetLang, ignoreCase = true) &&
                    !(v.features?.contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED) ?: false)
            }
            if (allMatching.isEmpty()) return null
            val offlineMatching = allMatching.filter { !it.isNetworkConnectionRequired }
            val pool = if (offlineMatching.isNotEmpty()) offlineMatching else allMatching
            pool.maxByOrNull { v ->
                var score = v.quality
                val name = v.name.lowercase()
                if (!v.isNetworkConnectionRequired) score += 200
                if (targetCountry.isNotEmpty() && v.locale.country.equals(targetCountry, ignoreCase = true)) {
                    score += 120
                }
                if (name.contains("local")) score += 80
                if (name.contains("neural") || name.contains("wavenet") || name.contains("studio")) score += 100
                // Google TTS French/English voice gender hints (frb/frd/vlf male vs fra/frc/frx female)
                val looksMale = name.contains("-frb-") || name.contains("-frd-") || name.contains("-tpd-") ||
                    name.contains("-iom-") || name.contains("-tpf-") || name.contains("male")
                if (wantMale == looksMale) score += 45
                score
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun hasExternalHeadsetConnected(am: AudioManager): Boolean {
        return try {
            val outputs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            outputs.any { dev ->
                when (dev.type) {
                    AudioDeviceInfo.TYPE_WIRED_HEADSET,
                    AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
                    AudioDeviceInfo.TYPE_USB_HEADSET,
                    AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
                    AudioDeviceInfo.TYPE_BLUETOOTH_A2DP -> true
                    else -> Build.VERSION.SDK_INT >= 31 && (
                        dev.type == AudioDeviceInfo.TYPE_BLE_HEADSET ||
                            dev.type == AudioDeviceInfo.TYPE_BLE_SPEAKER
                        )
                }
            }
        } catch (_: Exception) {
            false
        }
    }

    private fun findPreferredOutputDevice(am: AudioManager): AudioDeviceInfo? {
        if (Build.VERSION.SDK_INT < 23) return null
        return try {
            val wantType = if (speakerphoneEnabled && !hasExternalHeadsetConnected(am)) {
                AudioDeviceInfo.TYPE_BUILTIN_SPEAKER
            } else if (!speakerphoneEnabled && !hasExternalHeadsetConnected(am)) {
                AudioDeviceInfo.TYPE_BUILTIN_EARPIECE
            } else {
                return null
            }
            am.getDevices(AudioManager.GET_DEVICES_OUTPUTS).firstOrNull { it.type == wantType }
        } catch (_: Exception) {
            null
        }
    }

    private fun applyPreferredDeviceToTrack(track: AudioTrack?) {
        if (track == null || Build.VERSION.SDK_INT < 23) return
        val am = audioManager ?: return
        try {
            track.preferredDevice = findPreferredOutputDevice(am)
        } catch (_: Exception) {}
    }

    /**
     * Routes Tarkh Voice for full 44.1 kHz Hi-Fi studio output on loudspeaker/headset:
     * - Loudspeaker & headset: stays in `AudioManager.MODE_NORMAL` + `USAGE_MEDIA` so Samsung/OEM
     *   Audio HALs NEVER apply their 16 kHz narrowband VoIP telephony DSP compressor to 44.1 kHz
     *   neural voices (and never lock/zero `AudioRecord` mic capture after speech ends!).
     * - Private handset earpiece (`speakerphoneEnabled == false` without headset): cleanly switches
     *   to `MODE_IN_COMMUNICATION` + `TYPE_BUILTIN_EARPIECE` + `USAGE_VOICE_COMMUNICATION`.
     */
    private fun applyAudioRouting(active: Boolean, force: Boolean = false) {
        val am = audioManager ?: return
        try {
            val headsetConnected = hasExternalHeadsetConnected(am)
            val needEarpieceCommMode = active && !speakerphoneEnabled && !headsetConnected
            if (!needEarpieceCommMode) {
                if (audioRouteActive || force || am.mode == AudioManager.MODE_IN_COMMUNICATION) {
                    audioRouteActive = false
                    if (Build.VERSION.SDK_INT >= 31) {
                        try { am.clearCommunicationDevice() } catch (_: Exception) {}
                    }
                    @Suppress("DEPRECATION")
                    try { am.isSpeakerphoneOn = false } catch (_: Exception) {}
                    try { am.mode = AudioManager.MODE_NORMAL } catch (_: Exception) {}
                    synchronized(trackLock) {
                        applyPreferredDeviceToTrack(activeTrack)
                    }
                    Log.i(TAG, "Audio routing updated: Hi-Fi MODE_NORMAL (speakerphone=$speakerphoneEnabled headset=$headsetConnected)")
                }
                return
            }
            if (audioRouteActive && !force && am.mode == AudioManager.MODE_IN_COMMUNICATION) {
                return
            }
            audioRouteActive = true
            am.mode = AudioManager.MODE_IN_COMMUNICATION
            if (Build.VERSION.SDK_INT >= 31) {
                val devs = am.availableCommunicationDevices
                val earpiece = devs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_EARPIECE }
                if (earpiece != null) {
                    am.setCommunicationDevice(earpiece)
                } else {
                    am.clearCommunicationDevice()
                }
            }
            @Suppress("DEPRECATION")
            am.isSpeakerphoneOn = false
            synchronized(trackLock) {
                applyPreferredDeviceToTrack(activeTrack)
            }
            Log.i(TAG, "Audio routing updated: private earpiece MODE_IN_COMMUNICATION")
        } catch (e: Exception) {
            Log.w(TAG, "applyAudioRouting failed: ${e.message}")
        }
    }

    private fun audioAttributesFor(allowBargeIn: Boolean): AudioAttributes {
        // Only use VOICE_COMMUNICATION for private handset earpiece mode; loudspeaker & headset
        // always use Hi-Fi USAGE_MEDIA so 44.1 kHz neural voices play at full studio bandwidth
        // without Samsung/OEM 16 kHz VoIP telephony compression or distortion.
        val am = audioManager
        val headsetConnected = am != null && hasExternalHeadsetConnected(am)
        val usage = if (!speakerphoneEnabled && !headsetConnected) {
            AudioAttributes.USAGE_VOICE_COMMUNICATION
        } else {
            AudioAttributes.USAGE_MEDIA
        }
        return AudioAttributes.Builder()
            .setUsage(usage)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build()
    }

    private fun offerPlaybackItem(item: PlaybackItem, gen: Long): Boolean {
        while (!disposed && !pcmStopFlag.get() && speakGen.get() == gen) {
            try {
                if (playQueue.offer(item, 40L, TimeUnit.MILLISECONDS)) {
                    return true
                }
            } catch (_: InterruptedException) {
                return false
            }
        }
        return false
    }

    fun setDucking(enabled: Boolean) {
        val changed = (ducked != enabled)
        ducked = enabled
        if (!enabled) {
            duckPauseLock.withLock {
                duckResumedCond.signalAll()
            }
        }
        val targetVol = if (enabled) DUCK_VOLUME else 1.0f
        val myRamp = duckRampGen.incrementAndGet()
        if (!changed) {
            currentVolume = targetVol
            synchronized(trackLock) {
                try { activeTrack?.setVolume(targetVol) } catch (_: Exception) {}
            }
            return
        }
        try {
            volumeExec.execute {
                val startVol = currentVolume
                val steps = 6
                for (i in 1..steps) {
                    if (disposed || duckRampGen.get() != myRamp) return@execute
                    val frac = i.toFloat() / steps.toFloat()
                    val vol = startVol + (targetVol - startVol) * frac
                    currentVolume = vol
                    synchronized(trackLock) {
                        try { activeTrack?.setVolume(vol) } catch (_: Exception) {}
                    }
                    try { Thread.sleep(15L) } catch (_: InterruptedException) { return@execute }
                }
                currentVolume = targetVol
            }
        } catch (_: Exception) {
            currentVolume = targetVol
            synchronized(trackLock) {
                try { activeTrack?.setVolume(targetVol) } catch (_: Exception) {}
            }
        }
        emitEvent("duckState", mapOf("ducked" to enabled))
    }

    private fun startPlaybackWorker() {
        playExec.execute {
            try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_AUDIO) } catch (_: Exception) {}
            var track: AudioTrack? = null
            var trackGen = -1L
            var trackRate = 0
            var trackBargeIn = false
            var writtenFrames = 0L
            var bargeInRunning = false
            var idleSinceMs = 0L

            fun closeTrack(drain: Boolean, expectedGen: Long) {
                val tr = track ?: return
                try {
                    if (drain && !pcmStopFlag.get() && speakGen.get() == expectedGen && !disposed && writtenFrames > 0L) {
                        val deadline = SystemClock.elapsedRealtime() + 550L
                        while (
                            SystemClock.elapsedRealtime() < deadline &&
                            !pcmStopFlag.get() &&
                            speakGen.get() == expectedGen &&
                            !disposed
                        ) {
                            val played = try { tr.playbackHeadPosition.toLong() and 0xFFFFFFFFL } catch (_: Exception) { writtenFrames }
                            if (played >= writtenFrames) break
                            try { Thread.sleep(15L) } catch (_: InterruptedException) { break }
                        }
                    } else {
                        try { tr.pause() } catch (_: Exception) {}
                        try { tr.flush() } catch (_: Exception) {}
                    }
                } catch (_: Exception) {}
                synchronized(trackLock) {
                    if (activeTrack === tr) activeTrack = null
                }
                try { tr.stop() } catch (_: Exception) {}
                try { tr.release() } catch (_: Exception) {}
                track = null
                trackGen = -1L
                writtenFrames = 0L
                idleSinceMs = 0L
                currentPlaybackRms = 0.0
                if (bargeInRunning) {
                    bargeInRunning = false
                    if (!bargeInCapturingSpeech) {
                        stopBargeInMonitor()
                    }
                }
            }

            fun openTrack(sampleRate: Int, gen: Long, allowBargeIn: Boolean): AudioTrack {
                val minBuf = AudioTrack.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_OUT_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                ).coerceAtLeast(4096)
                val builder = AudioTrack.Builder()
                    .setAudioAttributes(audioAttributesFor(allowBargeIn))
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(sampleRate)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build(),
                    )
                    .setBufferSizeInBytes(minBuf)
                    .setTransferMode(AudioTrack.MODE_STREAM)
                if (Build.VERSION.SDK_INT >= 26) {
                    builder.setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
                }
                val tr = builder.build()
                applyPreferredDeviceToTrack(tr)
                val initVol = if (ducked) DUCK_VOLUME else 1.0f
                currentVolume = initVol
                try { tr.setVolume(initVol) } catch (_: Exception) {}
                synchronized(trackLock) {
                    activeTrack = tr
                }
                tr.play()
                track = tr
                trackGen = gen
                trackRate = sampleRate
                trackBargeIn = allowBargeIn
                writtenFrames = 0L
                idleSinceMs = 0L
                return tr
            }

            while (!disposed) {
                val item = try {
                    playQueue.poll(180L, TimeUnit.MILLISECONDS)
                } catch (_: InterruptedException) {
                    break
                }
                if (item == null) {
                    if (track != null) {
                        val nowMs = SystemClock.elapsedRealtime()
                        if (idleSinceMs == 0L) idleSinceMs = nowMs
                        val synthBusySameGen = activeSynthTasks.get() > 0 &&
                            trackGen == speakGen.get() &&
                            !pcmStopFlag.get() &&
                            (nowMs - idleSinceMs) < 3600L
                        if (!synthBusySameGen) {
                            closeTrack(drain = true, expectedGen = trackGen)
                        }
                    }
                    continue
                }
                idleSinceMs = 0L
                val stale = item.gen != speakGen.get() || pcmStopFlag.get() || disposed
                if (stale) {
                    if (track != null) closeTrack(drain = false, expectedGen = trackGen)
                    if (item is PlaybackItem.Done) {
                        emitEvent("done", mapOf("id" to item.id, "cancelled" to true, "preview" to item.isPreview))
                    }
                    continue
                }
                when (item) {
                    is PlaybackItem.Prepare -> {
                        try {
                            val needsNew = track == null ||
                                trackGen != item.gen ||
                                trackRate != item.sampleRate ||
                                trackBargeIn != item.allowBargeIn
                            if (needsNew) {
                                if (track != null) {
                                    closeTrack(drain = false, expectedGen = trackGen)
                                }
                                openTrack(item.sampleRate, item.gen, item.allowBargeIn)
                            }
                        } catch (_: Exception) {
                            closeTrack(drain = false, expectedGen = item.gen)
                        }
                    }
                    is PlaybackItem.Start -> {
                        if (item.allowBargeIn) {
                            val keepCapturingThinkingMonitor = bargeInCapturingSpeech &&
                                bargeInActiveForGen == item.gen &&
                                !bargeInStopFlag.get()
                            if (keepCapturingThinkingMonitor) {
                                // User is already mid-sentence adding context while TTS began:
                                // keep the active capture alive and keep TTS softly ducked!
                                bargeInRunning = true
                                bargeInSpeakingMode = true
                            } else if (!bargeInRunning) {
                                bargeInRunning = true
                                startBargeInMonitor(item.gen, speakingMode = true)
                            }
                        } else {
                            // Always close any prior thinking monitor when barge-in is disabled (e.g. mic muted!)
                            bargeInRunning = false
                            stopBargeInMonitor()
                        }
                        emitEvent("start", mapOf("id" to item.id, "preview" to item.isPreview))
                    }
                    is PlaybackItem.PcmChunk -> {
                        try {
                            val needsNew = track == null ||
                                trackGen != item.gen ||
                                trackRate != item.sampleRate ||
                                trackBargeIn != item.allowBargeIn
                            val tr = if (needsNew) {
                                if (track != null) {
                                    closeTrack(drain = (trackGen == item.gen), expectedGen = trackGen)
                                }
                                openTrack(item.sampleRate, item.gen, item.allowBargeIn)
                            } else {
                                track!!
                            }
                            val pcmBytes = item.pcm
                            val chunkBytes = (item.sampleRate / 50) * 2 // ~20 ms slices for <15 ms instant stop
                            var off = 0
                            var lastLevelEmitMs = 0L
                            while (
                                off < pcmBytes.size &&
                                !pcmStopFlag.get() &&
                                speakGen.get() == item.gen &&
                                !disposed
                            ) {
                                val len = minOf(chunkBytes, pcmBytes.size - off)
                                val nowMs = SystemClock.elapsedRealtime()
                                if (nowMs - lastLevelEmitMs >= 40L) {
                                    lastLevelEmitMs = nowMs
                                    var sumSq = 0.0
                                    val samples = len / 2
                                    for (i in 0 until samples) {
                                        val lo = pcmBytes[off + i * 2].toInt() and 0xFF
                                        val hi = pcmBytes[off + i * 2 + 1].toInt()
                                        val s = ((hi shl 8) or lo).toShort().toDouble() / 32768.0
                                        sumSq += s * s
                                    }
                                    val rms = if (samples > 0) sqrt(sumSq / samples) else 0.0
                                    currentPlaybackRms = rms
                                    val norm = (rms * 3.8).coerceIn(0.0, 1.0)
                                    emitEvent("level", mapOf("level" to norm, "preview" to item.isPreview))
                                }
                                val written = tr.write(pcmBytes, off, len)
                                if (written <= 0) break
                                off += written
                                writtenFrames += (written / 2).toLong()
                            }
                        } catch (_: Exception) {
                            closeTrack(drain = false, expectedGen = item.gen)
                        }
                    }
                    is PlaybackItem.Done -> {
                        val nextSameGen = playQueue.peek()?.gen == item.gen
                        if (!nextSameGen && track != null && trackGen == item.gen) {
                            // Drain hardware buffer cleanly before signalling completion so the last
                            // syllables never clip and mic doesn't reopen while speaker is still active.
                            val tr = track!!
                            val deadline = SystemClock.elapsedRealtime() + 550L
                            while (
                                SystemClock.elapsedRealtime() < deadline &&
                                !pcmStopFlag.get() &&
                                speakGen.get() == item.gen &&
                                !disposed &&
                                playQueue.peek()?.gen != item.gen
                            ) {
                                val played = try { tr.playbackHeadPosition.toLong() and 0xFFFFFFFFL } catch (_: Exception) { writtenFrames }
                                if (played >= writtenFrames) break
                                try { Thread.sleep(15L) } catch (_: InterruptedException) { break }
                            }
                            if (item.isPreview) {
                                closeTrack(drain = false, expectedGen = item.gen)
                            }
                            currentPlaybackRms = 0.0
                        }
                        val cancelled = item.cancelled || speakGen.get() != item.gen || pcmStopFlag.get() || disposed
                        emitEvent("done", mapOf("id" to item.id, "cancelled" to cancelled, "preview" to item.isPreview))
                    }
                }
            }
            closeTrack(drain = false, expectedGen = -1L)
        }
    }

    private fun speakInternal(
        text: String,
        language: String,
        rate: Float,
        flush: Boolean,
        voiceOverride: String?,
        allowBargeIn: Boolean,
        isPreview: Boolean,
    ) {
        val voiceId = voiceOverride ?: selectedVoiceId
        val useSupertonic = !voiceId.equals("system", ignoreCase = true) &&
            supertonic.isInstalled() &&
            SupertonicTts.normalizeLangCode(language) != null

        val gen = if (flush) {
            stopAll()
            pcmStopFlag.set(false)
            speakGen.get()
        } else {
            pcmStopFlag.set(false)
            speakGen.get()
        }
        if (language.isNotBlank()) activeLanguage = language
        if (!isPreview) {
            synchronized(spokenContextLock) {
                if (spokenContextBuf.isNotEmpty()) spokenContextBuf.append(' ')
                spokenContextBuf.append(text)
                if (spokenContextBuf.length > 2400) {
                    spokenContextBuf.delete(0, spokenContextBuf.length - 2400)
                }
            }
        }
        applyAudioRouting(active = true)

        if (useSupertonic) {
            val id = "tarkh_st_${nextUttId.getAndIncrement()}"
            val speakQueuedAtMs = SystemClock.elapsedRealtime()
            val isFirstForGen = lastSynthGen.getAndSet(gen) != gen
            if (isFirstForGen) {
                synthSeqInGen.set(0)
            }
            val callChunkSeq = synthSeqInGen.getAndIncrement()
            activeSynthTasks.incrementAndGet()
            synthExec.execute {
                try {
                    try { android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_AUDIO) } catch (_: Exception) {}
                    if (speakGen.get() != gen || pcmStopFlag.get() || disposed) {
                        emitEvent("done", mapOf("id" to id, "cancelled" to true, "preview" to isPreview))
                        return@execute
                    }
                    val chunks = supertonic.splitForStreaming(
                        rawText = text,
                        rawLanguage = language,
                        fastFirstChunk = isFirstForGen,
                        chunkSeqIndex = callChunkSeq,
                    )
                    if (chunks.isEmpty()) {
                        emitEvent("done", mapOf("id" to id, "preview" to isPreview))
                        return@execute
                    }
                    var started = false
                    var failed = false
                    for ((idx, chunk) in chunks.withIndex()) {
                        if (speakGen.get() != gen || pcmStopFlag.get() || disposed) break
                        // Cooperative Soft-Duck Synth Pause: while the user is actively speaking
                        // an addition over ducked audio, pause synthesizing FUTURE chunks so Whisper
                        // immediately gets full uncontested CPU cores, while current AudioTrack keeps
                        // playing softly at 0.15x! Resumes in < 1 ms on unduck or cancels on stopAll().
                        if (!isPreview && ducked) {
                            val pauseDeadline = SystemClock.elapsedRealtime() + 10_000L
                            duckPauseLock.withLock {
                                while (
                                    ducked &&
                                    speakGen.get() == gen &&
                                    !pcmStopFlag.get() &&
                                    !disposed &&
                                    SystemClock.elapsedRealtime() < pauseDeadline
                                ) {
                                    try {
                                        duckResumedCond.await(120L, TimeUnit.MILLISECONDS)
                                    } catch (_: InterruptedException) {
                                        break
                                    }
                                }
                            }
                            if (speakGen.get() != gen || pcmStopFlag.get() || disposed) break
                        }
                        // Pre-open & route AudioTrack on playExec IN PARALLEL with Chunk #0 ONNX synthesis
                        // (-40 to -80 ms first-audio latency, zero idle AudioTrack open during mic capture!).
                        if (isFirstForGen && idx == 0) {
                            offerPlaybackItem(
                                PlaybackItem.Prepare(SupertonicTts.SAMPLE_RATE, gen, allowBargeIn),
                                gen,
                            )
                        }
                        // First spoken micro-phrase uses 4 flow-matching steps (~20% faster voice onset
                        // with studio-clean prosody); pipelined chunks #2+ use full 5 steps.
                        val steps = if (isFirstForGen && idx == 0 && !isPreview && chunk.length <= 56) 4 else 5
                        val pcm = supertonic.synthesizeChunkPcm16(
                            rawText = chunk,
                            rawLanguage = language,
                            voiceId = voiceId,
                            speed = rate.coerceIn(0.85f, 1.35f),
                            steps = steps,
                            activeGen = speakGen,
                            expectedGen = gen,
                        )
                        if (pcm == null || pcm.size < 2) {
                            if (speakGen.get() == gen && !pcmStopFlag.get()) {
                                failed = true
                            }
                            break
                        }
                        if (!started) {
                            started = true
                            val firstAudioMs = SystemClock.elapsedRealtime() - speakQueuedAtMs
                            Log.i(TAG, "Supertonic first-audio ready in ${firstAudioMs}ms (seq=$callChunkSeq, steps=$steps, chars=${chunk.length})")
                            if (!offerPlaybackItem(PlaybackItem.Start(id, gen, allowBargeIn, isPreview), gen)) {
                                break
                            }
                        }
                        if (!offerPlaybackItem(
                                PlaybackItem.PcmChunk(pcm, SupertonicTts.SAMPLE_RATE, gen, allowBargeIn, isPreview),
                                gen,
                            )
                        ) {
                            break
                        }
                    }
                    val cancelled = speakGen.get() != gen || pcmStopFlag.get() || disposed
                    if (failed && !started && !cancelled) {
                        mainHandler.post {
                            if (speakGen.get() == gen && !disposed) {
                                speakWithSystemTts(
                                    text = text,
                                    language = language,
                                    rate = rate,
                                    flush = false,
                                    voiceOverride = voiceId,
                                    allowBargeIn = allowBargeIn,
                                    isPreview = isPreview,
                                    gen = gen,
                                )
                            }
                        }
                    } else if (started && !cancelled) {
                        offerPlaybackItem(PlaybackItem.Done(id, gen, cancelled = false, isPreview = isPreview), gen)
                    } else {
                        emitEvent("done", mapOf("id" to id, "cancelled" to cancelled, "preview" to isPreview))
                    }
                } catch (t: Throwable) {
                    Log.e(TAG, "Supertonic synthExec error: ${t.javaClass.simpleName}: ${t.message}")
                    if (speakGen.get() == gen && !disposed) {
                        mainHandler.post {
                            if (speakGen.get() == gen && !disposed) {
                                speakWithSystemTts(
                                    text = text,
                                    language = language,
                                    rate = rate,
                                    flush = false,
                                    voiceOverride = voiceId,
                                    allowBargeIn = allowBargeIn,
                                    isPreview = isPreview,
                                    gen = gen,
                                )
                            }
                        }
                    }
                } finally {
                    activeSynthTasks.decrementAndGet()
                }
            }
            return
        }

        speakWithSystemTts(
            text = text,
            language = language,
            rate = rate,
            flush = flush,
            voiceOverride = voiceOverride,
            allowBargeIn = allowBargeIn,
            isPreview = isPreview,
            gen = gen,
        )
    }

    private fun speakWithSystemTts(
        text: String,
        language: String,
        rate: Float,
        flush: Boolean,
        voiceOverride: String?,
        allowBargeIn: Boolean,
        isPreview: Boolean,
        gen: Long,
    ) {
        if (flush) stopPcm()
        ensureTts()
        val engine = tts
        if (!ttsReady || engine == null) {
            synchronized(pendingLock) {
                if (flush) pendingSpeaks.clear()
                pendingSpeaks.addLast(
                    PendingSpeak(
                        text = text,
                        language = language,
                        rate = rate,
                        flush = flush,
                        voiceOverride = voiceOverride,
                        allowBargeIn = allowBargeIn,
                        isPreview = isPreview,
                        gen = gen,
                    ),
                )
            }
            return
        }
        try {
            try {
                engine.setAudioAttributes(audioAttributesFor(allowBargeIn))
            } catch (_: Exception) {}
            val locale = Locale.forLanguageTag(language.replace('_', '-'))
            var configured = false
            if (locale.language.isNotEmpty()) {
                val bestVoice = pickBestSystemVoice(engine, locale, voiceOverride ?: selectedVoiceId)
                if (bestVoice != null) {
                    configured = engine.setVoice(bestVoice) == TextToSpeech.SUCCESS
                }
                if (!configured) {
                    val avail = engine.isLanguageAvailable(locale)
                    if (avail >= TextToSpeech.LANG_AVAILABLE) {
                        configured = engine.setLanguage(locale) >= TextToSpeech.LANG_AVAILABLE
                    }
                }
                if (!configured) {
                    val base = Locale(locale.language)
                    if (engine.isLanguageAvailable(base) >= TextToSpeech.LANG_AVAILABLE) {
                        configured = engine.setLanguage(base) >= TextToSpeech.LANG_AVAILABLE
                    }
                }
            }
            if (!configured) {
                // Graceful fallback to phone's default locale or US English so TTS never fails silently
                val fallbacks = listOf(Locale.getDefault(), Locale.US)
                for (fb in fallbacks) {
                    if (engine.isLanguageAvailable(fb) >= TextToSpeech.LANG_AVAILABLE) {
                        engine.setLanguage(fb)
                        break
                    }
                }
            }
            engine.setSpeechRate(rate)
            val id = "tarkh_utt_${nextUttId.getAndIncrement()}"
            utteranceMeta[id] = UtteranceMeta(
                allowBargeIn = allowBargeIn,
                isPreview = isPreview,
                gen = gen,
            )
            val mode = if (flush) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
            val rc = engine.speak(text, mode, null, id)
            if (rc == TextToSpeech.ERROR) {
                utteranceMeta.remove(id)
                emitEvent("done", mapOf("id" to id, "error" to true, "preview" to isPreview))
            }
        } catch (_: Exception) {
            emitEvent("done", mapOf("error" to true, "preview" to isPreview))
        }
    }

    private fun playPcm16(pcmBytes: ByteArray, sampleRate: Int, flush: Boolean, allowBargeIn: Boolean) {
        val gen = if (flush) {
            stopAll()
            pcmStopFlag.set(false)
            speakGen.get()
        } else {
            pcmStopFlag.set(false)
            speakGen.get()
        }
        applyAudioRouting(active = true)
        synthExec.execute {
            if (speakGen.get() != gen || pcmStopFlag.get() || disposed) {
                emitEvent("done", mapOf("id" to "pcm", "cancelled" to true))
                return@execute
            }
            if (!offerPlaybackItem(PlaybackItem.Start("pcm", gen, allowBargeIn, isPreview = false), gen)) {
                emitEvent("done", mapOf("id" to "pcm", "cancelled" to true))
                return@execute
            }
            val queued = offerPlaybackItem(
                PlaybackItem.PcmChunk(pcmBytes, sampleRate, gen, allowBargeIn, isPreview = false),
                gen,
            )
            if (queued) {
                offerPlaybackItem(PlaybackItem.Done("pcm", gen, cancelled = false, isPreview = false), gen)
            } else {
                emitEvent("done", mapOf("id" to "pcm", "cancelled" to true))
            }
        }
    }

    /**
     * Soft-Duck & Word-Verified Voice Barge-In / Additive Continuation Monitor:
     * - Smoothly ducks TTS volume to 0.15x on user voice onset while keeping the mic wide open
     *   and streaming live rolling Whisper partials to the UI.
     * - If the spoken words match an explicit stop command (`StopWordDetector`), cuts audio and/or
     *   generation immediately as before.
     * - If the audio was just a cough, room click, silence, or speaker self-echo, cleanly unducks
     *   volume back to 1.0x so playback continues uninterrupted.
     * - If the user speaks a real conversational continuation, captures their complete sentence
     *   with adaptive EOU turn-taking and hands the full transcript to Flutter (`mode="continuation"`)
     *   so context is gracefully merged or appended without dropping a single syllable!
     */
    private fun startBargeInMonitor(gen: Long, speakingMode: Boolean = true) {
        // Always stop any earlier monitor first so a stale monitor can NEVER leak across turns!
        stopBargeInMonitor()
        if (disposed) return
        val stt = neuralStt
        // Require offline Whisper NeuralStt for word verification: NEVER cut blindly on raw RMS noise!
        if (stt == null || !stt.isInstalled()) return
        if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            return
        }
        val am = audioManager
        val headsetConnected = am != null && hasExternalHeadsetConnected(am)
        val earpieceMode = !speakerphoneEnabled && !headsetConnected
        if (speakingMode && earpieceMode && !AcousticEchoCanceler.isAvailable()) return

        val myMonitorGen = bargeInGen.incrementAndGet()
        bargeInActiveForGen = gen
        bargeInSpeakingMode = speakingMode
        bargeInCapturingSpeech = false
        bargeInStopFlag.set(false)
        bargeInExec.execute {
            if (disposed || bargeInStopFlag.get() || bargeInGen.get() != myMonitorGen || speakGen.get() != gen) {
                return@execute
            }
            var record: AudioRecord? = null
            var aec: AcousticEchoCanceler? = null
            var ns: NoiseSuppressor? = null
            var matchedStop: StopWordDetector.Match? = null
            var matchedTranscript = ""
            var matchedContinuation: String? = null
            var matchedClipMs = 0L
            var matchedSttMs = 0L
            val earlyStopRef = AtomicReference<Pair<StopWordDetector.Match, String>?>(null)
            val partialInFlight = AtomicBoolean(false)
            val partialCancelFlag = AtomicBoolean(false)
            val clipSeq = AtomicLong(0L)
            val latestPartial = AtomicReference("")

            try {
                val sampleRate = 16000
                val minBuf = AudioRecord.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                ).coerceAtLeast(4096)
                val source = if (speakingMode && earpieceMode) {
                    MediaRecorder.AudioSource.VOICE_COMMUNICATION
                } else {
                    MediaRecorder.AudioSource.MIC
                }
                record = AudioRecord(
                    source,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    minBuf * 2,
                )
                if (record.state != AudioRecord.STATE_INITIALIZED) return@execute
                try {
                    if (NoiseSuppressor.isAvailable()) {
                        ns = NoiseSuppressor.create(record.audioSessionId)?.apply { enabled = true }
                    }
                } catch (_: Exception) {}
                if (speakingMode && earpieceMode) {
                    aec = try {
                        AcousticEchoCanceler.create(record.audioSessionId)?.also { it.enabled = true }
                    } catch (_: Exception) {
                        null
                    }
                    if (aec == null || !aec.enabled) return@execute
                }
                synchronized(recordLock) {
                    if (bargeInStopFlag.get() || bargeInGen.get() != myMonitorGen || speakGen.get() != gen) {
                        return@execute
                    }
                    activeRecord = record
                }
                record.startRecording()

                val buf = ShortArray(800) // 50 ms frames at 16 kHz
                val preRollCap = 6400 // 400 ms circular pre-roll so opening syllables are intact
                val preRoll = ShortArray(preRollCap)
                var prePos = 0
                var preFilled = 0

                val maxClipSamples = sampleRate * 12 // up to 12 s for full conversational continuations
                val minClipSamples = sampleRate * 5 / 10 // 0.50 s minimum speech window
                var clipBuf = ShortArray(sampleRate * 4)
                var clipLen = 0
                fun appendClip(src: ShortArray, off: Int, len: Int) {
                    val toCopy = minOf(len, maxClipSamples - clipLen)
                    if (toCopy <= 0) return
                    if (clipLen + toCopy > clipBuf.size) {
                        val nextSize = minOf(maxClipSamples, maxOf(clipBuf.size * 2, clipLen + toCopy))
                        clipBuf = clipBuf.copyOf(nextSize)
                    }
                    System.arraycopy(src, off, clipBuf, clipLen, toCopy)
                    clipLen += toCopy
                }

                var recordingClip = false
                var clipStartMs = 0L
                var clipQuietMs = 0L
                var lastLoudMs = 0L
                var lastPartialAtMs = 0L
                var lastPartialClipLen = 0
                var lastLevelEmitMs = 0L
                var playbackRmsEnvelope = 0.0

                val startedAt = SystemClock.elapsedRealtime()
                var noiseFloor = if (speakingMode && speakerphoneEnabled && !headsetConnected) 0.048 else 0.014
                // Auto-calibrated loudspeaker self-echo floor: prevents Tarkh's own speaker output
                // from repeatedly ducking TTS and stealing 6 CPU cores for Whisper verification!
                var learnedEchoFloor = 0.0
                var loudFrames = 0
                var lastVerifyAtMs = 0L

                while (
                    !disposed &&
                    !bargeInStopFlag.get() &&
                    bargeInGen.get() == myMonitorGen &&
                    speakGen.get() == gen
                ) {
                    earlyStopRef.get()?.let { (earlyMatch, earlyHeard) ->
                        matchedStop = earlyMatch
                        matchedTranscript = earlyHeard
                        break
                    }
                    val read = record.read(buf, 0, buf.size)
                    if (read <= 0) break
                    var sumSq = 0.0
                    for (i in 0 until read) {
                        val s = buf[i].toDouble() / 32768.0
                        sumSq += s * s
                    }
                    val rms = sqrt(sumSq / read)
                    val now = SystemClock.elapsedRealtime()
                    val elapsed = now - startedAt
                    val liveSpeaking = bargeInSpeakingMode
                    val loudspeakerMode = liveSpeaking && speakerphoneEnabled && !headsetConnected
                    // Decaying acoustic reverb envelope (~350 ms tail) so brief inter-syllable dips
                    // in TTS playback never drop the loudspeaker self-echo guard to 0.
                    playbackRmsEnvelope = maxOf(currentPlaybackRms, playbackRmsEnvelope * 0.84)
                    val graceMs = if (loudspeakerMode) 600L else if (liveSpeaking) 300L else 350L
                    val minFloor = if (loudspeakerMode) 0.145 else if (liveSpeaking) 0.030 else 0.048
                    val floorMult = if (loudspeakerMode) 2.15 else 2.45
                    val triggerFrames = if (loudspeakerMode) 5 else if (liveSpeaking) 3 else 4
                    val echoCooldownMs = if (loudspeakerMode) 1800L else 900L

                    if (!recordingClip) {
                        for (i in 0 until read) {
                            preRoll[prePos] = buf[i]
                            prePos = (prePos + 1) % preRollCap
                            if (preFilled < preRollCap) preFilled++
                        }
                        if (elapsed < graceMs) {
                            noiseFloor = (noiseFloor * 0.72 + rms * 0.28).coerceIn(0.008, 0.18)
                            continue
                        }
                        if (now - lastVerifyAtMs < echoCooldownMs) {
                            noiseFloor = (noiseFloor * 0.90 + rms * 0.10).coerceIn(0.008, 0.18)
                            continue
                        }
                        // On loudspeaker (Hi-Fi MODE_NORMAL without hardware AEC), scale threshold
                        // cleanly above S24U/flagship max speaker self-echo (~0.085-0.115 RMS) and
                        // incorporate any session-calibrated self-echo floor so Tarkh's own voice
                        // never causes volume pumping or 6-core Whisper CPU theft!
                        val speakerMargin = if (loudspeakerMode) playbackRmsEnvelope * 1.28 else 0.0
                        val echoGuard = if (loudspeakerMode) learnedEchoFloor else 0.0
                        val threshold = maxOf(minFloor, noiseFloor * floorMult, speakerMargin, echoGuard)
                        if (rms > threshold) {
                            loudFrames += 1
                            if (loudFrames >= triggerFrames) {
                                recordingClip = true
                                bargeInCapturingSpeech = true
                                clipLen = 0
                                clipStartMs = now
                                lastLoudMs = now
                                clipQuietMs = 0L
                                lastPartialAtMs = 0L
                                lastPartialClipLen = 0
                                loudFrames = 0
                                latestPartial.set("")
                                partialCancelFlag.set(false)
                                earlyStopRef.set(null)
                                clipSeq.incrementAndGet()
                                // Soft-duck TTS immediately & pause queued Supertonic chunks so Whisper gets clean CPU!
                                setDucking(true)
                                // Copy circular pre-roll so opening syllables are 100% intact
                                if (preFilled < preRollCap) {
                                    appendClip(preRoll, 0, preFilled)
                                } else {
                                    val tail = preRollCap - prePos
                                    appendClip(preRoll, prePos, tail)
                                    appendClip(preRoll, 0, prePos)
                                }
                                preFilled = 0
                                prePos = 0
                            }
                        } else {
                            noiseFloor = (noiseFloor * 0.90 + rms * 0.10).coerceIn(0.008, 0.14)
                            if (loudFrames > 0) loudFrames -= 1
                        }
                    } else {
                        appendClip(buf, 0, read)
                        val holdThresh = maxOf(minFloor * 0.50, noiseFloor * 1.30)
                        if (rms > holdThresh) {
                            lastLoudMs = now
                            clipQuietMs = 0L
                        } else {
                            clipQuietMs = now - lastLoudMs
                        }

                        if (now - lastLevelEmitMs >= 65L) {
                            lastLevelEmitMs = now
                            val norm = (rms * 10.0).coerceIn(0.0, 1.0)
                            emitEvent(
                                "bargeInPartial",
                                mapOf(
                                    "text" to latestPartial.get(),
                                    "level" to norm,
                                    "ducked" to true,
                                ),
                            )
                        }

                        // CRITICAL PERF FIX: On heavy Whisper Small (enc ~1.5-2.0s), NEVER run rolling
                        // partials during barge-in because enc.run() holds inferLock and stalls the
                        // final decode by 3-5 seconds! Only fast tiers (< 700ms) run mid-barge-in partials.
                        val clipElapsedMs = now - clipStartMs
                        val allowBargeInPartials = !stt.isHeavyTier() && stt.lastEncoderLatencyMs() in 1L..700L
                        val readyPartial = allowBargeInPartials &&
                            clipQuietMs < 150L &&
                            clipElapsedMs >= 1200L &&
                            (lastPartialAtMs == 0L || now - lastPartialAtMs >= 1100L) &&
                            (lastPartialAtMs == 0L || clipLen - lastPartialClipLen >= 6400) &&
                            clipLen >= 4800
                        if (readyPartial && partialInFlight.compareAndSet(false, true)) {
                            val pSnap = clipBuf.copyOf(clipLen)
                            val mySeq = clipSeq.get()
                            lastPartialAtMs = now
                            lastPartialClipLen = clipLen
                            val normLvl = (rms * 10.0).coerceIn(0.0, 1.0)
                            bargeInPartialExec.execute {
                                try {
                                    if (
                                        disposed ||
                                        bargeInStopFlag.get() ||
                                        bargeInGen.get() != myMonitorGen ||
                                        speakGen.get() != gen ||
                                        clipSeq.get() != mySeq ||
                                        partialCancelFlag.get()
                                    ) {
                                        return@execute
                                    }
                                    val pRes = stt.transcribePcm16(
                                        pSnap,
                                        pSnap.size,
                                        language = activeLanguage,
                                        maxTokens = 32,
                                        isPartial = true,
                                        useTechGlossary = false,
                                        cancelCheck = {
                                            disposed ||
                                                bargeInStopFlag.get() ||
                                                bargeInGen.get() != myMonitorGen ||
                                                speakGen.get() != gen ||
                                                clipSeq.get() != mySeq ||
                                                partialCancelFlag.get()
                                        },
                                    )
                                    val pHeard = pRes?.text?.trim().orEmpty()
                                    if (
                                        pHeard.isNotEmpty() &&
                                        (pRes?.noSpeechProb ?: 1f) <= 0.65f &&
                                        !partialCancelFlag.get() &&
                                        clipSeq.get() == mySeq
                                    ) {
                                        val assistantCtx = synchronized(spokenContextLock) {
                                            spokenContextBuf.toString()
                                        }
                                        val earlyStop = StopWordDetector.detect(pHeard, assistantCtx)
                                        if (earlyStop.action != StopWordDetector.Action.NONE) {
                                            earlyStopRef.compareAndSet(null, earlyStop to pHeard)
                                        } else if (!StopWordDetector.isLikelyEcho(pHeard, assistantCtx)) {
                                            latestPartial.set(pHeard)
                                            emitEvent(
                                                "bargeInPartial",
                                                mapOf(
                                                    "text" to pHeard,
                                                    "level" to normLvl,
                                                    "ducked" to true,
                                                ),
                                            )
                                        }
                                    }
                                } catch (_: Exception) {
                                    // Best-effort partial preview during soft-duck
                                } finally {
                                    partialInFlight.set(false)
                                }
                            }
                        }

                        earlyStopRef.get()?.let { (earlyMatch, earlyHeard) ->
                            matchedStop = earlyMatch
                            matchedTranscript = earlyHeard
                            break
                        }

                        // Snappy barge-in endpointing: commit additions immediately (450-520 ms)
                        // instead of stalling 860-1150 ms behind partialInFlight or <=2-word EOU!
                        val curPartial = latestPartial.get()
                        val endSilenceTargetMs = if (curPartial.isNotEmpty()) {
                            EndOfUtteranceHeuristic.bargeInSilenceGraceMs(curPartial)
                        } else if (clipElapsedMs < 700L) {
                            520L
                        } else {
                            450L
                        }
                        val clipReady = clipLen >= maxClipSamples ||
                            (clipLen >= minClipSamples && clipQuietMs >= endSilenceTargetMs)
                        if (clipReady) {
                            partialCancelFlag.set(true)
                            clipSeq.incrementAndGet()
                            val snap = clipBuf.copyOf(clipLen)
                            val snapMs = (snap.size * 1000L) / sampleRate
                            recordingClip = false
                            clipLen = 0
                            lastVerifyAtMs = SystemClock.elapsedRealtime()
                            val res = stt.transcribePcm16(
                                snap,
                                snap.size,
                                language = activeLanguage,
                                maxTokens = 64,
                                useTechGlossary = false,
                                cancelCheck = {
                                    disposed ||
                                        bargeInStopFlag.get() ||
                                        bargeInGen.get() != myMonitorGen ||
                                        speakGen.get() != gen
                                },
                            )
                            if (
                                disposed ||
                                bargeInStopFlag.get() ||
                                bargeInGen.get() != myMonitorGen ||
                                speakGen.get() != gen
                            ) {
                                break
                            }
                            val heard = NeuralStt.stripNonSpeechArtifacts(res?.text?.trim().orEmpty())
                            val normHeard = StopWordDetector.normalize(heard)
                            val maxNoSpeech = if (bargeInSpeakingMode) 0.65f else 0.52f
                            val noSpeech = (res?.noSpeechProb ?: 1f) > maxNoSpeech
                            val isMeaningful = !noSpeech &&
                                heard.isNotEmpty() &&
                                (normHeard.length >= 2 || StopWordDetector.containsCjkOrNonSpaceScript(heard))
                            val assistantCtx = synchronized(spokenContextLock) {
                                spokenContextBuf.toString()
                            }
                            val likelyEcho = StopWordDetector.isLikelyEcho(heard, assistantCtx)
                            if (!isMeaningful || likelyEcho) {
                                if (loudspeakerMode && likelyEcho && snap.isNotEmpty()) {
                                    var clipSq = 0.0
                                    for (s in snap) {
                                        val f = s.toDouble() / 32768.0
                                        clipSq += f * f
                                    }
                                    val clipRms = sqrt(clipSq / snap.size)
                                    learnedEchoFloor = maxOf(learnedEchoFloor, clipRms * 1.40).coerceAtMost(0.28)
                                }
                                // Cough, room noise, or speaker echo -> unduck cleanly and continue!
                                Log.d(TAG, "Soft-duck noise/echo ignored, restoring volume: \"$heard\" (clip=${snapMs}ms stt=${res?.elapsedMs ?: 0}ms echoFloor=${String.format(Locale.US, "%.3f", learnedEchoFloor)})")
                                bargeInCapturingSpeech = false
                                latestPartial.set("")
                                setDucking(false)
                                emitEvent(
                                    "bargeInPartial",
                                    mapOf("text" to "", "level" to 0.0, "ducked" to false),
                                )
                                // If playback already finished while we were verifying noise/echo, exit
                                // immediately so AudioRecord releases cleanly for VoiceInput!
                                if (bargeInSpeakingMode && activeTrack == null && activeSynthTasks.get() == 0 && playQueue.isEmpty()) {
                                    break
                                }
                                continue
                            }
                            val match = StopWordDetector.detect(heard, assistantCtx)
                            if (match.action != StopWordDetector.Action.NONE) {
                                matchedStop = match
                                matchedTranscript = heard
                                matchedClipMs = snapMs
                                matchedSttMs = res?.elapsedMs ?: 0L
                                break
                            }
                            // Natural conversational continuation captured cleanly!
                            matchedContinuation = heard
                            matchedClipMs = snapMs
                            matchedSttMs = res?.elapsedMs ?: 0L
                            break
                        }
                    }
                }
            } catch (_: Exception) {
                // Best-effort barge-in monitor; never block or crash speech playback
            } finally {
                partialCancelFlag.set(true)
                clipSeq.incrementAndGet()
                bargeInCapturingSpeech = false
                synchronized(recordLock) {
                    if (activeRecord === record) activeRecord = null
                }
                try { ns?.release() } catch (_: Exception) {}
                try { aec?.release() } catch (_: Exception) {}
                try { record?.stop() } catch (_: Exception) {}
                try { record?.release() } catch (_: Exception) {}
                if (matchedStop == null && matchedContinuation == null && ducked) {
                    setDucking(false)
                }
            }

            // Emit bargeIn strictly AFTER AudioRecord is released!
            val confirmed = matchedStop
            val continuation = matchedContinuation
            if (confirmed != null && !disposed && speakGen.get() == gen) {
                val modeStr = if (confirmed.action == StopWordDetector.Action.AUDIO_ONLY) {
                    "audioOnly"
                } else {
                    "interrupt"
                }
                Log.i(
                    TAG,
                    "Word-verified voice stop triggered (mode=$modeStr, word=\"${confirmed.keyword}\", heard=\"$matchedTranscript\", clip=${matchedClipMs}ms, stt=${matchedSttMs}ms)",
                )
                stopAll()
                emitEvent(
                    "bargeIn",
                    mapOf(
                        "level" to 0.85,
                        "mode" to modeStr,
                        "word" to confirmed.keyword,
                        "transcript" to matchedTranscript,
                    ),
                )
            } else if (continuation != null && !disposed && speakGen.get() == gen) {
                Log.i(
                    TAG,
                    "Soft-duck additive continuation captured (heard=\"$continuation\", clip=${matchedClipMs}ms, stt=${matchedSttMs}ms)",
                )
                stopAll()
                emitEvent(
                    "bargeIn",
                    mapOf(
                        "level" to 0.72,
                        "mode" to "continuation",
                        "word" to "",
                        "transcript" to continuation,
                    ),
                )
            }
        }
    }

    private fun stopBargeInMonitor() {
        bargeInStopFlag.set(true)
        bargeInCapturingSpeech = false
        bargeInGen.incrementAndGet()
        synchronized(recordLock) {
            try { activeRecord?.stop() } catch (_: Exception) {}
        }
    }

    private fun stopPcm() {
        pcmStopFlag.set(true)
        playQueue.clear()
        synchronized(trackLock) {
            val tr = activeTrack
            if (tr != null) {
                try {
                    tr.pause()
                    tr.flush()
                } catch (_: Exception) {}
            }
        }
    }

    fun stopAll() {
        speakGen.incrementAndGet()
        synthSeqInGen.set(0)
        duckRampGen.incrementAndGet()
        val wasDucked = ducked
        ducked = false
        duckPauseLock.withLock {
            duckResumedCond.signalAll()
        }
        currentVolume = 1.0f
        currentPlaybackRms = 0.0
        synchronized(spokenContextLock) {
            spokenContextBuf.setLength(0)
        }
        stopBargeInMonitor()
        synchronized(pendingLock) {
            pendingSpeaks.clear()
        }
        stopPcm()
        try {
            tts?.stop()
        } catch (_: Exception) {}
        if (wasDucked) {
            emitEvent("duckState", mapOf("ducked" to false))
        }
    }

    fun dispose() {
        disposed = true
        channel.setMethodCallHandler(null)
        stopAll()
        applyAudioRouting(active = false)
        utteranceMeta.clear()
        supertonic.dispose()
        try {
            tts?.shutdown()
        } catch (_: Exception) {}
        tts = null
        ttsReady = false
        ttsInitInProgress = false
        synthExec.shutdownNow()
        playExec.shutdownNow()
        downloadExec.shutdownNow()
        bargeInExec.shutdownNow()
        bargeInPartialExec.shutdownNow()
        volumeExec.shutdownNow()
    }

    private fun emitEvent(method: String, args: Map<String, Any>) {
        if (disposed) return
        mainHandler.post {
            if (disposed) return@post
            try {
                channel.invokeMethod(method, args)
            } catch (_: Exception) {}
        }
    }

    private companion object {
        private const val TAG = "VoiceOutput"
        private const val DUCK_VOLUME = 0.15f
    }
}

/**
 * Pure-Kotlin multilingual spoken stop-word detector with anti-self-echo guard.
 * Ensures voice output is NEVER cut by random room noise, coughs, or speaker self-echo,
 * and responds ONLY when the user explicitly speaks a stop/silence/cancel word.
 */
internal object StopWordDetector {
    enum class Action {
        NONE,
        AUDIO_ONLY,
        INTERRUPT,
    }

    data class Match(
        val action: Action,
        val keyword: String = "",
    )

    private val DIACRITICS_RE = Regex("\\p{InCombiningDiacriticalMarks}+")
    private val PUNCT_RE = Regex("[\\p{Punct}«»“”‘’…\\u2014\\u2013]+")
    private val SPACE_RE = Regex("\\s+")

    // Full cancel / interrupt commands (cuts sound + stops generation + immediately re-listens)
    private val INTERRUPT_PHRASES = listOf(
        "annule", "annuler", "attends", "attend", "attendez",
        "cancel", "never mind", "nevermind", "hold on", "wait a second", "wait a minute",
        "cancela", "espera", "abbrechen", "warte", "annulla", "aspetta",
        "отмена", "подожди", "取消", "等一下", "キャンセル", "待って", "취소", "잠깐", "إلغاء",
    )

    // Audio-cut commands (cuts voice immediately while keeping the LLM reply scrolling on screen)
    private val AUDIO_ONLY_PHRASES = listOf(
        "coupe le son", "couper le son", "coupe la voix", "arrete de parler", "arrete toi",
        "tais toi", "taisez vous", "ferme la", "ca suffit",
        "stop talking", "stop speaking", "be quiet", "shut up", "cut the sound", "cut audio",
        "turn off sound", "mute audio", "hor auf", "dung lai", "im di",
        "stop", "stoppe", "arrete", "arreter", "coupe", "couper", "chut", "silence", "pause", "suffit",
        "quiet", "mute", "hush", "shush", "enough", "wait",
        "para", "pare", "detente", "callate", "silencio", "basta", "chega",
        "stopp", "halt", "ruhe", "leise", "ferma", "fermati", "zitto",
        "停止", "停一下", "停下来", "别说了", "闭嘴", "安静", "静音", "暂停",
        "止めて", "やめて", "ストップ", "黙って", "静かに", "ミュート",
        "멈춰", "그만", "조용히", "음소거",
        "стоп", "хватит", "тихо", "замолчи", "пауза",
        "توقف", "اسكت", "اصمت", "كفى",
        "रुको", "बंद करो", "चुप",
        "berhenti", "diam", "หยุด", "เงียบ",
    )

    fun normalize(raw: String): String {
        val decomposed = Normalizer.normalize(raw.trim().lowercase(Locale.ROOT), Normalizer.Form.NFKD)
        val noAccents = DIACRITICS_RE.replace(decomposed, "")
        return PUNCT_RE.replace(noAccents, " ").replace(SPACE_RE, " ").trim()
    }

    fun containsCjkOrNonSpaceScript(s: String): Boolean = isCjkOrNonSpaceScript(s)

    private fun isCjkOrNonSpaceScript(s: String): Boolean {
        for (ch in s) {
            val code = ch.code
            if (code in 0x3040..0x30FF || code in 0x4E00..0x9FFF || code in 0xAC00..0xD7AF || code in 0x0E00..0x0E7F) {
                return true
            }
        }
        return false
    }

    private fun containsPhrase(normText: String, phrase: String): Boolean {
        if (phrase.isEmpty()) return false
        if (isCjkOrNonSpaceScript(phrase)) {
            return normText.contains(phrase)
        }
        // Strict word-boundary match so "stop" does NOT match inside "stopwatch" or "arrete" inside unrelated words
        val paddedText = " $normText "
        val paddedPhrase = " $phrase "
        return paddedText.contains(paddedPhrase)
    }

    /**
     * Detects whether a heard barge-in transcript is merely loudspeaker self-echo of the
     * assistant's own currently playing utterance (never triggers false continuations!).
     */
    fun isLikelyEcho(rawTranscript: String, assistantSpoken: String): Boolean {
        val norm = normalize(rawTranscript)
        val normAssistant = normalize(assistantSpoken)
        if (norm.isEmpty() || normAssistant.isEmpty()) return false
        val words = norm.split(' ').filter { it.isNotEmpty() }
        if (words.isEmpty()) return false
        // Never suppress an explicit crisp 1-2 word stop command as echo
        if (words.size <= 2) {
            val checkStop = AUDIO_ONLY_PHRASES.any { containsPhrase(norm, it) } ||
                INTERRUPT_PHRASES.any { containsPhrase(norm, it) }
            if (checkStop) return false
            if (norm.length >= 6 && containsPhrase(normAssistant, norm)) return true
            return false
        }
        val assistantWordSet = normAssistant.split(' ').filter { it.length >= 2 }.toSet()
        val contentWords = words.filter { it.length >= 2 }
        if (contentWords.isEmpty()) return false
        val overlap = contentWords.count { it in assistantWordSet }
        return overlap.toDouble() / contentWords.size.toDouble() >= 0.60
    }

    fun detect(rawTranscript: String, assistantSpoken: String = ""): Match {
        val norm = normalize(rawTranscript)
        if (norm.isEmpty()) return Match(Action.NONE)
        if (norm.length < 2 && !isCjkOrNonSpaceScript(norm)) return Match(Action.NONE)

        val words = norm.split(' ').filter { it.isNotEmpty() }
        val normAssistant = normalize(assistantSpoken)

        // Anti-self-echo guard: if >= 3 words heard and >= 60% overlap with the assistant's
        // currently playing reply, it is speaker bleed, NOT a user stop command!
        if (normAssistant.isNotEmpty() && words.size >= 3 && isLikelyEcho(rawTranscript, assistantSpoken)) {
            return Match(Action.NONE)
        }

        fun checkList(phrases: List<String>, action: Action): Match? {
            for (phrase in phrases) {
                if (containsPhrase(norm, phrase)) {
                    // Extra guard: if the assistant's own sentence literally contains this word
                    // AND the heard clip is a long phrase (> 3 words), treat as speaker echo.
                    if (normAssistant.isNotEmpty() && words.size > 3 && containsPhrase(normAssistant, phrase)) {
                        continue
                    }
                    return Match(action, phrase)
                }
            }
            return null
        }

        // Check audio-cut phrases first (so "coupe le son" / "stop" keeps text scrolling!)
        checkList(AUDIO_ONLY_PHRASES, Action.AUDIO_ONLY)?.let { return it }
        checkList(INTERRUPT_PHRASES, Action.INTERRUPT)?.let { return it }
        return Match(Action.NONE)
    }
}
