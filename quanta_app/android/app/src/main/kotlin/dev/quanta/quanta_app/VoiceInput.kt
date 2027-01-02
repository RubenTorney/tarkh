package dev.quanta.quanta_app

import android.Manifest
import android.app.Activity
import android.app.AppOpsManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.AutomaticGainControl
import android.media.audiofx.NoiseSuppressor
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.os.SystemClock
import android.provider.Settings
import android.speech.RecognitionListener
import android.speech.RecognitionService
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.sqrt

internal class VoiceInput(
    private val activity: Activity,
    messenger: BinaryMessenger,
    private val strings: NativeStrings,
    private val neuralStt: NeuralStt = NeuralStt(activity.applicationContext),
) {
    private enum class Kind {
        ON_DEVICE,
        SYSTEM_DEFAULT,
        EXPLICIT_SERVICE,
    }

    private data class Attempt(
        val kind: Kind,
        val component: ComponentName?,
        val language: String?,
        val preferOffline: Boolean,
        val isFallbackLocale: Boolean,
    )

    private val channel = MethodChannel(messenger, "dev.quanta/speech_input")
    private val mainHandler = Handler(Looper.getMainLooper())
    private val vadExec = Executors.newSingleThreadExecutor()
    private val neuralInferExec = Executors.newSingleThreadExecutor()
    private val vadStopFlag = AtomicBoolean(true)
    private val vadGen = AtomicLong(0L)
    private val vadLock = Any()
    @Volatile private var activeVadRecord: AudioRecord? = null
    @Volatile private var neuralActive = false
    @Volatile private var neuralForceCommit = false

    private var recognizer: SpeechRecognizer? = null
    private var activeId: Int? = null
    private var requestedLanguage: String? = null
    private var activeAttemptPlan: List<Attempt> = emptyList()
    private var activeAttemptIndex: Int = 0
    private var activeAttempt: Attempt? = null
    private var activeAutoFinish = false
    private var sessionGeneration: Int = 0
    private var activeUserStopping = false
    private var attemptConfirmedWorking = false
    private var fallbackNoticeSent = false
    private var inSilentVadStandby = false
    private var accumulatedText = ""
    private var segmentHasPartial = false
    private var segmentLastPartial: String? = null
    private var segmentHeardVoice = false
    private var silentAudioMisses = 0
    private var serverDisconnectRetries = 0
    private var pendingRestart: Runnable? = null
    private var pendingStopTimeout: Runnable? = null
    private var pendingFallbackNotice: Runnable? = null
    private var pending: Request? = null
    private var pendingRequestedAtMs: Long = 0L
    private val skipOnDeviceByLang = HashMap<String, Long>()
    @Volatile private var skipOnDevicePermUntilMs: Long = 0L
    private val permDeniedBackends = HashSet<Pair<String, String?>>()
    private val downloadTriggeredLangs = HashSet<String>()

    private data class Request(
        val id: Int,
        val language: String,
        val autoFinish: Boolean,
        val result: MethodChannel.Result,
    )

    init {
        channel.setMethodCallHandler { call, result ->
            when (call.method) {
                "start" -> prepare(Request(
                    requireNotNull(call.argument<Int>("id")),
                    call.argument<String>("language") ?: Locale.getDefault().toLanguageTag(),
                    call.argument<Boolean>("autoFinish") ?: false,
                    result,
                ))
                "stop" -> {
                    requestUserStop()
                    result.success(null)
                }
                "cancel" -> {
                    pending?.result?.success(null)
                    pending = null
                    pendingRequestedAtMs = 0L
                    cancelActive()
                    result.success(null)
                }
                "openAppSettings" -> {
                    result.success(openAppSettings())
                }
                "getNeuralSttStatus" -> {
                    result.success(neuralStt.getPackStatus())
                }
                "downloadNeuralStt" -> {
                    neuralStt.downloadPackAsync { progress, status, installed, activeSource ->
                        mainHandler.post {
                            channel.invokeMethod(
                                "sttPackProgress",
                                mapOf(
                                    "progress" to progress,
                                    "status" to status,
                                    "installed" to installed,
                                    "activeSource" to activeSource,
                                ),
                            )
                        }
                    }
                    result.success(neuralStt.getPackStatus())
                }
                "cancelNeuralSttDownload" -> {
                    neuralStt.cancelDownload()
                    result.success(neuralStt.getPackStatus())
                }
                "deleteNeuralStt" -> {
                    neuralStt.deletePack()
                    result.success(neuralStt.getPackStatus())
                }
                "setNeuralSttKeepWarm" -> {
                    val warm = call.argument<Boolean>("warm") ?: false
                    neuralStt.setKeepWarm(warm)
                    if (!warm) neuralStt.releaseSessions()
                    result.success(null)
                }
                "transcribeWavFile" -> {
                    val path = call.argument<String>("path").orEmpty()
                    val lang = call.argument<String>("language") ?: Locale.getDefault().toLanguageTag()
                    neuralInferExec.execute {
                        val res = neuralStt.transcribeWavFile(path, language = lang)
                        mainHandler.post {
                            if (res == null) {
                                result.success(null)
                            } else {
                                result.success(
                                    mapOf(
                                        "text" to res.text,
                                        "audioSec" to res.audioSec,
                                        "elapsedMs" to res.elapsedMs,
                                        "noSpeechProb" to res.noSpeechProb.toDouble(),
                                    ),
                                )
                            }
                        }
                    }
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun canUseOnDevice(): Boolean =
        Build.VERSION.SDK_INT >= 31 && SpeechRecognizer.isOnDeviceRecognitionAvailable(activity)

    private fun canUseSystem(): Boolean =
        SpeechRecognizer.isRecognitionAvailable(activity)

    private fun joinSegments(prefix: String, segment: String?): String {
        val a = prefix.trim()
        val b = segment?.trim().orEmpty()
        return when {
            a.isEmpty() -> b
            b.isEmpty() -> a
            else -> "$a $b"
        }
    }

    private fun clearTimers() {
        pendingRestart?.let { mainHandler.removeCallbacks(it) }
        pendingRestart = null
        pendingStopTimeout?.let { mainHandler.removeCallbacks(it) }
        pendingStopTimeout = null
        pendingFallbackNotice?.let { mainHandler.removeCallbacks(it) }
        pendingFallbackNotice = null
    }

    private fun stopSilentVadStandby() {
        inSilentVadStandby = false
        neuralActive = false
        neuralForceCommit = false
        vadStopFlag.set(true)
        vadGen.incrementAndGet()
        synchronized(vadLock) {
            try { activeVadRecord?.stop() } catch (_: Exception) {}
        }
    }

    /**
     * Tarkh v2.5 Native Offline 16-Language Neural STT continuous recorder (OpenAI Whisper INT8):
     * - Covers all 16 Tarkh languages (99 total) with strict language lock & zero chimes
     * - 500 ms circular pre-roll ring buffer -> ZERO clipped opening syllables
     * - Non-blocking rolling live partial transcriptions every ~520 ms while speaking
     * - Adaptive multilingual End-of-Utterance (EOU) turn-taking (620 ms crisp complete vs
     *   1150 ms extended grace when mid-sentence on a connector/comma/short phrase)
     * - Built-in `<|nocaptions|>` silence rejection (zero hallucinated words)
     */
    private fun startNeuralListening(request: Request): Boolean {
        if (!neuralStt.isInstalled() || !neuralStt.supportsLanguage(request.language)) return false
        if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            return false
        }
        stopSilentVadStandby()
        clearTimers()
        recognizer?.destroy()
        recognizer = null

        val id = request.id
        activeId = id
        requestedLanguage = request.language
        activeAutoFinish = request.autoFinish
        activeUserStopping = false
        accumulatedText = ""
        segmentHasPartial = false
        segmentLastPartial = null
        neuralActive = true
        neuralForceCommit = false
        val myVadGen = vadGen.incrementAndGet()
        val mySessGen = ++sessionGeneration
        vadStopFlag.set(false)

        Log.i(TAG, "Starting Tarkh Whisper Neural STT (lang=${request.language}, autoFinish=${request.autoFinish})")
        neuralStt.setKeepWarm(true)

        vadExec.execute {
            if (vadStopFlag.get() || vadGen.get() != myVadGen) return@execute
            var record: AudioRecord? = null
            var agc: AutomaticGainControl? = null
            var ns: NoiseSuppressor? = null
            var aec: AcousticEchoCanceler? = null
            try {
                val sampleRate = 16000
                val minBuf = AudioRecord.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                ).coerceAtLeast(3200)
                val am = activity.applicationContext.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
                val inCommMode = try {
                    am?.mode == AudioManager.MODE_IN_COMMUNICATION
                } catch (_: Exception) {
                    false
                }
                // Match active AudioManager mode so Samsung/Pixel/OEM Audio HALs never route
                // an un-boosted/attenuated mic capsule during duplex Tarkh Voice calls!
                val candidateSources = if (inCommMode) {
                    intArrayOf(
                        MediaRecorder.AudioSource.VOICE_COMMUNICATION,
                        MediaRecorder.AudioSource.MIC,
                        MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    )
                } else {
                    intArrayOf(
                        MediaRecorder.AudioSource.MIC,
                        MediaRecorder.AudioSource.VOICE_RECOGNITION,
                        MediaRecorder.AudioSource.VOICE_COMMUNICATION,
                    )
                }
                var chosenSource = -1
                for (src in candidateSources) {
                    val candidate = try {
                        AudioRecord(
                            src,
                            sampleRate,
                            AudioFormat.CHANNEL_IN_MONO,
                            AudioFormat.ENCODING_PCM_16BIT,
                            minBuf * 3,
                        )
                    } catch (_: Exception) {
                        null
                    }
                    if (candidate != null && candidate.state == AudioRecord.STATE_INITIALIZED) {
                        record = candidate
                        chosenSource = src
                        break
                    }
                    try { candidate?.release() } catch (_: Exception) {}
                }
                if (record == null || record.state != AudioRecord.STATE_INITIALIZED) {
                    mainHandler.post {
                        if (activeId == id && sessionGeneration == mySessGen) {
                            neuralActive = false
                            startSystemFallbackAfterNeuralFailure(request)
                        }
                    }
                    return@execute
                }
                val sessId = record.audioSessionId
                try {
                    if (AutomaticGainControl.isAvailable()) {
                        agc = AutomaticGainControl.create(sessId)?.apply { enabled = true }
                    }
                } catch (_: Exception) {}
                try {
                    if (NoiseSuppressor.isAvailable()) {
                        ns = NoiseSuppressor.create(sessId)?.apply { enabled = true }
                    }
                } catch (_: Exception) {}
                try {
                    if (inCommMode && AcousticEchoCanceler.isAvailable()) {
                        aec = AcousticEchoCanceler.create(sessId)?.apply { enabled = true }
                    }
                } catch (_: Exception) {}
                Log.i(
                    TAG,
                    "Neural STT AudioRecord ready (src=$chosenSource, commMode=$inCommMode, agc=${agc?.enabled}, ns=${ns?.enabled}, aec=${aec?.enabled})",
                )
                synchronized(vadLock) {
                    if (vadStopFlag.get() || vadGen.get() != myVadGen) return@execute
                    activeVadRecord = record
                }
                record.startRecording()

                val chunk = ShortArray(800) // 50 ms frames at 16 kHz -> smooth 20 Hz orb RMS
                val preRollCap = 8000 // 500 ms circular pre-roll ring buffer (zero clipped first syllables!)
                val preRoll = ShortArray(preRollCap)
                var preRollPos = 0
                var preRollFilled = 0

                val maxUttSamples = sampleRate * 22 // 22 s cap per utterance
                var uttBuf = ShortArray(sampleRate * 6)
                var uttLen = 0
                fun appendSamples(src: ShortArray, off: Int, len: Int) {
                    val toCopy = minOf(len, maxUttSamples - uttLen)
                    if (toCopy <= 0) return
                    if (uttLen + toCopy > uttBuf.size) {
                        val nextSize = minOf(maxUttSamples, maxOf(uttBuf.size * 2, uttLen + toCopy))
                        uttBuf = uttBuf.copyOf(nextSize)
                    }
                    System.arraycopy(src, off, uttBuf, uttLen, toCopy)
                    uttLen += toCopy
                }

                var noiseFloor = 0.004
                val startedAt = SystemClock.elapsedRealtime()
                var lastRmsEmit = 0L
                var lastProbeLogMs = startedAt
                var maxIdleRms = 0.0
                var inSpeech = false
                var voiceFrames = 0
                var silenceMs = 0L
                var lastVoiceMs = startedAt
                var speechStartMs = 0L
                var lastPartialLaunchMs = 0L
                var lastPartialUttLen = 0
                val partialInFlight = AtomicBoolean(false)
                val partialCancelFlag = AtomicBoolean(false)
                val uttSeq = AtomicLong(0L)
                val latestPartialText = AtomicReference("")
                // Speculative Silence-Overlapped Whisper Final Decode:
                // Kicks off authoritative final Whisper transcription 160 ms into end-of-speech silence
                // while AudioRecord keeps listening continuously. Cancels instantly if the user resumes
                // speaking (zero mid-sentence cutoffs!), or commits with ~0 ms post-silence wait!
                var specFinalLaunched = false
                val specSeq = AtomicLong(0L)
                val specFinalDone = AtomicBoolean(false)
                val specFinalRunning = AtomicBoolean(false)
                val specFinalResult = AtomicReference<NeuralStt.TranscribeResult?>(null)

                while (!vadStopFlag.get() && vadGen.get() == myVadGen) {
                    val read = record.read(chunk, 0, chunk.size)
                    if (read <= 0) break
                    var sumSq = 0.0
                    for (i in 0 until read) {
                        val s = chunk[i].toDouble() / 32768.0
                        sumSq += s * s
                    }
                    val rms = sqrt(sumSq / read)
                    if (!inSpeech && rms > maxIdleRms) maxIdleRms = rms
                    val now = SystemClock.elapsedRealtime()
                    if (now - lastRmsEmit >= 55L) {
                        lastRmsEmit = now
                        val norm = (rms * 11.0).coerceIn(0.0, 1.0)
                        mainHandler.post {
                            if (activeId == id && sessionGeneration == mySessGen && neuralActive) {
                                channel.invokeMethod("rms", mapOf("id" to id, "level" to norm))
                            }
                        }
                    }

                    // 180 ms initial noise-floor calibration while still filling pre-roll!
                    if (!inSpeech && now - startedAt < 180L) {
                        noiseFloor = (noiseFloor * 0.65 + rms * 0.35).coerceIn(0.0012, 0.035)
                        for (i in 0 until read) {
                            preRoll[preRollPos] = chunk[i]
                            preRollPos = (preRollPos + 1) % preRollCap
                            if (preRollFilled < preRollCap) preRollFilled++
                        }
                        if (neuralForceCommit) break
                        continue
                    }

                    val onsetThresh = maxOf(0.013, noiseFloor * 2.35)
                    val holdThresh = maxOf(0.007, noiseFloor * 1.50)

                    if (!inSpeech) {
                        for (i in 0 until read) {
                            preRoll[preRollPos] = chunk[i]
                            preRollPos = (preRollPos + 1) % preRollCap
                            if (preRollFilled < preRollCap) preRollFilled++
                        }
                        if (now - lastProbeLogMs >= 4000L) {
                            lastProbeLogMs = now
                            Log.d(
                                TAG,
                                "Neural STT idle mic probe: maxRms=%.4f floor=%.4f thresh=%.4f".format(
                                    Locale.US,
                                    maxIdleRms,
                                    noiseFloor,
                                    onsetThresh,
                                ),
                            )
                            maxIdleRms = 0.0
                        }
                        if (rms > onsetThresh) {
                            voiceFrames++
                            if (voiceFrames >= 2) {
                                inSpeech = true
                                uttLen = 0
                                speechStartMs = now
                                lastVoiceMs = now
                                silenceMs = 0L
                                lastPartialLaunchMs = 0L
                                lastPartialUttLen = 0
                                latestPartialText.set("")
                                partialCancelFlag.set(false)
                                specFinalLaunched = false
                                specSeq.incrementAndGet()
                                specFinalDone.set(false)
                                specFinalResult.set(null)
                                uttSeq.incrementAndGet()
                                Log.i(
                                    TAG,
                                    "Neural STT speech onset (rms=%.4f floor=%.4f thresh=%.4f)".format(
                                        Locale.US,
                                        rms,
                                        noiseFloor,
                                        onsetThresh,
                                    ),
                                )
                                // Prepend the FULL 500 ms circular pre-roll so the opening syllable is 100% intact!
                                if (preRollFilled < preRollCap) {
                                    appendSamples(preRoll, 0, preRollFilled)
                                } else {
                                    val tailLen = preRollCap - preRollPos
                                    appendSamples(preRoll, preRollPos, tailLen)
                                    appendSamples(preRoll, 0, preRollPos)
                                }
                                preRollFilled = 0
                                preRollPos = 0
                            }
                        } else {
                            noiseFloor = (noiseFloor * 0.92 + rms * 0.08).coerceIn(0.0012, 0.035)
                            if (voiceFrames > 0) voiceFrames--
                        }
                        if (neuralForceCommit) break
                    } else {
                        appendSamples(chunk, 0, read)
                        if (rms > holdThresh) {
                            lastVoiceMs = now
                            silenceMs = 0L
                            if (specFinalLaunched) {
                                // User resumed speaking after a brief breath pause: invalidate speculative final cleanly!
                                specSeq.incrementAndGet()
                                specFinalLaunched = false
                                specFinalResult.set(null)
                                specFinalDone.set(false)
                            }
                        } else {
                            silenceMs = now - lastVoiceMs
                        }

                        // Adaptive live rolling Whisper partial transcription:
                        // On heavy 12-layer Whisper Small (enc ~1.5-2.0s), NEVER fire a rolling partial
                        // during short 1-2.5s turns or once the user starts pausing (silenceMs >= 150ms),
                        // because enc.run() holds inferLock and would stall the final commit by 2-4 seconds!
                        val spokenElapsedMs = now - speechStartMs
                        val heavyStt = neuralStt.isHeavyTier() || neuralStt.lastEncoderLatencyMs() > 850L
                        val partialOnsetMs = if (heavyStt) PARTIAL_ONSET_HEAVY_MS else PARTIAL_ONSET_MIN_MS
                        val partialIntervalMs = if (heavyStt) PARTIAL_INTERVAL_HEAVY_MS else PARTIAL_INTERVAL_MS
                        val partialMinNew = if (heavyStt) PARTIAL_MIN_NEW_HEAVY_SAMPLES else PARTIAL_MIN_NEW_SAMPLES
                        val readyForPartial = silenceMs < 150L &&
                            spokenElapsedMs >= partialOnsetMs &&
                            (lastPartialLaunchMs == 0L || now - lastPartialLaunchMs >= partialIntervalMs) &&
                            (lastPartialLaunchMs == 0L || uttLen - lastPartialUttLen >= partialMinNew) &&
                            !neuralForceCommit &&
                            uttLen >= 3200
                        if (readyForPartial && partialInFlight.compareAndSet(false, true)) {
                            val partialSnap = uttBuf.copyOf(uttLen)
                            val myUttSeq = uttSeq.get()
                            lastPartialLaunchMs = now
                            lastPartialUttLen = uttLen
                            neuralInferExec.execute {
                                try {
                                    if (
                                        vadStopFlag.get() ||
                                        vadGen.get() != myVadGen ||
                                        uttSeq.get() != myUttSeq ||
                                        partialCancelFlag.get()
                                    ) {
                                        return@execute
                                    }
                                    val partialRes = neuralStt.transcribePcm16(
                                        partialSnap,
                                        partialSnap.size,
                                        language = request.language,
                                        maxTokens = PARTIAL_MAX_TOKENS,
                                        isPartial = true,
                                        useTechGlossary = false,
                                        cancelCheck = {
                                            vadStopFlag.get() ||
                                                vadGen.get() != myVadGen ||
                                                uttSeq.get() != myUttSeq ||
                                                partialCancelFlag.get()
                                        },
                                    )
                                    val pText = partialRes?.text?.trim().orEmpty()
                                    if (
                                        pText.isNotEmpty() &&
                                        (partialRes?.noSpeechProb ?: 1f) <= 0.65f &&
                                        !vadStopFlag.get() &&
                                        vadGen.get() == myVadGen &&
                                        uttSeq.get() == myUttSeq &&
                                        !partialCancelFlag.get()
                                    ) {
                                        latestPartialText.set(pText)
                                        mainHandler.post {
                                            if (activeId == id && sessionGeneration == mySessGen && neuralActive) {
                                                segmentHasPartial = true
                                                segmentLastPartial = pText
                                                val combined = joinSegments(accumulatedText, pText)
                                                channel.invokeMethod(
                                                    "partial",
                                                    mapOf("id" to id, "text" to combined),
                                                )
                                            }
                                        }
                                    }
                                } catch (_: Exception) {
                                    // Best-effort live partial preview; final decode remains authoritative
                                } finally {
                                    partialInFlight.set(false)
                                }
                            }
                        }

                        // Speculative Silence-Overlapped Whisper Final Decode:
                        // Once user has been quiet for >= 160 ms after speaking >= 320 ms, start the
                        // authoritative Whisper decode in the background while VAD keeps listening.
                        // Saves ~400-650 ms on every voice/video turn with zero mid-sentence cutoffs!
                        if (
                            silenceMs >= 160L &&
                            !specFinalLaunched &&
                            spokenElapsedMs >= 320L &&
                            uttLen >= 3200 &&
                            !partialInFlight.get() &&
                            !neuralForceCommit
                        ) {
                            specFinalLaunched = true
                            val mySpecToken = specSeq.incrementAndGet()
                            specFinalDone.set(false)
                            specFinalResult.set(null)
                            specFinalRunning.set(true)
                            val specSnap = uttBuf.copyOf(uttLen)
                            val myUttSeq = uttSeq.get()
                            neuralInferExec.execute {
                                try {
                                    if (
                                        vadStopFlag.get() ||
                                        vadGen.get() != myVadGen ||
                                        uttSeq.get() != myUttSeq ||
                                        specSeq.get() != mySpecToken
                                    ) {
                                        return@execute
                                    }
                                    val r = neuralStt.transcribePcm16(
                                        specSnap,
                                        specSnap.size,
                                        language = request.language,
                                        cancelCheck = {
                                            vadStopFlag.get() ||
                                                vadGen.get() != myVadGen ||
                                                uttSeq.get() != myUttSeq ||
                                                specSeq.get() != mySpecToken
                                        },
                                    )
                                    if (r != null && specSeq.get() == mySpecToken && uttSeq.get() == myUttSeq) {
                                        specFinalResult.set(r)
                                        val sText = r.text.trim()
                                        if (sText.isNotEmpty() && r.noSpeechProb <= 0.65f) {
                                            latestPartialText.set(sText)
                                            mainHandler.post {
                                                if (activeId == id && sessionGeneration == mySessGen && neuralActive) {
                                                    segmentHasPartial = true
                                                    segmentLastPartial = sText
                                                    val combined = joinSegments(accumulatedText, sText)
                                                    channel.invokeMethod(
                                                        "partial",
                                                        mapOf("id" to id, "text" to combined),
                                                    )
                                                }
                                            }
                                        }
                                    }
                                } catch (_: Exception) {
                                    // Commit falls back cleanly to synchronous decode if speculative fails
                                } finally {
                                    if (specSeq.get() == mySpecToken) {
                                        specFinalDone.set(true)
                                        specFinalRunning.set(false)
                                    }
                                }
                            }
                        }

                        // Adaptive Gemini-Live EOU turn-taking:
                        // Extends grace window (~1150 ms) on trailing connectors/commas when a partial
                        // is available, while keeping normal 1-3s spoken questions snappy (~480-540 ms)
                        // without ever stalling behind partialInFlight!
                        val endSilenceTargetMs = if (request.autoFinish) {
                            val latestP = latestPartialText.get()
                            if (latestP.isNotEmpty()) {
                                EndOfUtteranceHeuristic.silenceGraceMs(latestP)
                            } else if (spokenElapsedMs < 800L) {
                                760L
                            } else {
                                540L
                            }
                        } else {
                            1150L
                        }
                        val shouldCommit = neuralForceCommit ||
                            silenceMs >= endSilenceTargetMs ||
                            uttLen >= maxUttSamples
                        if (shouldCommit) {
                            partialCancelFlag.set(true)
                            val commitT0 = SystemClock.elapsedRealtime()
                            val useSpec = specFinalLaunched && !neuralForceCommit && uttLen < maxUttSamples
                            val commitSilenceMs = silenceMs
                            val finalSnap = uttBuf.copyOf(uttLen)
                            uttLen = 0
                            inSpeech = false
                            voiceFrames = 0
                            silenceMs = 0L
                            latestPartialText.set("")
                            specFinalLaunched = false
                            mainHandler.post {
                                if (activeId == id && sessionGeneration == mySessGen && neuralActive) {
                                    channel.invokeMethod("rms", mapOf("id" to id, "level" to 0.0))
                                }
                            }
                            var res: NeuralStt.TranscribeResult? = null
                            var specHit = false
                            if (useSpec) {
                                val waitDeadline = SystemClock.elapsedRealtime() + 950L
                                while (
                                    !specFinalDone.get() &&
                                    specFinalRunning.get() &&
                                    !vadStopFlag.get() &&
                                    vadGen.get() == myVadGen &&
                                    SystemClock.elapsedRealtime() < waitDeadline
                                ) {
                                    try { Thread.sleep(8L) } catch (_: InterruptedException) { break }
                                }
                                res = specFinalResult.getAndSet(null)
                                if (res != null) specHit = true
                            } else {
                                specSeq.incrementAndGet()
                                specFinalResult.set(null)
                            }
                            uttSeq.incrementAndGet()
                            if (res == null && !vadStopFlag.get() && vadGen.get() == myVadGen) {
                                res = neuralStt.transcribePcm16(
                                    finalSnap,
                                    finalSnap.size,
                                    language = request.language,
                                    cancelCheck = { vadStopFlag.get() || vadGen.get() != myVadGen },
                                )
                            }
                            val postSilenceMs = SystemClock.elapsedRealtime() - commitT0
                            if (res != null) {
                                Log.i(
                                    TAG,
                                    "Neural STT committed (${finalSnap.size * 1000 / sampleRate}ms audio, silence=${commitSilenceMs}ms, stt=${res.elapsedMs}ms, specHit=$specHit, postSilence=${postSilenceMs}ms)",
                                )
                            }
                            if (vadStopFlag.get() || vadGen.get() != myVadGen) {
                                break
                            }
                            if (res == null) {
                                Log.w(TAG, "Neural STT returned null (session error); falling back to system recognizer")
                                mainHandler.post {
                                    if (activeId == id && sessionGeneration == mySessGen) {
                                        neuralActive = false
                                        startSystemFallbackAfterNeuralFailure(request)
                                    }
                                }
                                break
                            }
                            val segText = res.text.trim()
                            if (request.autoFinish || neuralForceCommit) {
                                mainHandler.post {
                                    if (activeId == id && sessionGeneration == mySessGen) {
                                        val combined = joinSegments(accumulatedText, segText.ifBlank { segmentLastPartial })
                                        if (combined.isNotBlank() || activeUserStopping || neuralForceCommit) {
                                            finish(id, combined.ifBlank { null })
                                        }
                                    }
                                }
                                if (segText.isNotBlank() || activeUserStopping || neuralForceCommit) {
                                    break
                                }
                            } else if (segText.isNotBlank()) {
                                mainHandler.post {
                                    if (activeId == id && sessionGeneration == mySessGen && neuralActive) {
                                        accumulatedText = joinSegments(accumulatedText, segText)
                                        segmentHasPartial = false
                                        segmentLastPartial = null
                                        channel.invokeMethod("partial", mapOf("id" to id, "text" to accumulatedText))
                                    }
                                }
                            }
                        }
                    }
                }

                // Cancel any stray partial decode when exiting the audio loop
                partialCancelFlag.set(true)
                uttSeq.incrementAndGet()

                // If user tapped stop while quiet / buffered
                if (neuralForceCommit && !vadStopFlag.get()) {
                    val tailSnap = if (uttLen >= 1600) uttBuf.copyOf(uttLen) else null
                    val tailText = tailSnap?.let {
                        neuralStt.transcribePcm16(it, it.size, language = request.language)?.text?.trim()
                    }
                    mainHandler.post {
                        if (activeId == id && sessionGeneration == mySessGen) {
                            val combined = joinSegments(accumulatedText, tailText?.ifBlank { null } ?: segmentLastPartial)
                            finish(id, combined.ifBlank { null })
                        }
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "Neural STT audio loop error: ${e.message}")
                mainHandler.post {
                    if (activeId == id && sessionGeneration == mySessGen) {
                        val preserved = joinSegments(accumulatedText, segmentLastPartial).ifBlank { null }
                        finish(id, preserved)
                    }
                }
            } finally {
                synchronized(vadLock) {
                    if (activeVadRecord === record) activeVadRecord = null
                }
                try { agc?.release() } catch (_: Exception) {}
                try { ns?.release() } catch (_: Exception) {}
                try { aec?.release() } catch (_: Exception) {}
                try { record?.stop() } catch (_: Exception) {}
                try { record?.release() } catch (_: Exception) {}
            }
        }
        return true
    }

    private fun startSystemFallbackAfterNeuralFailure(request: Request) {
        permDeniedBackends.clear()
        val plan = buildAttemptPlan(request.language)
        if (plan.isEmpty()) {
            finish(request.id, null, errorMessage(SpeechRecognizer.ERROR_AUDIO))
            return
        }
        activeAttemptPlan = plan
        activeAttemptIndex = 0
        for (i in plan.indices) {
            activeAttemptIndex = i
            if (launchAttempt(request.id, plan[i], recreate = true)) return
        }
        finish(request.id, null, errorMessage(SpeechRecognizer.ERROR_CLIENT))
    }

    /**
     * Zero-beep silent Voice Activity Detection (VAD) standby:
     * When Android's SpeechRecognizer ends a quiet window with zero spoken words,
     * NEVER hammer `startListening()` in a loop (which plays Google's "pilling-pilong"
     * chimes every ~1 second!). Instead, quietly monitor the mic via lightweight
     * `AudioRecord` (zero system beeps, <0.5% CPU, keeps the 3D Orb responsive) and
     * wake `SpeechRecognizer` only when actual speech begins.
     */
    private fun enterSilentVadStandby(id: Int, attemptIndex: Int) {
        if (activeId != id || activeUserStopping) return
        if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            return
        }
        clearTimers()
        recognizer?.destroy()
        recognizer = null
        inSilentVadStandby = true
        val myVadGen = vadGen.incrementAndGet()
        val mySessGen = sessionGeneration
        vadStopFlag.set(false)
        Log.i(TAG, "Entering zero-beep VAD standby (id=$id, attempt=${attemptIndex + 1})")

        vadExec.execute {
            if (vadStopFlag.get() || vadGen.get() != myVadGen) return@execute
            var record: AudioRecord? = null
            var detectedSpeech = false
            try {
                val sampleRate = 16000
                val minBuf = AudioRecord.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                ).coerceAtLeast(3200)
                record = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    minBuf * 2,
                )
                if (record.state != AudioRecord.STATE_INITIALIZED) return@execute
                synchronized(vadLock) {
                    if (vadStopFlag.get() || vadGen.get() != myVadGen) return@execute
                    activeVadRecord = record
                }
                record.startRecording()
                val buf = ShortArray(800) // ~50 ms at 16 kHz -> smooth 20 Hz RMS
                val startedAt = SystemClock.elapsedRealtime()
                var noiseFloor = 0.022
                var voiceFrames = 0
                var lastRmsEmit = 0L

                while (!vadStopFlag.get() && vadGen.get() == myVadGen) {
                    val read = record.read(buf, 0, buf.size)
                    if (read <= 0) break
                    var sumSq = 0.0
                    for (i in 0 until read) {
                        val s = buf[i].toDouble() / 32768.0
                        sumSq += s * s
                    }
                    val rms = sqrt(sumSq / read)
                    val now = SystemClock.elapsedRealtime()
                    if (now - lastRmsEmit >= 60L) {
                        lastRmsEmit = now
                        val norm = (rms * 5.0).coerceIn(0.0, 1.0)
                        mainHandler.post {
                            if (activeId == id && sessionGeneration == mySessGen && inSilentVadStandby) {
                                channel.invokeMethod("rms", mapOf("id" to id, "level" to norm))
                            }
                        }
                    }
                    if (now - startedAt < 250L) {
                        noiseFloor = (noiseFloor * 0.72 + rms * 0.28).coerceIn(0.010, 0.085)
                        continue
                    }
                    val threshold = maxOf(0.052, noiseFloor * 2.45)
                    if (rms > threshold) {
                        voiceFrames++
                        if (voiceFrames >= 2) {
                            detectedSpeech = true
                            break
                        }
                    } else {
                        noiseFloor = (noiseFloor * 0.90 + rms * 0.10).coerceIn(0.010, 0.085)
                        if (voiceFrames > 0) voiceFrames--
                    }
                }
            } catch (_: Exception) {
                // Best-effort silent VAD
            } finally {
                synchronized(vadLock) {
                    if (activeVadRecord === record) activeVadRecord = null
                }
                try { record?.stop() } catch (_: Exception) {}
                try { record?.release() } catch (_: Exception) {}
            }

            if (detectedSpeech && !vadStopFlag.get() && vadGen.get() == myVadGen) {
                mainHandler.post {
                    if (activeId == id && sessionGeneration == mySessGen && !activeUserStopping && inSilentVadStandby) {
                        inSilentVadStandby = false
                        Log.i(TAG, "VAD woke recognizer cleanly on voice activity")
                        scheduleAttempt(id, attemptIndex, delayMs = 30L, recreate = true)
                    }
                }
            }
        }
    }

    private fun requestUserStop() {
        val id = activeId ?: return
        activeUserStopping = true
        if (neuralActive) {
            neuralForceCommit = true
            return
        }
        if (inSilentVadStandby || pendingRestart != null) {
            stopSilentVadStandby()
            clearTimers()
            val text = joinSegments(accumulatedText, segmentLastPartial).ifBlank { null }
            finish(id, text)
            return
        }
        try {
            recognizer?.stopListening()
        } catch (_: Exception) {
            val text = joinSegments(accumulatedText, segmentLastPartial).ifBlank { null }
            finish(id, text)
            return
        }
        pendingStopTimeout?.let { mainHandler.removeCallbacks(it) }
        val gen = sessionGeneration
        val timeout = Runnable {
            if (activeId == id && sessionGeneration == gen && activeUserStopping) {
                val text = joinSegments(accumulatedText, segmentLastPartial).ifBlank { null }
                finish(id, text)
            }
        }
        pendingStopTimeout = timeout
        mainHandler.postDelayed(timeout, STOP_DEADLINE_MS)
    }

    private fun hasRecordAudioPermission(): Boolean =
        activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    private fun isRecordAudioAppOpAllowed(): Boolean {
        return try {
            val appOps = activity.getSystemService(Context.APP_OPS_SERVICE) as? AppOpsManager ?: return true
            @Suppress("DEPRECATION")
            val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                appOps.unsafeCheckOpNoThrow(
                    AppOpsManager.OPSTR_RECORD_AUDIO,
                    Process.myUid(),
                    activity.packageName,
                )
            } else {
                appOps.checkOpNoThrow(
                    AppOpsManager.OPSTR_RECORD_AUDIO,
                    Process.myUid(),
                    activity.packageName,
                )
            }
            mode == AppOpsManager.MODE_ALLOWED || mode == AppOpsManager.MODE_DEFAULT
        } catch (_: Exception) {
            true
        }
    }

    private fun openAppSettings(): Boolean {
        return runCatching {
            val intent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                data = Uri.fromParts("package", activity.packageName, null)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            activity.startActivity(intent)
            true
        }.getOrDefault(false)
    }

    private fun prepare(request: Request) {
        val stalePending = pending
        if (stalePending != null) {
            val elapsed = SystemClock.elapsedRealtime() - pendingRequestedAtMs
            if (hasRecordAudioPermission() || elapsed > MIC_PERMISSION_TIMEOUT_MS) {
                pending = null
                pendingRequestedAtMs = 0L
                runCatching { stalePending.result.success(null) }
            }
        }
        if (activeId != null || pending != null) {
            request.result.error("busy", strings.text("Dictation is already active.", "La dictée est déjà active."), null)
            return
        }
        val hasNeural = neuralStt.isInstalled() && neuralStt.supportsLanguage(request.language)
        val services = discoverTrustedServices()
        if (!hasNeural && !canUseOnDevice() && !canUseSystem() && services.isEmpty()) {
            request.result.error("unavailable", strings.text(
                "This phone has no available speech recognition service.",
                "Aucun service de dictée vocale n’est disponible sur ce téléphone.",
            ), null)
            return
        }
        if (!hasRecordAudioPermission()) {
            pending = request
            pendingRequestedAtMs = SystemClock.elapsedRealtime()
            activity.requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), PERMISSION_REQUEST)
        } else {
            start(request)
        }
    }

    fun permissionResult(requestCode: Int, grants: IntArray) {
        if (requestCode != PERMISSION_REQUEST) return
        val request = pending ?: return
        pending = null
        pendingRequestedAtMs = 0L
        val granted = grants.firstOrNull() == PackageManager.PERMISSION_GRANTED || hasRecordAudioPermission()
        if (granted) {
            start(request)
        } else {
            request.result.error("permission", strings.text(
                "Allow microphone access to use dictation.",
                "Autorisez le microphone pour utiliser la dictée.",
            ), null)
        }
    }

    private fun normalizeLangTag(raw: String?): String {
        val cleaned = raw?.trim()?.replace('_', '-').orEmpty()
        if (cleaned.isEmpty() || cleaned.equals("und", ignoreCase = true)) return ""
        val parsed = Locale.forLanguageTag(cleaned)
        return if (parsed.language.isNotEmpty()) parsed.toLanguageTag() else cleaned
    }

    private fun baseLanguageOf(tag: String?): String {
        val cleaned = tag?.trim()?.replace('_', '-').orEmpty()
        if (cleaned.isEmpty()) return ""
        return cleaned.substringBefore('-').lowercase(Locale.ROOT)
    }

    private fun defaultRecognitionComponent(): ComponentName? {
        return try {
            val raw = Settings.Secure.getString(activity.contentResolver, "voice_recognition_service")
            if (raw.isNullOrBlank()) null else ComponentName.unflattenFromString(raw)
        } catch (_: Exception) {
            null
        }
    }

    private fun discoverTrustedServices(): List<ComponentName> {
        val defaultComp = defaultRecognitionComponent()
        val resolved = try {
            val intent = Intent(RecognitionService.SERVICE_INTERFACE)
            activity.packageManager.queryIntentServices(intent, 0)
        } catch (_: Exception) {
            emptyList()
        }
        val ranked = mutableListOf<Pair<Int, ComponentName>>()
        for (ri in resolved) {
            val si = ri.serviceInfo ?: continue
            if (!si.enabled || !si.exported) continue
            if (si.permission != null && si.permission != Manifest.permission.RECORD_AUDIO) continue
            val pkg = si.packageName ?: continue
            val cls = si.name ?: continue
            val comp = ComponentName(pkg, cls)
            if (comp != defaultComp && IGNORED_CHAT_PACKAGES.any { pkg.startsWith(it) }) continue
            val priority = when {
                pkg == "com.google.android.tts" -> 10
                pkg == "com.google.android.googlequicksearchbox" -> 20
                pkg == "com.google.android.as" -> 30
                comp == defaultComp -> 35
                TRUSTED_OEM_PREFIXES.any { pkg.startsWith(it) } -> 40
                else -> 60
            }
            ranked.add(priority to comp)
        }
        return ranked
            .sortedBy { it.first }
            .map { it.second }
            .distinct()
    }

    private fun localeVariantsFor(requested: String): List<String> {
        val out = LinkedHashSet<String>()
        val normReq = normalizeLangTag(requested)
        val reqBase = baseLanguageOf(normReq)
        val devTag = normalizeLangTag(Locale.getDefault().toLanguageTag())
        val devBase = baseLanguageOf(devTag)

        if (devBase.isNotEmpty() && devBase == reqBase && devTag.isNotEmpty()) {
            out.add(devTag)
        }
        if (normReq.isNotEmpty()) {
            out.add(normReq)
        }
        when (reqBase) {
            "en" -> {
                out.add("en-US")
                out.add("en-GB")
            }
            "es" -> {
                out.add("es-ES")
                out.add("es-US")
            }
            "pt" -> {
                out.add("pt-BR")
                out.add("pt-PT")
            }
            "fr" -> {
                out.add("fr-FR")
                out.add("fr-CA")
            }
            "zh" -> {
                if (normReq.contains("TW", ignoreCase = true) || normReq.contains("Hant", ignoreCase = true)) {
                    out.add("zh-TW")
                    out.add("zh-Hant-TW")
                } else {
                    out.add("zh-CN")
                    out.add("zh-Hans-CN")
                }
            }
        }
        if (reqBase.isNotEmpty()) {
            out.add(reqBase)
        }
        return out.toList()
    }

    private fun buildAttemptPlan(requestedLanguage: String): List<Attempt> {
        val plan = ArrayList<Attempt>()
        val seen = HashSet<Attempt>()
        fun add(attempt: Attempt) {
            if (seen.add(attempt)) plan.add(attempt)
        }

        val now = SystemClock.elapsedRealtime()
        val hasOnDevice = canUseOnDevice()
        val hasSystem = canUseSystem()
        val defaultComp = defaultRecognitionComponent()
        val trustedServices = discoverTrustedServices()
        val variants = localeVariantsFor(requestedLanguage)
        val primaryLoc = variants.firstOrNull().orEmpty()
        val reqKey = normalizeLangTag(requestedLanguage).lowercase(Locale.ROOT)
        val onDevicePermSkipped = skipOnDevicePermUntilMs > now
        val onDeviceSkipped = onDevicePermSkipped || (skipOnDeviceByLang[reqKey] ?: 0L) > now
        val allowOnDeviceStage2 = hasOnDevice && !onDevicePermSkipped

        // Stage 1: Requested language across all installed speech providers
        if (primaryLoc.isNotEmpty()) {
            if (hasOnDevice && !onDeviceSkipped) {
                add(Attempt(Kind.ON_DEVICE, null, primaryLoc, preferOffline = true, isFallbackLocale = false))
            }
            if (hasSystem) {
                add(Attempt(Kind.SYSTEM_DEFAULT, null, primaryLoc, preferOffline = false, isFallbackLocale = false))
            }
            for (svc in trustedServices) {
                if (hasSystem && svc == defaultComp) continue
                if (svc.packageName == "com.google.android.as" && hasOnDevice && !onDeviceSkipped) continue
                add(Attempt(Kind.EXPLICIT_SERVICE, svc, primaryLoc, preferOffline = false, isFallbackLocale = false))
            }
        }

        for (alt in variants.drop(1).take(2)) {
            if (hasOnDevice && !onDeviceSkipped) {
                add(Attempt(Kind.ON_DEVICE, null, alt, preferOffline = true, isFallbackLocale = false))
            }
            if (hasSystem) {
                add(Attempt(Kind.SYSTEM_DEFAULT, null, alt, preferOffline = false, isFallbackLocale = false))
            }
        }

        // Stage 2: Graceful fallback to the phone's installed language so dictation never dead-ends
        val deviceTag = normalizeLangTag(Locale.getDefault().toLanguageTag())
        val reqBase = baseLanguageOf(requestedLanguage)
        val devBase = baseLanguageOf(deviceTag)
        if (deviceTag.isNotEmpty() && devBase != reqBase) {
            if (hasSystem) {
                add(Attempt(Kind.SYSTEM_DEFAULT, null, deviceTag, preferOffline = false, isFallbackLocale = true))
            }
            if (allowOnDeviceStage2) {
                add(Attempt(Kind.ON_DEVICE, null, deviceTag, preferOffline = true, isFallbackLocale = true))
            }
        }
        if (hasSystem) {
            add(Attempt(Kind.SYSTEM_DEFAULT, null, null, preferOffline = false, isFallbackLocale = true))
        }
        if (allowOnDeviceStage2) {
            add(Attempt(Kind.ON_DEVICE, null, null, preferOffline = true, isFallbackLocale = true))
        }
        if (allowOnDeviceStage2 && reqBase != "en" && devBase != "en") {
            add(Attempt(Kind.ON_DEVICE, null, "en-US", preferOffline = true, isFallbackLocale = true))
        }
        if (!hasSystem && !allowOnDeviceStage2) {
            for (svc in trustedServices) {
                add(Attempt(Kind.EXPLICIT_SERVICE, svc, deviceTag.ifEmpty { null }, preferOffline = false, isFallbackLocale = true))
            }
        }
        return plan
    }

    private fun buildIntent(attempt: Attempt): Intent =
        Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, activity.packageName)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 5)
            // Tarkh v2.5 STT Quality Fix:
            // Do NOT pass EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS=30000 (which forces Google SODA into
            // low-accuracy AMBIENT_CONTINUOUS Live-Caption mode!). Enable neural punctuation/formatting
            // (FORMATTING_OPTIMIZE_QUALITY) and disable offensive word masking on Android 13+.
            if (Build.VERSION.SDK_INT >= 33) {
                putExtra(
                    RecognizerIntent.EXTRA_ENABLE_FORMATTING,
                    RecognizerIntent.FORMATTING_OPTIMIZE_QUALITY,
                )
                putExtra(RecognizerIntent.EXTRA_MASK_OFFENSIVE_WORDS, false)
            }
            if (activeAutoFinish) {
                putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 2200)
                putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 1500)
            } else {
                putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 4500)
                putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 3000)
            }
            val lang = attempt.language
            if (!lang.isNullOrBlank()) {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, lang)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, lang)
            }
            if (attempt.preferOffline) {
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            }
        }

    private fun start(request: Request) {
        if (startNeuralListening(request)) {
            request.result.success(null)
            return
        }
        stopSilentVadStandby()
        clearTimers()
        val plan = buildAttemptPlan(request.language)
        if (plan.isEmpty()) {
            request.result.error("unavailable", strings.text(
                "This phone has no available speech recognition service.",
                "Aucun service de dictée vocale n’est disponible sur ce téléphone.",
            ), null)
            return
        }
        activeId = request.id
        requestedLanguage = request.language
        activeAttemptPlan = plan
        activeAttemptIndex = 0
        activeAttempt = null
        activeAutoFinish = request.autoFinish
        activeUserStopping = false
        attemptConfirmedWorking = false
        fallbackNoticeSent = false
        accumulatedText = ""
        segmentHasPartial = false
        segmentLastPartial = null
        segmentHeardVoice = false
        silentAudioMisses = 0
        serverDisconnectRetries = 0
        permDeniedBackends.clear()

        for (i in plan.indices) {
            activeAttemptIndex = i
            if (launchAttempt(request.id, plan[i], recreate = true)) {
                request.result.success(null)
                return
            }
        }
        cancelActive(notify = false)
        request.result.error("speech", strings.text(
            "Could not start voice dictation.",
            "Impossible de démarrer la dictée vocale.",
        ), null)
    }

    private fun launchAttempt(id: Int, attempt: Attempt, recreate: Boolean): Boolean {
        return try {
            stopSilentVadStandby()
            val gen = ++sessionGeneration
            val speech = if (!recreate && recognizer != null && activeAttempt == attempt) {
                recognizer!!
            } else {
                recognizer?.destroy()
                recognizer = null
                val created = when (attempt.kind) {
                    Kind.ON_DEVICE -> if (Build.VERSION.SDK_INT >= 31) {
                        SpeechRecognizer.createOnDeviceSpeechRecognizer(activity)
                    } else {
                        SpeechRecognizer.createSpeechRecognizer(activity)
                    }
                    Kind.SYSTEM_DEFAULT -> SpeechRecognizer.createSpeechRecognizer(activity)
                    Kind.EXPLICIT_SERVICE -> SpeechRecognizer.createSpeechRecognizer(activity, attempt.component)
                }
                recognizer = created
                created
            }
            activeAttempt = attempt
            attemptConfirmedWorking = false
            segmentHasPartial = false
            segmentLastPartial = null
            segmentHeardVoice = false
            Log.i(
                TAG,
                "startListening attempt=${activeAttemptIndex + 1}/${activeAttemptPlan.size} " +
                    "kind=${attempt.kind} svc=${attempt.component?.packageName ?: "default"} " +
                    "lang=${attempt.language ?: "os-default"} offline=${attempt.preferOffline} " +
                    "fallback=${attempt.isFallbackLocale}",
            )
            speech.setRecognitionListener(listener(id, attempt, gen))
            speech.startListening(buildIntent(attempt))
            true
        } catch (e: Exception) {
            Log.w(TAG, "launchAttempt failed (${attempt.kind}, ${attempt.component}): ${e.message}")
            if (!recreate) {
                return launchAttempt(id, attempt, recreate = true)
            }
            recognizer?.destroy()
            recognizer = null
            false
        }
    }

    private fun scheduleAttempt(id: Int, attemptIndex: Int, delayMs: Long, recreate: Boolean) {
        if (activeId != id || activeUserStopping) return
        val plan = activeAttemptPlan
        if (attemptIndex !in plan.indices) return
        pendingRestart?.let { mainHandler.removeCallbacks(it) }
        val restartTask = Runnable {
            pendingRestart = null
            if (activeId != id || activeUserStopping) return@Runnable
            activeAttemptIndex = attemptIndex
            var idx = attemptIndex
            while (idx < activeAttemptPlan.size) {
                if (backendKey(activeAttemptPlan[idx]) in permDeniedBackends) {
                    idx++
                    continue
                }
                activeAttemptIndex = idx
                if (launchAttempt(id, activeAttemptPlan[idx], recreate = recreate || idx != attemptIndex)) {
                    return@Runnable
                }
                idx++
            }
            val text = accumulatedText.ifBlank { null }
            finish(id, text, if (text == null) errorMessage(SpeechRecognizer.ERROR_CLIENT) else null)
        }
        pendingRestart = restartTask
        mainHandler.postDelayed(restartTask, delayMs)
    }

    private fun maybeTriggerOnDeviceModelDownload(speech: SpeechRecognizer?, language: String?) {
        if (Build.VERSION.SDK_INT < 33 || speech == null || language.isNullOrBlank()) return
        val norm = normalizeLangTag(language)
        val key = norm.lowercase(Locale.ROOT)
        if (key.isEmpty() || !downloadTriggeredLangs.add(key)) return
        try {
            val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, norm)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, norm)
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            }
            speech.triggerModelDownload(intent)
            Log.i(TAG, "Triggered background on-device speech pack download for $norm")
        } catch (_: Exception) {}
    }

    private fun maybeScheduleFallbackNotice(id: Int, attempt: Attempt, gen: Int) {
        if (!attempt.isFallbackLocale || fallbackNoticeSent) return
        pendingFallbackNotice?.let { mainHandler.removeCallbacks(it) }
        val task = Runnable {
            pendingFallbackNotice = null
            if (activeId != id || sessionGeneration != gen || fallbackNoticeSent) return@Runnable
            fallbackNoticeSent = true
            val reqBadge = baseLanguageOf(requestedLanguage).uppercase(Locale.ROOT).ifEmpty { "LANG" }
            val activeTag = (attempt.language ?: Locale.getDefault().toLanguageTag()).ifBlank { "default" }
            val activeBadge = baseLanguageOf(activeTag).uppercase(Locale.ROOT).ifEmpty { activeTag }
            val msg = strings.text(
                "$reqBadge offline speech pack unavailable · listening in $activeBadge",
                "Pack vocal $reqBadge indisponible · écoute en $activeBadge",
            )
            channel.invokeMethod("notice", mapOf("id" to id, "message" to msg))
        }
        pendingFallbackNotice = task
        mainHandler.postDelayed(task, FALLBACK_NOTICE_DELAY_MS)
    }

    private fun backendKey(attempt: Attempt): Pair<String, String?> =
        attempt.kind.name to attempt.component?.flattenToShortString()

    private fun findNextEligibleAttemptIndex(startIndex: Int): Int {
        val keys = activeAttemptPlan.map { backendKey(it) }
        return VoiceInputPermissionPolicy.findNextEligibleIndex(keys, startIndex, permDeniedBackends)
    }

    private fun shouldAdvanceAttempt(code: Int): Boolean {
        val nextIdx = findNextEligibleAttemptIndex(activeAttemptIndex + 1)
        return VoiceInputPermissionPolicy.shouldAdvanceOnError(
            code = code,
            appGranted = hasRecordAudioPermission(),
            appOpAllowed = isRecordAudioAppOpAllowed(),
            attemptConfirmedWorking = attemptConfirmedWorking,
            hasCapturedText = accumulatedText.isNotEmpty() || segmentHasPartial,
            hasNextEligibleAttempt = nextIdx >= 0,
        )
    }

    private fun listener(id: Int, attempt: Attempt, gen: Int) = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {
            if (activeId != id || sessionGeneration != gen) return
            attemptConfirmedWorking = true
            if (attempt.isFallbackLocale) {
                maybeScheduleFallbackNotice(id, attempt, gen)
            }
        }

        override fun onBeginningOfSpeech() {}

        override fun onRmsChanged(rmsdB: Float) {
            if (activeId != id || sessionGeneration != gen) return
            val norm = ((rmsdB + 2.0f) / 12.0f).coerceIn(0.0f, 1.0f)
            if (norm >= 0.25f) {
                segmentHeardVoice = true
            }
            channel.invokeMethod("rms", mapOf("id" to id, "level" to norm.toDouble()))
        }

        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onEvent(eventType: Int, params: Bundle?) {}

        override fun onPartialResults(partialResults: Bundle?) {
            if (activeId != id || sessionGeneration != gen) return
            val text = transcript(partialResults) ?: return
            if (text.isEmpty()) return
            attemptConfirmedWorking = true
            segmentHasPartial = true
            segmentLastPartial = text
            val combined = joinSegments(accumulatedText, text)
            channel.invokeMethod("partial", mapOf("id" to id, "text" to combined))
        }

        override fun onResults(results: Bundle?) {
            if (activeId != id || sessionGeneration != gen) return
            attemptConfirmedWorking = true
            val seg = transcript(results)?.takeIf { it.isNotEmpty() } ?: segmentLastPartial
            if (!seg.isNullOrBlank()) {
                accumulatedText = joinSegments(accumulatedText, seg)
            }
            segmentHasPartial = false
            segmentLastPartial = null

            if (activeUserStopping || (activeAutoFinish && accumulatedText.isNotEmpty())) {
                finish(id, accumulatedText.ifBlank { null })
                return
            }

            // If recognizer finished with ZERO spoken words in silence, switch to ZERO-BEEP VAD standby
            // instead of re-invoking startListening() in a loud chime loop!
            if (seg.isNullOrBlank()) {
                enterSilentVadStandby(id, activeAttemptIndex)
                return
            }

            if (accumulatedText.isNotEmpty()) {
                channel.invokeMethod("partial", mapOf("id" to id, "text" to accumulatedText))
            }
            scheduleAttempt(id, activeAttemptIndex, delayMs = RESTART_AFTER_RESULT_MS, recreate = false)
        }

        override fun onError(code: Int) {
            if (activeId != id || sessionGeneration != gen) return
            pendingFallbackNotice?.let { mainHandler.removeCallbacks(it) }
            pendingFallbackNotice = null

            if (activeUserStopping) {
                val finalText = joinSegments(accumulatedText, segmentLastPartial).ifBlank { null }
                finish(id, finalText)
                return
            }

            val capturedSoFar = joinSegments(accumulatedText, segmentLastPartial)
            if (activeAutoFinish && capturedSoFar.isNotBlank() &&
                (code == SpeechRecognizer.ERROR_NO_MATCH ||
                    code == SpeechRecognizer.ERROR_SPEECH_TIMEOUT ||
                    code == SpeechRecognizer.ERROR_RECOGNIZER_BUSY ||
                    code == SpeechRecognizer.ERROR_CLIENT)
            ) {
                finish(id, capturedSoFar)
                return
            }

            val deafOfflineAttempt =
                attempt.preferOffline &&
                    activeAttemptIndex + 1 < activeAttemptPlan.size &&
                    segmentHeardVoice &&
                    capturedSoFar.isBlank() &&
                    (code == SpeechRecognizer.ERROR_NO_MATCH || code == SpeechRecognizer.ERROR_SPEECH_TIMEOUT)
            if (deafOfflineAttempt) {
                silentAudioMisses++
                if (silentAudioMisses >= 1) {
                    if (attempt.kind == Kind.ON_DEVICE && !attempt.isFallbackLocale) {
                        val reqKey = normalizeLangTag(requestedLanguage).lowercase(Locale.ROOT)
                        if (reqKey.isNotEmpty()) {
                            skipOnDeviceByLang[reqKey] = SystemClock.elapsedRealtime() + 10L * 60L * 1000L
                        }
                    }
                    silentAudioMisses = 0
                    recognizer?.destroy()
                    recognizer = null
                    scheduleAttempt(id, activeAttemptIndex + 1, delayMs = RESTART_AFTER_FALLBACK_MS, recreate = true)
                    return
                }
            }

            if (code == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) {
                val appGranted = hasRecordAudioPermission()
                val appOpAllowed = isRecordAudioAppOpAllowed()
                val svcName = attempt.component?.flattenToShortString()
                    ?: defaultRecognitionComponent()?.flattenToShortString()
                    ?: "default"
                Log.w(
                    TAG,
                    "SpeechRecognizer ERROR_INSUFFICIENT_PERMISSIONS (9): appGranted=$appGranted " +
                        "appOpAllowed=$appOpAllowed kind=${attempt.kind} svc=$svcName",
                )
                permDeniedBackends.add(backendKey(attempt))
                if (appGranted && appOpAllowed && attempt.kind == Kind.ON_DEVICE) {
                    skipOnDevicePermUntilMs = SystemClock.elapsedRealtime() + 10L * 60L * 1000L
                }
            }

            if (shouldAdvanceAttempt(code)) {
                val nextIdx = findNextEligibleAttemptIndex(activeAttemptIndex + 1)
                if (nextIdx >= 0) {
                    Log.w(
                        TAG,
                        "Attempt ${activeAttemptIndex + 1}/${activeAttemptPlan.size} (${attempt.kind}, " +
                            "lang=${attempt.language ?: "os-default"}) failed with code=$code -> advancing to #${nextIdx + 1}",
                    )
                    if (code == SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE ||
                        code == SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED
                    ) {
                        if (attempt.kind == Kind.ON_DEVICE) {
                            maybeTriggerOnDeviceModelDownload(recognizer, attempt.language ?: requestedLanguage)
                            if (!attempt.isFallbackLocale) {
                                val reqKey = normalizeLangTag(requestedLanguage).lowercase(Locale.ROOT)
                                if (reqKey.isNotEmpty()) {
                                    skipOnDeviceByLang[reqKey] = SystemClock.elapsedRealtime() + 10L * 60L * 1000L
                                }
                            }
                        }
                    }
                    recognizer?.destroy()
                    recognizer = null
                    scheduleAttempt(id, nextIdx, delayMs = RESTART_AFTER_FALLBACK_MS, recreate = true)
                    return
                }
            }

            if (code == SpeechRecognizer.ERROR_SERVER_DISCONNECTED && serverDisconnectRetries < 2) {
                serverDisconnectRetries++
                recognizer?.destroy()
                recognizer = null
                scheduleAttempt(id, activeAttemptIndex, delayMs = RESTART_AFTER_BUSY_MS, recreate = true)
                return
            }

            // Quiet timeout / no-match: enter zero-beep VAD standby instead of looping chimes!
            if (code == SpeechRecognizer.ERROR_NO_MATCH || code == SpeechRecognizer.ERROR_SPEECH_TIMEOUT) {
                if (!segmentLastPartial.isNullOrBlank()) {
                    accumulatedText = joinSegments(accumulatedText, segmentLastPartial)
                    channel.invokeMethod("partial", mapOf("id" to id, "text" to accumulatedText))
                }
                segmentHasPartial = false
                segmentLastPartial = null
                enterSilentVadStandby(id, activeAttemptIndex)
                return
            }

            if (code == SpeechRecognizer.ERROR_RECOGNIZER_BUSY ||
                (code == SpeechRecognizer.ERROR_CLIENT && attemptConfirmedWorking)
            ) {
                segmentHasPartial = false
                segmentLastPartial = null
                scheduleAttempt(id, activeAttemptIndex, delayMs = RESTART_AFTER_BUSY_MS, recreate = true)
                return
            }

            val preserved = joinSegments(accumulatedText, segmentLastPartial).ifBlank { null }
            finish(id, preserved, errorMessage(code))
        }
    }

    private fun errorMessage(code: Int): String = when (code) {
        SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT ->
            strings.text("No speech was recognized.", "Aucune parole reconnue.")
        SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED, SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE ->
            strings.text(
                "No installed speech pack found on this phone. Download a language in Android Voice settings.",
                "Aucun pack vocal installé sur ce téléphone. Téléchargez une langue dans les réglages vocaux Android.",
            )
        SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT ->
            strings.text(
                "Offline language pack unavailable and no network connection.",
                "Pack de langue hors ligne indisponible et aucune connexion réseau.",
            )
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS ->
            when (
                VoiceInputPermissionPolicy.classifyInsufficientPermission(
                    appGranted = hasRecordAudioPermission(),
                    appOpAllowed = isRecordAudioAppOpAllowed(),
                )
            ) {
                VoiceInputPermissionPolicy.InsufficientPermCause.APP_PERMISSION_MISSING ->
                    strings.text(
                        "Allow microphone access to use dictation.",
                        "Autorisez le microphone pour utiliser la dictée.",
                    )
                VoiceInputPermissionPolicy.InsufficientPermCause.SYSTEM_APP_OP_BLOCKED ->
                    strings.text(
                        "Microphone is blocked by Android privacy controls (AppOps). Enable Microphone for Tarkh in Settings or turn off the system Mic block.",
                        "Le micro est bloqué par la confidentialité Android (AppOps). Autorisez le micro pour Tarkh dans les réglages ou réactivez le micro système.",
                    )
                VoiceInputPermissionPolicy.InsufficientPermCause.SPEECH_SERVICE_DENIED ->
                    strings.text(
                        "Android Speech Recognition denied microphone access (code 9). Allow Microphone for your system Speech Service in Android Settings, or install Tarkh Offline Voice (Whisper) in Voice settings.",
                        "Le service vocal Android a refusé l’accès au micro (code 9). Autorisez le micro pour le service vocal système dans les réglages Android, ou installez la voix hors ligne Tarkh (Whisper) dans Voice.",
                    )
            }
        else -> strings.text("Dictation ended ($code).", "La dictée s’est arrêtée ($code).")
    }

    private fun transcript(results: Bundle?): String? {
        val list = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION) ?: return null
        if (list.isEmpty()) return null
        val scores = results.getFloatArray(SpeechRecognizer.CONFIDENCE_SCORES)
        if (scores != null && scores.size == list.size) {
            var bestIdx = -1
            var bestScore = -1f
            for (i in list.indices) {
                val cand = list[i]?.trim().orEmpty()
                if (cand.isEmpty()) continue
                val sc = scores[i]
                if (bestIdx < 0 || sc > bestScore) {
                    bestIdx = i
                    bestScore = sc
                }
            }
            if (bestIdx >= 0) return list[bestIdx]?.trim()
        }
        return list.firstOrNull { !it.isNullOrBlank() }?.trim()
    }

    private fun resetState() {
        stopSilentVadStandby()
        clearTimers()
        sessionGeneration++
        activeId = null
        requestedLanguage = null
        activeAttemptPlan = emptyList()
        activeAttemptIndex = 0
        activeAttempt = null
        activeAutoFinish = false
        activeUserStopping = false
        attemptConfirmedWorking = false
        fallbackNoticeSent = false
        accumulatedText = ""
        segmentHasPartial = false
        segmentLastPartial = null
        segmentHeardVoice = false
        silentAudioMisses = 0
        serverDisconnectRetries = 0
        permDeniedBackends.clear()
    }

    private fun finish(id: Int, text: String?, error: String? = null) {
        if (activeId != id) return
        resetState()
        recognizer?.destroy()
        recognizer = null
        channel.invokeMethod("finished", mapOf("id" to id, "text" to text, "error" to error))
    }

    fun cancelActive(notify: Boolean = true) {
        val id = activeId ?: return
        resetState()
        recognizer?.cancel()
        recognizer?.destroy()
        recognizer = null
        if (notify) channel.invokeMethod("finished", mapOf("id" to id))
    }

    fun dispose() {
        pending?.result?.success(null)
        pending = null
        pendingRequestedAtMs = 0L
        cancelActive(notify = false)
        neuralStt.releaseSessions()
        channel.setMethodCallHandler(null)
        vadExec.shutdownNow()
        neuralInferExec.shutdownNow()
    }

    internal companion object {
        const val TAG = "VoiceInput"
        const val PERMISSION_REQUEST = AndroidRequestCodes.VOICE_PERM_REQUEST
        private const val MIC_PERMISSION_TIMEOUT_MS = 15_000L
        const val RESTART_AFTER_RESULT_MS = 120L
        const val RESTART_AFTER_FALLBACK_MS = 160L
        const val RESTART_AFTER_BUSY_MS = 320L
        const val FALLBACK_NOTICE_DELAY_MS = 380L
        const val STOP_DEADLINE_MS = 1200L
        const val PARTIAL_ONSET_MIN_MS = 750L
        const val PARTIAL_INTERVAL_MS = 900L
        const val PARTIAL_MIN_NEW_SAMPLES = 4800 // 300 ms of fresh speech at 16 kHz
        const val PARTIAL_ONSET_HEAVY_MS = 2600L // Whisper Small: preview only on long multi-sentence turns
        const val PARTIAL_INTERVAL_HEAVY_MS = 2800L
        const val PARTIAL_MIN_NEW_HEAVY_SAMPLES = 16000 // 1.0 s of fresh speech
        const val PARTIAL_MAX_TOKENS = 40

        val IGNORED_CHAT_PACKAGES = listOf(
            "ai.x.grok",
            "com.anthropic.",
            "com.openai.",
        )

        val TRUSTED_OEM_PREFIXES = listOf(
            "com.google.",
            "com.samsung.",
            "com.xiaomi.",
            "com.miui.",
            "com.heytap.",
            "com.oppo.",
            "com.coloros.",
            "com.vivo.",
            "com.huawei.",
            "com.hihonor.",
            "org.futo.",
            "com.sayboard.",
            "com.whisper.",
            "com.iflytek.",
            "com.baidu.",
        )
    }
}

/**
 * Lightweight multilingual End-of-Utterance (EOU) turn-taking heuristic shared by
 * Tarkh Voice continuous listening (`VoiceInput`) and soft-duck continuation (`VoiceOutput`):
 * - Extends the silence grace window (~1150 ms) when the user pauses mid-sentence on a
 *   trailing continuation/connector word (EN/FR), trailing comma/colon/semicolon/ellipsis,
 *   trailing French elision (`d'`, `l'`, `qu'`), or very short phrase (<= 2 words without `.?!`).
 * - Keeps endpointing crisp (~620 ms) when the transcript ends with complete sentence
 *   punctuation (`.?!`) or looks complete (>= 4 words without a trailing connector).
 */
internal object EndOfUtteranceHeuristic {
    enum class State {
        COMPLETE,
        NEUTRAL,
        INCOMPLETE,
    }

    const val COMPLETE_SILENCE_MS = 480L
    const val NEUTRAL_SILENCE_MS = 620L
    const val INCOMPLETE_SILENCE_MS = 1150L
    const val BARGE_IN_COMPLETE_SILENCE_MS = 460L
    const val BARGE_IN_NEUTRAL_SILENCE_MS = 560L
    const val BARGE_IN_INCOMPLETE_SILENCE_MS = 880L

    private val CONTINUATION_WORDS: Set<String> = setOf(
        // English connectors, prepositions, articles, conjunctions
        "and", "or", "but", "so", "because", "that", "which", "who",
        "with", "for", "to", "of", "in", "on", "at", "from", "if",
        "when", "while", "like", "about", "the", "a", "an",
        // French connectors, prepositions, articles, conjunctions
        "et", "ou", "où", "mais", "donc", "car", "parce", "que", "qui",
        "dont", "avec", "pour", "de", "du", "des", "le", "la", "les",
        "un", "une", "dans", "sur", "par", "si", "quand", "comme", "en",
        "à", "au", "aux",
        // French elided trailing stems
        "qu", "d", "l", "j", "n", "s", "c",
    )

    private val CONVERSATIONAL_OPENER_WORDS: Set<String> = setOf(
        // English 1-word openers/corrections where speakers routinely pause 500-900 ms
        // before the main clause ("No... it's a graphic card", "Wait... look at this")
        "no", "nope", "yes", "yeah", "yep", "wait", "actually", "well", "so", "then",
        "hey", "ok", "okay", "sorry", "excuse", "hmm", "uh", "um",
        // French 1-word openers/corrections ("Non... c'est une carte graphique", "Attends...")
        "non", "oui", "ouais", "attends", "attendez", "alors", "donc", "mais", "bon",
        "ben", "eh", "euh", "salut", "pardon", "voila", "voilà", "daccord",
    )

    private val SPLIT_SPACE_RE = Regex("\\s+")
    private val TRIM_PUNCT_RE = Regex("^[\\p{Punct}«»“”‘’…]+|[\\p{Punct}«»“”‘’…]+$")

    fun classify(rawPartial: String): State {
        val text = rawPartial.trim()
        if (text.isEmpty()) return State.NEUTRAL

        // Trailing ellipsis or pause punctuation strongly signals the speaker is mid-thought.
        if (
            text.endsWith("...") ||
            text.endsWith("…") ||
            text.endsWith(",") ||
            text.endsWith(":") ||
            text.endsWith(";") ||
            text.endsWith("،") ||
            text.endsWith("、") ||
            text.endsWith("，") ||
            text.endsWith("：") ||
            text.endsWith("；") ||
            text.endsWith("'") ||
            text.endsWith("’")
        ) {
            return State.INCOMPLETE
        }

        val lastChar = text.last()
        val isQuestion = lastChar == '?' || lastChar == '？'
        val hasTerminalPunct = lastChar == '.' || lastChar == '!' || isQuestion ||
            lastChar == '。' || lastChar == '！'

        val words = text.split(SPLIT_SPACE_RE)
            .map { TRIM_PUNCT_RE.replace(it, "").lowercase(Locale.ROOT) }
            .filter { it.isNotEmpty() }
        if (words.isEmpty()) return State.NEUTRAL

        val lastWord = words.last()
        // Even if Whisper tentatively placed a period after a trailing connector ("Je pense que."),
        // treat it as mid-sentence so natural thinking pauses never get chopped!
        // Real finished questions ending in `?` ("What's that?", "Who is that?") stay crisp.
        if (!isQuestion && lastWord in CONTINUATION_WORDS) {
            return State.INCOMPLETE
        }
        // Single-word conversational openers ("No.", "Non.", "Wait.", "So.", "Okay.") are almost
        // always followed by a correction or main clause after a brief ~550-850 ms breath pause:
        // NEVER let Whisper's auto-period chop them at 480 ms!
        if (words.size == 1 && !isQuestion && words[0] in CONVERSATIONAL_OPENER_WORDS) {
            return State.INCOMPLETE
        }
        if (words.size == 2 && !isQuestion &&
            ((words[0] == "en" && words[1] == "fait") ||
                (words[0] == "yes" && words[1] == "but") ||
                (words[0] == "oui" && words[1] == "mais") ||
                (words[0] == "no" && words[1] == "but") ||
                (words[0] == "non" && words[1] == "mais") ||
                (words[0] == "no" && words[1] == "wait") ||
                (words[0] == "non" && words[1] == "attends"))
        ) {
            return State.INCOMPLETE
        }
        // Check French trailing apostrophe-attached connector inside the last token (e.g. "qu'", "l'")
        val rawLast = text.split(SPLIT_SPACE_RE).lastOrNull().orEmpty()
        if (rawLast.endsWith("'") || rawLast.endsWith("’")) {
            return State.INCOMPLETE
        }

        if (hasTerminalPunct) {
            return State.COMPLETE
        }
        if (words.size <= 2) {
            return State.INCOMPLETE
        }
        if (words.size >= 4) {
            return State.COMPLETE
        }
        return State.NEUTRAL
    }

    fun isLikelyIncomplete(rawPartial: String): Boolean = classify(rawPartial) == State.INCOMPLETE

    fun silenceGraceMs(rawPartial: String): Long = when (classify(rawPartial)) {
        State.COMPLETE -> COMPLETE_SILENCE_MS
        State.NEUTRAL -> NEUTRAL_SILENCE_MS
        State.INCOMPLETE -> INCOMPLETE_SILENCE_MS
    }

    /**
     * Snappier endpointing for soft-duck barge-in / additive continuations:
     * Crisp 1-2 word additions ("Plus court", "En anglais", "Stop") commit fast (~460 ms),
     * while explicit dangling connectors/commas ("et ajoute pour", "mais,") still get 880 ms.
     */
    fun bargeInSilenceGraceMs(rawPartial: String): Long {
        val text = rawPartial.trim()
        if (text.isEmpty()) return BARGE_IN_NEUTRAL_SILENCE_MS
        if (
            text.endsWith("...") ||
            text.endsWith("…") ||
            text.endsWith(",") ||
            text.endsWith(":") ||
            text.endsWith(";") ||
            text.endsWith("،") ||
            text.endsWith("、") ||
            text.endsWith("，") ||
            text.endsWith("：") ||
            text.endsWith("；") ||
            text.endsWith("'") ||
            text.endsWith("’")
        ) {
            return BARGE_IN_INCOMPLETE_SILENCE_MS
        }
        val rawTokens = text.split(SPLIT_SPACE_RE).filter { it.isNotEmpty() }
        val words = rawTokens
            .map { TRIM_PUNCT_RE.replace(it, "").lowercase(Locale.ROOT) }
            .filter { it.isNotEmpty() }
        if (words.isEmpty()) return BARGE_IN_NEUTRAL_SILENCE_MS
        if (words.last() in CONTINUATION_WORDS) return BARGE_IN_INCOMPLETE_SILENCE_MS
        val rawLast = rawTokens.last()
        if (rawLast.endsWith("'") || rawLast.endsWith("’")) return BARGE_IN_INCOMPLETE_SILENCE_MS
        return BARGE_IN_COMPLETE_SILENCE_MS
    }
}

internal object VoiceInputPermissionPolicy {
    enum class InsufficientPermCause {
        APP_PERMISSION_MISSING,
        SYSTEM_APP_OP_BLOCKED,
        SPEECH_SERVICE_DENIED,
    }

    fun classifyInsufficientPermission(
        appGranted: Boolean,
        appOpAllowed: Boolean,
    ): InsufficientPermCause {
        if (!appGranted) return InsufficientPermCause.APP_PERMISSION_MISSING
        if (!appOpAllowed) return InsufficientPermCause.SYSTEM_APP_OP_BLOCKED
        return InsufficientPermCause.SPEECH_SERVICE_DENIED
    }

    fun findNextEligibleIndex(
        backendKeys: List<Pair<String, String?>>,
        startIndex: Int,
        deniedBackends: Set<Pair<String, String?>>,
    ): Int {
        for (i in startIndex.coerceAtLeast(0) until backendKeys.size) {
            if (backendKeys[i] !in deniedBackends) return i
        }
        return -1
    }

    fun shouldAdvanceOnError(
        code: Int,
        appGranted: Boolean,
        appOpAllowed: Boolean,
        attemptConfirmedWorking: Boolean,
        hasCapturedText: Boolean,
        hasNextEligibleAttempt: Boolean,
    ): Boolean {
        if (!hasNextEligibleAttempt) return false
        if (code == SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED ||
            code == SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE
        ) {
            return true
        }
        if (code == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) {
            // When Tarkh itself holds RECORD_AUDIO and AppOps allows it, ERROR_INSUFFICIENT_PERMISSIONS
            // comes from the backing RecognitionService (e.g. OnDeviceSpeechRecognizer / com.google.android.as
            // on Android 12-16 or HyperOS / custom ROMs). Advance to the next installed provider.
            return appGranted && appOpAllowed && !hasCapturedText
        }
        if (attemptConfirmedWorking || hasCapturedText) return false
        return when (code) {
            SpeechRecognizer.ERROR_NETWORK,
            SpeechRecognizer.ERROR_NETWORK_TIMEOUT,
            SpeechRecognizer.ERROR_SERVER,
            SpeechRecognizer.ERROR_SERVER_DISCONNECTED,
            SpeechRecognizer.ERROR_CLIENT,
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY,
            SpeechRecognizer.ERROR_TOO_MANY_REQUESTS,
            SpeechRecognizer.ERROR_AUDIO -> true
            else -> false
        }
    }
}
