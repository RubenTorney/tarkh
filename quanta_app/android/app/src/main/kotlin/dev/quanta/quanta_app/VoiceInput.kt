package dev.quanta.quanta_app

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodChannel
import java.util.Locale

internal class VoiceInput(
    private val activity: Activity,
    messenger: BinaryMessenger,
    private val strings: NativeStrings,
) {
    private enum class Mode {
        ON_DEVICE,
        SYSTEM_PREFER_OFFLINE,
        SYSTEM_STANDARD,
    }

    private val channel = MethodChannel(messenger, "dev.quanta/speech_input")
    private val mainHandler = Handler(Looper.getMainLooper())
    private var recognizer: SpeechRecognizer? = null
    private var activeId: Int? = null
    private var activeLanguage: String? = null
    private var activeMode: Mode? = null
    private var sessionGeneration: Int = 0
    private var activeUserStopping = false
    private var modeConfirmedWorking = false
    private var accumulatedText = ""
    private var segmentHasPartial = false
    private var segmentLastPartial: String? = null
    private var consecutiveSilentRestarts = 0
    private var pendingRestart: Runnable? = null
    private var pendingStopTimeout: Runnable? = null
    private var pending: Request? = null
    private var skipOnDeviceUntilMs: Long = 0L

    private data class Request(
        val id: Int,
        val language: String,
        val result: MethodChannel.Result,
    )

    init {
        channel.setMethodCallHandler { call, result ->
            when (call.method) {
                "start" -> prepare(Request(
                    requireNotNull(call.argument<Int>("id")),
                    call.argument<String>("language") ?: Locale.getDefault().toLanguageTag(),
                    result,
                ))
                "stop" -> {
                    requestUserStop()
                    result.success(null)
                }
                "cancel" -> {
                    pending?.result?.success(null)
                    pending = null
                    cancelActive()
                    result.success(null)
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
    }

    private fun requestUserStop() {
        val id = activeId ?: return
        activeUserStopping = true
        // If we are currently in the brief restart gap between utterance segments, finish immediately.
        if (pendingRestart != null) {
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
        // Safety deadline so tapping Stop can never leave the mic button stuck in stopping state.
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

    private fun prepare(request: Request) {
        if (activeId != null || pending != null) {
            request.result.error("busy", strings.text("Dictation is already active.", "La dictée est déjà active."), null)
            return
        }
        if (!canUseOnDevice() && !canUseSystem()) {
            request.result.error("unavailable", strings.text(
                "This phone has no available speech recognition service.",
                "Aucun service de dictée vocale n’est disponible sur ce téléphone.",
            ), null)
            return
        }
        if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pending = request
            activity.requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), permissionRequest)
        } else {
            start(request)
        }
    }

    fun permissionResult(requestCode: Int, grants: IntArray) {
        if (requestCode != permissionRequest) return
        val request = pending ?: return
        pending = null
        if (grants.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            start(request)
        } else {
            request.result.error("permission", strings.text(
                "Allow microphone access to use dictation.",
                "Autorisez le microphone pour utiliser la dictée.",
            ), null)
        }
    }

    private fun initialMode(): Mode {
        val now = SystemClock.elapsedRealtime()
        return when {
            canUseOnDevice() && now >= skipOnDeviceUntilMs -> Mode.ON_DEVICE
            canUseSystem() -> Mode.SYSTEM_PREFER_OFFLINE
            else -> Mode.ON_DEVICE
        }
    }

    private fun nextFallbackMode(current: Mode): Mode? = when (current) {
        Mode.ON_DEVICE -> if (canUseSystem()) Mode.SYSTEM_PREFER_OFFLINE else null
        Mode.SYSTEM_PREFER_OFFLINE -> if (canUseSystem()) Mode.SYSTEM_STANDARD else null
        Mode.SYSTEM_STANDARD -> null
    }

    private fun buildIntent(language: String, mode: Mode): Intent =
        Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, activity.packageName)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            // Hint long pause tolerance on engines that honor silence extras;
            // continuous segment restart handles engines that still cut off on pauses.
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 8000L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 6000L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS, 10000L)
            if (language.isNotBlank()) {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, language)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, language)
            }
            if (mode == Mode.ON_DEVICE || mode == Mode.SYSTEM_PREFER_OFFLINE) {
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            }
        }

    private fun start(request: Request) {
        clearTimers()
        val mode = initialMode()
        activeId = request.id
        activeLanguage = request.language
        activeUserStopping = false
        modeConfirmedWorking = false
        accumulatedText = ""
        segmentHasPartial = false
        segmentLastPartial = null
        consecutiveSilentRestarts = 0
        if (launchRecognizer(request.id, request.language, mode, recreate = true)) {
            request.result.success(null)
        } else {
            val fallback = nextFallbackMode(mode)
            if (fallback != null && launchRecognizer(request.id, request.language, fallback, recreate = true)) {
                request.result.success(null)
            } else {
                cancelActive(notify = false)
                request.result.error("speech", strings.text(
                    "Could not start voice dictation.",
                    "Impossible de démarrer la dictée vocale.",
                ), null)
            }
        }
    }

    private fun launchRecognizer(id: Int, language: String, mode: Mode, recreate: Boolean): Boolean {
        return try {
            val gen = ++sessionGeneration
            val speech = if (!recreate && recognizer != null && activeMode == mode) {
                recognizer!!
            } else {
                recognizer?.destroy()
                recognizer = null
                val created = if (mode == Mode.ON_DEVICE && Build.VERSION.SDK_INT >= 31) {
                    SpeechRecognizer.createOnDeviceSpeechRecognizer(activity)
                } else {
                    SpeechRecognizer.createSpeechRecognizer(activity)
                }
                recognizer = created
                created
            }
            activeMode = mode
            segmentHasPartial = false
            segmentLastPartial = null
            speech.setRecognitionListener(listener(id, mode, gen))
            speech.startListening(buildIntent(language, mode))
            true
        } catch (_: Exception) {
            if (!recreate) {
                return launchRecognizer(id, language, mode, recreate = true)
            }
            recognizer?.destroy()
            recognizer = null
            false
        }
    }

    private fun scheduleSegmentRestart(id: Int, mode: Mode, delayMs: Long, recreate: Boolean) {
        if (activeId != id || activeUserStopping) return
        pendingRestart?.let { mainHandler.removeCallbacks(it) }
        val lang = activeLanguage ?: Locale.getDefault().toLanguageTag()
        val restartTask = Runnable {
            pendingRestart = null
            if (activeId != id || activeUserStopping) return@Runnable
            if (!launchRecognizer(id, lang, mode, recreate = recreate)) {
                val text = accumulatedText.ifBlank { null }
                finish(id, text, if (text == null) errorMessage(SpeechRecognizer.ERROR_CLIENT) else null)
            }
        }
        pendingRestart = restartTask
        mainHandler.postDelayed(restartTask, delayMs)
    }

    private fun maybeTriggerOnDeviceModelDownload(speech: SpeechRecognizer?, language: String) {
        if (Build.VERSION.SDK_INT < 33 || speech == null || language.isBlank()) return
        try {
            speech.triggerModelDownload(buildIntent(language, Mode.ON_DEVICE))
        } catch (_: Exception) {
            // Best-effort background language pack download; fallback recognizer takes over immediately.
        }
    }

    private fun shouldFallback(mode: Mode, code: Int): Boolean {
        if (modeConfirmedWorking || accumulatedText.isNotEmpty() || segmentHasPartial) return false
        return when (code) {
            SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED,
            SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE -> true
            SpeechRecognizer.ERROR_NETWORK,
            SpeechRecognizer.ERROR_NETWORK_TIMEOUT,
            SpeechRecognizer.ERROR_SERVER,
            SpeechRecognizer.ERROR_CLIENT,
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> mode != Mode.SYSTEM_STANDARD
            else -> false
        }
    }

    private fun listener(id: Int, mode: Mode, gen: Int) = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {
            if (activeId != id || sessionGeneration != gen) return
            modeConfirmedWorking = true
        }

        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onEvent(eventType: Int, params: Bundle?) {}

        override fun onPartialResults(partialResults: Bundle?) {
            if (activeId != id || sessionGeneration != gen) return
            val text = transcript(partialResults) ?: return
            if (text.isEmpty()) return
            modeConfirmedWorking = true
            segmentHasPartial = true
            segmentLastPartial = text
            consecutiveSilentRestarts = 0
            val combined = joinSegments(accumulatedText, text)
            channel.invokeMethod("partial", mapOf("id" to id, "text" to combined))
        }

        override fun onResults(results: Bundle?) {
            if (activeId != id || sessionGeneration != gen) return
            modeConfirmedWorking = true
            val seg = transcript(results)?.takeIf { it.isNotEmpty() } ?: segmentLastPartial
            if (!seg.isNullOrBlank()) {
                accumulatedText = joinSegments(accumulatedText, seg)
                consecutiveSilentRestarts = 0
            }
            segmentHasPartial = false
            segmentLastPartial = null

            if (activeUserStopping) {
                finish(id, accumulatedText.ifBlank { null })
                return
            }

            // Emit finalized segment cleanly, then stay listening until user taps Stop.
            if (accumulatedText.isNotEmpty()) {
                channel.invokeMethod("partial", mapOf("id" to id, "text" to accumulatedText))
            }
            scheduleSegmentRestart(id, mode, delayMs = RESTART_AFTER_RESULT_MS, recreate = false)
        }

        override fun onError(code: Int) {
            if (activeId != id || sessionGeneration != gen) return

            // User explicitly tapped Stop: commit everything captured so far cleanly without error.
            if (activeUserStopping) {
                val finalText = joinSegments(accumulatedText, segmentLastPartial).ifBlank { null }
                finish(id, finalText)
                return
            }

            // Try fallback recognizer tier if this tier failed before ever working.
            val fallback = nextFallbackMode(mode)
            if (fallback != null && shouldFallback(mode, code)) {
                val lang = activeLanguage ?: Locale.getDefault().toLanguageTag()
                if (mode == Mode.ON_DEVICE &&
                    (code == SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE ||
                        code == SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED)
                ) {
                    maybeTriggerOnDeviceModelDownload(recognizer, lang)
                    skipOnDeviceUntilMs = SystemClock.elapsedRealtime() + 30L * 60L * 1000L
                }
                val retryLang = if (fallback == Mode.SYSTEM_STANDARD &&
                    (code == SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED ||
                        code == SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE)
                ) {
                    Locale.getDefault().toLanguageTag().ifBlank { lang }
                } else {
                    lang
                }
                activeLanguage = retryLang
                mainHandler.post {
                    if (activeId != id || activeUserStopping) return@post
                    if (!launchRecognizer(id, retryLang, fallback, recreate = true)) {
                        finish(id, null, errorMessage(code))
                    }
                }
                return
            }

            // Continuous dictation mode: natural pauses trigger NO_MATCH / SPEECH_TIMEOUT (and rare BUSY on restart).
            // Commit any captured partial words and seamlessly keep listening until user taps Stop.
            val isPauseOrTransient =
                code == SpeechRecognizer.ERROR_NO_MATCH ||
                    code == SpeechRecognizer.ERROR_SPEECH_TIMEOUT ||
                    code == SpeechRecognizer.ERROR_RECOGNIZER_BUSY ||
                    (code == SpeechRecognizer.ERROR_CLIENT && modeConfirmedWorking)

            if (isPauseOrTransient) {
                if (!segmentLastPartial.isNullOrBlank()) {
                    accumulatedText = joinSegments(accumulatedText, segmentLastPartial)
                    consecutiveSilentRestarts = 0
                    channel.invokeMethod("partial", mapOf("id" to id, "text" to accumulatedText))
                } else {
                    consecutiveSilentRestarts++
                }
                segmentHasPartial = false
                segmentLastPartial = null

                if (consecutiveSilentRestarts <= MAX_SILENT_RESTARTS) {
                    val needRecreate = code == SpeechRecognizer.ERROR_RECOGNIZER_BUSY ||
                        code == SpeechRecognizer.ERROR_CLIENT
                    val delay = if (needRecreate) RESTART_AFTER_BUSY_MS else RESTART_AFTER_SILENCE_MS
                    scheduleSegmentRestart(id, mode, delayMs = delay, recreate = needRecreate)
                    return
                }
                // Safety auto-close only after several minutes of uninterrupted silence.
                val text = accumulatedText.ifBlank { null }
                finish(id, text, if (text == null) errorMessage(code) else null)
                return
            }

            // Fatal error: preserve any already-dictated text instead of throwing it away.
            val preserved = joinSegments(accumulatedText, segmentLastPartial).ifBlank { null }
            finish(id, preserved, errorMessage(code))
        }
    }

    private fun errorMessage(code: Int): String = when (code) {
        SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT ->
            strings.text("No speech was recognized.", "Aucune parole reconnue.")
        SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED, SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE ->
            strings.text(
                "The phone’s language is unavailable for dictation.",
                "La langue du téléphone est indisponible pour la dictée.",
            )
        SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT ->
            strings.text(
                "Offline language pack unavailable and no network connection.",
                "Pack de langue hors ligne indisponible et aucune connexion réseau.",
            )
        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS ->
            strings.text(
                "Allow microphone access to use dictation.",
                "Autorisez le microphone pour utiliser la dictée.",
            )
        else -> strings.text("Dictation ended ($code).", "La dictée s’est arrêtée ($code).")
    }

    private fun transcript(results: Bundle?) =
        results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.trim()

    private fun resetState() {
        clearTimers()
        sessionGeneration++
        activeId = null
        activeLanguage = null
        activeMode = null
        activeUserStopping = false
        modeConfirmedWorking = false
        accumulatedText = ""
        segmentHasPartial = false
        segmentLastPartial = null
        consecutiveSilentRestarts = 0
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
        cancelActive(notify = false)
        channel.setMethodCallHandler(null)
    }

    private companion object {
        const val permissionRequest = 5202
        const val RESTART_AFTER_RESULT_MS = 80L
        const val RESTART_AFTER_SILENCE_MS = 120L
        const val RESTART_AFTER_BUSY_MS = 300L
        const val STOP_DEADLINE_MS = 1200L
        const val MAX_SILENT_RESTARTS = 60
    }
}
