package dev.quanta.quanta_app

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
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
    private val channel = MethodChannel(messenger, "dev.quanta/speech_input")
    private var recognizer: SpeechRecognizer? = null
    private var activeId: Int? = null
    private var pending: Request? = null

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
                    recognizer?.stopListening()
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

    private fun prepare(request: Request) {
        if (activeId != null || pending != null) {
            request.result.error("busy", strings.text("Dictation is already active.", "La dictée est déjà active."), null)
            return
        }
        if (Build.VERSION.SDK_INT < 31 || !SpeechRecognizer.isOnDeviceRecognitionAvailable(activity)) {
            request.result.error("unavailable", strings.text(
                "This phone has no available on-device speech recognition service.",
                "Le service de dictée hors ligne est indisponible sur ce téléphone.",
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

    private fun start(request: Request) {
        if (Build.VERSION.SDK_INT < 31) return
        try {
            val speech = SpeechRecognizer.createOnDeviceSpeechRecognizer(activity)
            recognizer = speech
            activeId = request.id
            speech.setRecognitionListener(listener(request.id))
            speech.startListening(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, request.language)
                putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            })
            request.result.success(null)
        } catch (error: Exception) {
            cancelActive(notify = false)
            request.result.error("speech", strings.text(
                "Could not start offline dictation.",
                "Impossible de démarrer la dictée hors ligne.",
            ), null)
        }
    }

    private fun listener(id: Int) = object : RecognitionListener {
        override fun onReadyForSpeech(params: Bundle?) {}
        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onEvent(eventType: Int, params: Bundle?) {}

        override fun onPartialResults(partialResults: Bundle?) {
            if (activeId != id) return
            val text = transcript(partialResults) ?: return
            channel.invokeMethod("partial", mapOf("id" to id, "text" to text))
        }

        override fun onResults(results: Bundle?) {
            finish(id, transcript(results))
        }

        override fun onError(code: Int) {
            if (activeId != id) return
            val detail = when (code) {
                SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT ->
                    strings.text("No speech was recognized.", "Aucune parole reconnue.")
                SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED, SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE ->
                    strings.text(
                        "The phone’s language is unavailable for offline dictation.",
                        "La langue du téléphone est indisponible pour la dictée hors ligne.",
                    )
                else -> strings.text("Dictation ended ($code).", "La dictée s’est arrêtée ($code).")
            }
            finish(id, null, detail)
        }
    }

    private fun transcript(results: Bundle?) =
        results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.trim()

    private fun finish(id: Int, text: String?, error: String? = null) {
        if (activeId != id) return
        activeId = null
        recognizer?.destroy()
        recognizer = null
        channel.invokeMethod("finished", mapOf("id" to id, "text" to text, "error" to error))
    }

    fun cancelActive(notify: Boolean = true) {
        val id = activeId ?: return
        activeId = null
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
    }
}
