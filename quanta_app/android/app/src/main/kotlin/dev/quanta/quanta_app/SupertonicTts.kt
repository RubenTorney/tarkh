package dev.quanta.quanta_app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.ActivityManager
import android.content.Context
import android.os.Debug
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.text.Normalizer
import java.util.Random
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin on-device Supertonic 3 ONNX neural speech synthesizer:
 * - 31 languages natively (`en`, `fr`, `es`, `de`, `it`, `pt`, `ja`, `ko`, `ar`, `ru`, `hi`, ...)
 * - 10 studio-grade voices (5 female F1..F5 + 5 male M1..M5), 51.7 KB each
 * - 44.1 kHz studio mono audio, zero espeak-ng / C++ G2P dependency
 * - ~138 MB on-demand download (fp16 encoder + Q8 denoiser + fp16 vocoder)
 * - Auto-releases ONNX sessions when idle so text chat keeps 0 MiB TTS RAM overhead
 */
internal class SupertonicTts(private val context: Context) {
    data class VoicePreset(
        val id: String,
        val name: String,
        val gender: String, // "female" | "male"
        val style: String,
    )

    private data class PackFile(
        val relPath: String,
        val url: String,
        val approxBytes: Long,
    )

    private val rootDir = File(context.filesDir, "voices/supertonic3")
    private val loadLock = Any()
    private val idleHandler = Handler(Looper.getMainLooper())
    private val unloadExec = Executors.newSingleThreadExecutor()
    private val idleUnloadRunnable = Runnable {
        if (!keepWarm) unloadSessionsAsync()
    }
    private val downloading = AtomicBoolean(false)
    private val cancelDownloadFlag = AtomicBoolean(false)
    @Volatile private var keepWarm: Boolean = false
    @Volatile private var lastProgressPct: Double = 0.0
    @Volatile private var lastProgressMsg: String = ""
    @Volatile private var lastActiveSource: String? = null

    private var env: OrtEnvironment? = null
    private var encoderSession: OrtSession? = null
    private var denoiserSession: OrtSession? = null
    private var decoderSession: OrtSession? = null
    private var vocab: Map<String, Long>? = null
    private val styleCache = HashMap<String, FloatArray>()

    private fun isLowFreeRam(): Boolean {
        return try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return false
            val mi = ActivityManager.MemoryInfo()
            am.getMemoryInfo(mi)
            // Only switch to slow sequential per-chunk offload when critically low (< 950 MiB free).
            // Resident Supertonic 3 sessions take ~170 MiB and cut first-audio latency by >1,300 ms.
            mi.availMem < 996_147_200L
        } catch (_: Exception) {
            false
        }
    }

    fun setKeepWarm(warm: Boolean) {
        keepWarm = warm
        if (warm) {
            idleHandler.removeCallbacks(idleUnloadRunnable)
            prewarmAsync()
        } else {
            scheduleIdleUnload()
        }
    }

    private fun scheduleIdleUnload() {
        idleHandler.removeCallbacks(idleUnloadRunnable)
        if (keepWarm) return
        // Keep ONNX sessions warm during active voice sessions (10 min fallback); releaseSessions() unloads immediately on exit.
        idleHandler.postDelayed(idleUnloadRunnable, 600_000L)
    }

    fun prewarmAsync() {
        if (!isInstalled() || isLowFreeRam()) return
        try {
            unloadExec.execute {
                synchronized(loadLock) {
                    if (ensureLoadedLocked(stagedLowRam = false)) {
                        scheduleIdleUnload()
                    }
                }
            }
        } catch (_: Exception) {}
    }

    private fun openSession(ortEnv: OrtEnvironment, rel: String, useArena: Boolean = true): OrtSession {
        // Cap at 3 fast threads with spinning DISABLED so Supertonic synthesis never starves
        // quanta_core's 6 decode threads on 8-core mobile SoCs, while keeping fast BFCArena +
        // RunOptions arena shrinkage on the heavy denoiser & vocoder!
        val threads = max(2, min(3, Runtime.getRuntime().availableProcessors() / 2))
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
            setCPUArenaAllocator(useArena)
            setMemoryPatternOptimization(false)
            addConfigEntry("session.use_device_allocator_for_initializers", "0")
            addConfigEntry("session.set_denormal_as_zero", "1")
            addConfigEntry("session.intra_op.allow_spinning", "0")
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        return opts.use { ortEnv.createSession(File(rootDir, rel).absolutePath, it) }
    }

    private fun createShrinkRunOptions(): OrtSession.RunOptions? = try {
        OrtSession.RunOptions().apply {
            addRunConfigEntry("memory.enable_memory_arena_shrinkage", "cpu:0")
        }
    } catch (_: Exception) {
        null
    }

    companion object {
        private const val TAG = "SupertonicTts"
        const val SAMPLE_RATE = 44100
        private const val CHUNK_SIZE = 512 * 6 // 3072 samples per latent frame
        private const val LATENT_CHANNELS = 144
        private const val STYLE_FLOATS = 101 * 128 // 12,928 floats (51,712 bytes)
        private const val BASE_URL = "https://huggingface.co/open-world-group/Supertonic-3-ONNX/resolve/main"

        val SUPPORTED_LANGS: Set<String> = setOf(
            "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et",
            "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl",
            "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi",
        )

        val PRESETS: List<VoicePreset> = listOf(
            VoicePreset("F1", "Clara", "female", "Warm & clear"),
            VoicePreset("F2", "Maya", "female", "Bright & natural"),
            VoicePreset("F3", "Elena", "female", "Calm & studio"),
            VoicePreset("F4", "Sofia", "female", "Expressive"),
            VoicePreset("F5", "Nora", "female", "Soft & crisp"),
            VoicePreset("M1", "Lucas", "male", "Balanced & clear"),
            VoicePreset("M2", "Marcus", "male", "Deep & calm"),
            VoicePreset("M3", "Hugo", "male", "Dynamic"),
            VoicePreset("M4", "Leo", "male", "Conversational"),
            VoicePreset("M5", "Adam", "male", "Studio narrator"),
        )

        private val PACK_FILES: List<PackFile> = buildList {
            add(PackFile("tokenizer.json", "$BASE_URL/tokenizer.json", 185_000L))
            add(PackFile("onnx/text_encoder_fp16.onnx", "$BASE_URL/onnx/text_encoder_fp16.onnx", 20_820_000L))
            add(PackFile("onnx/latent_denoiser_quantized.onnx", "$BASE_URL/onnx/latent_denoiser_quantized.onnx", 65_480_000L))
            add(PackFile("onnx/voice_decoder_fp16.onnx", "$BASE_URL/onnx/voice_decoder_fp16.onnx", 50_790_000L))
            for (preset in PRESETS) {
                add(PackFile("voices/${preset.id}.bin", "$BASE_URL/voices/${preset.id}.bin", 51_712L))
            }
        }

        val TOTAL_PACK_BYTES: Long = PACK_FILES.sumOf { it.approxBytes }

        fun normalizeLangCode(rawLanguage: String): String? {
            val code = rawLanguage.trim().lowercase().split('-', '_').firstOrNull().orEmpty()
            return if (SUPPORTED_LANGS.contains(code)) code else null
        }
    }

    fun isInstalled(): Boolean {
        return PACK_FILES.all { pf ->
            val f = File(rootDir, pf.relPath)
            f.isFile && f.length() >= (pf.approxBytes * 0.85).toLong()
        }
    }

    fun isDownloading(): Boolean = downloading.get()

    fun installedSizeMb(): Double {
        if (!rootDir.exists()) return 0.0
        var total = 0L
        rootDir.walkTopDown().filter { it.isFile }.forEach { total += it.length() }
        return total / (1024.0 * 1024.0)
    }

    fun statusMap(activeVoiceId: String): Map<String, Any?> = mapOf(
        "installed" to isInstalled(),
        "downloading" to downloading.get(),
        "progress" to lastProgressPct,
        "status" to lastProgressMsg,
        "activeSource" to lastActiveSource,
        "sizeMb" to 138,
        "installedMb" to ((installedSizeMb() * 10).toInt() / 10.0),
        "voiceId" to activeVoiceId,
        "voices" to PRESETS.map {
            mapOf(
                "id" to it.id,
                "name" to it.name,
                "gender" to it.gender,
                "style" to it.style,
            )
        },
    )

    fun cancelDownload() {
        cancelDownloadFlag.set(true)
    }

    fun deletePack() {
        cancelDownloadFlag.set(true)
        unloadSessions()
        try {
            rootDir.deleteRecursively()
        } catch (_: Exception) {}
        lastProgressPct = 0.0
        lastProgressMsg = ""
    }

    fun downloadPack(
        onProgress: (percent: Double, downloadedMb: Double, totalMb: Double, status: String, activeSource: String?) -> Unit,
    ): Boolean {
        val totalMb = TOTAL_PACK_BYTES / (1024.0 * 1024.0)
        if (isInstalled()) {
            lastProgressPct = 1.0
            lastProgressMsg = "ready"
            onProgress(1.0, totalMb, totalMb, "ready", lastActiveSource)
            return true
        }
        if (!downloading.compareAndSet(false, true)) {
            return false
        }
        cancelDownloadFlag.set(false)
        val sourcePref = DownloadSourceStore.get(context)
        val preferChina = DownloadSourceResolver.prefersChinaMirrors(
            languageCode = DownloadSourceStore.getLanguageCode(context),
        )
        var preferredSessionSource: DownloadSource? = null
        val deadRepoSources = mutableSetOf<Pair<DownloadSource, String>>()
        lastActiveSource = DownloadSourceResolver.priorityOrder(sourcePref, preferChina).first().code
        try {
            rootDir.mkdirs()
            var doneBytes = 0L
            for (pf in PACK_FILES) {
                val target = File(rootDir, pf.relPath)
                if (target.isFile && target.length() >= (pf.approxBytes * 0.90).toLong()) {
                    doneBytes += target.length()
                }
            }
            for (pf in PACK_FILES) {
                if (cancelDownloadFlag.get()) {
                    lastProgressMsg = "cancelled"
                    onProgress(lastProgressPct, doneBytes / (1024.0 * 1024.0), totalMb, "cancelled", lastActiveSource)
                    return false
                }
                val target = File(rootDir, pf.relPath)
                target.parentFile?.mkdirs()
                if (target.isFile && target.length() >= (pf.approxBytes * 0.90).toLong()) {
                    continue
                }
                val part = File(target.parentFile, "${target.name}.part")
                val opened = DownloadSourceResolver.openWithFailover(
                    rawUrl = pf.url,
                    preference = sourcePref,
                    preferChinaMirrors = preferChina,
                    preferredSource = preferredSessionSource,
                    deadRepoSources = deadRepoSources,
                    cancelled = cancelDownloadFlag,
                    userAgent = "Tarkh-Android/2.5",
                    onTryingSource = { cand ->
                        lastActiveSource = cand.sourceCode
                        lastProgressMsg = "downloading"
                        onProgress(
                            lastProgressPct.coerceIn(0.01, 0.99),
                            doneBytes / (1024.0 * 1024.0),
                            totalMb,
                            "downloading",
                            cand.sourceCode,
                        )
                    },
                )
                if (!opened.candidate.isDirect) {
                    preferredSessionSource = opened.candidate.source
                }
                lastActiveSource = opened.candidate.sourceCode
                val conn = opened.connection
                try {
                    val buf = ByteArray(64 * 1024)
                    var lastEmitMs = 0L
                    BufferedInputStream(conn.inputStream, 64 * 1024).use { input ->
                        FileOutputStream(part).use { out ->
                            while (true) {
                                if (cancelDownloadFlag.get()) {
                                    part.delete()
                                    lastProgressMsg = "cancelled"
                                    onProgress(lastProgressPct, doneBytes / (1024.0 * 1024.0), totalMb, "cancelled", lastActiveSource)
                                    return false
                                }
                                val read = input.read(buf)
                                if (read <= 0) break
                                out.write(buf, 0, read)
                                doneBytes += read
                                val now = System.currentTimeMillis()
                                if (now - lastEmitMs >= 160L) {
                                    lastEmitMs = now
                                    val pct = (doneBytes.toDouble() / TOTAL_PACK_BYTES.toDouble()).coerceIn(0.0, 0.99)
                                    lastProgressPct = pct
                                    lastProgressMsg = "downloading"
                                    onProgress(pct, doneBytes / (1024.0 * 1024.0), totalMb, "downloading", lastActiveSource)
                                }
                            }
                        }
                    }
                    if (target.exists()) target.delete()
                    if (!part.renameTo(target)) {
                        part.copyTo(target, overwrite = true)
                        part.delete()
                    }
                } finally {
                    conn.disconnect()
                }
            }
            val ok = isInstalled()
            lastProgressPct = if (ok) 1.0 else 0.0
            lastProgressMsg = if (ok) "ready" else "error"
            onProgress(lastProgressPct, TOTAL_PACK_BYTES / (1024.0 * 1024.0), totalMb, lastProgressMsg, lastActiveSource)
            return ok
        } catch (e: InterruptedException) {
            lastProgressMsg = "cancelled"
            onProgress(lastProgressPct, 0.0, totalMb, "cancelled", lastActiveSource)
            return false
        } catch (e: Exception) {
            Log.e(TAG, "Voice pack download failed: ${e.message}")
            lastProgressMsg = "error"
            onProgress(lastProgressPct, 0.0, TOTAL_PACK_BYTES / (1024.0 * 1024.0), "error", lastActiveSource)
            return false
        } finally {
            downloading.set(false)
        }
    }

    private fun ensureVocabLoaded(): Boolean = synchronized(loadLock) {
        if (vocab != null && env != null) return true
        if (!isInstalled()) return false
        return try {
            val tokJson = JSONObject(File(rootDir, "tokenizer.json").readText(Charsets.UTF_8))
            val vocabObj = tokJson.getJSONObject("model").getJSONObject("vocab")
            val parsedVocab = HashMap<String, Long>(vocabObj.length() * 2)
            val keys = vocabObj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                parsedVocab[k] = vocabObj.getLong(k)
            }
            vocab = parsedVocab
            if (env == null) env = OrtEnvironment.getEnvironment()
            true
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to load Supertonic 3 vocab/env: ${t.javaClass.simpleName}: ${t.message}")
            false
        }
    }

    private fun ensureLoadedLocked(stagedLowRam: Boolean): Boolean {
        if (!ensureVocabLoaded()) return false
        if (stagedLowRam) {
            // In low-RAM offload mode, release any previously resident sessions first.
            unloadSessionsLocked()
            return true
        }
        if (encoderSession != null && denoiserSession != null && decoderSession != null) {
            return true
        }
        return synchronized(OnnxLoadGate.lock) {
            if (encoderSession != null && denoiserSession != null && decoderSession != null) {
                return@synchronized true
            }
            try {
                val t0 = System.currentTimeMillis()
                val h0 = Debug.getNativeHeapAllocatedSize()
                val ortEnv = env ?: OrtEnvironment.getEnvironment().also { env = it }
                // Tiny 20 MiB text_encoder runs once in ~35 ms -> arena=false saves a redundant BFCArena!
                encoderSession = openSession(ortEnv, "onnx/text_encoder_fp16.onnx", useArena = false)
                val h1 = Debug.getNativeHeapAllocatedSize()
                denoiserSession = openSession(ortEnv, "onnx/latent_denoiser_quantized.onnx", useArena = true)
                val h2 = Debug.getNativeHeapAllocatedSize()
                decoderSession = openSession(ortEnv, "onnx/voice_decoder_fp16.onnx", useArena = true)
                val h3 = Debug.getNativeHeapAllocatedSize()
                Log.i(
                    TAG,
                    "Supertonic 3 loaded in ${System.currentTimeMillis() - t0} ms " +
                        "(resident, arena=den+voc+shrink, memPattern=off, nativeHeap=+${(h1 - h0) / 1048576}/+${(h2 - h1) / 1048576}/+${(h3 - h2) / 1048576}MiB tot=${h3 / 1048576}MiB)",
                )
                true
            } catch (t: Throwable) {
                Log.e(TAG, "Failed to load Supertonic 3 ONNX sessions: ${t.javaClass.simpleName}: ${t.message}")
                unloadSessionsLocked()
                false
            }
        }
    }

    private fun loadStyleLocked(voiceId: String): FloatArray? {
        val safeId = PRESETS.firstOrNull { it.id.equals(voiceId, ignoreCase = true) }?.id ?: "F1"
        styleCache[safeId]?.let { return it }
        val file = File(rootDir, "voices/$safeId.bin")
        if (!file.isFile) return null
        val bytes = file.readBytes()
        if (bytes.size < STYLE_FLOATS * 4) return null
        val out = FloatArray(STYLE_FLOATS)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out)
        styleCache[safeId] = out
        return out
    }

    /**
     * Synthesizes a single utterance chunk to signed 16-bit LE PCM at 44,100 Hz.
     * Returns null if pack is missing, language unsupported, or cancelled via [activeGen].
     */
    fun synthesizeChunkPcm16(
        rawText: String,
        rawLanguage: String,
        voiceId: String,
        speed: Float = 1.05f,
        steps: Int = 5,
        activeGen: AtomicLong,
        expectedGen: Long,
    ): ByteArray? {
        val lang = normalizeLangCode(rawLanguage) ?: return null
        if (activeGen.get() != expectedGen) return null
        val cleaned = normalizeTextForSupertonic(rawText, lang)
        if (cleaned.isEmpty()) return null
        val stagedLowRam = isLowFreeRam()

        return synchronized(loadLock) {
            idleHandler.removeCallbacks(idleUnloadRunnable)
            if (activeGen.get() != expectedGen) return@synchronized null
            if (!ensureLoadedLocked(stagedLowRam)) return@synchronized null
            val styleFloats = loadStyleLocked(voiceId) ?: return@synchronized null
            val voc = vocab ?: return@synchronized null
            val ortEnv = env ?: return@synchronized null
            val tokenIds = tokenize(cleaned, voc)
            if (tokenIds.isEmpty()) return@synchronized null
            val synthT0 = System.currentTimeMillis()
            var encMs = 0L
            var denMs = 0L
            var vocMs = 0L
            val shrinkRunOpts = createShrinkRunOptions()
            try {
                val seqLen = tokenIds.size
                val attnMask = LongArray(seqLen) { 1L }
                val styleShape = longArrayOf(1L, 101L, 128L)

                OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(tokenIds), longArrayOf(1L, seqLen.toLong())).use { idsTensor ->
                    OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(attnMask), longArrayOf(1L, seqLen.toLong())).use { maskTensor ->
                        OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(styleFloats), styleShape).use { styleTensor ->
                            val encInputs = mapOf(
                                "input_ids" to idsTensor,
                                "attention_mask" to maskTensor,
                                "style" to styleTensor,
                            )
                            var encOutFlat: FloatArray
                            var encOutShape: LongArray
                            var durSec: Float
                            val encT0 = System.currentTimeMillis()
                            val encSess = if (stagedLowRam) openSession(ortEnv, "onnx/text_encoder_fp16.onnx", useArena = false) else (encoderSession ?: return@synchronized null)
                            try {
                                // text_encoder_fp16 is intentionally opened with useArena = false (tiny ~20 MiB);
                                // NEVER pass memory.enable_memory_arena_shrinkage to a non-arena session or ORT throws ORT_INVALID_ARGUMENT!
                                encSess.run(encInputs).use { encRes ->
                                    val encVal = encRes[0] as OnnxTensor
                                    encOutShape = encVal.info.shape
                                    val fb = encVal.floatBuffer
                                    encOutFlat = FloatArray(fb.remaining())
                                    fb.get(encOutFlat)

                                    val durVal = encRes[1] as OnnxTensor
                                    val db = durVal.floatBuffer
                                    val rawDur = if (db.hasRemaining()) db.get() else 1.5f
                                    val safeDur = if (!rawDur.isFinite() || rawDur <= 0f) 1.5f else rawDur
                                    durSec = (safeDur / speed.coerceIn(0.75f, 1.45f)).coerceIn(0.25f, 35.0f)
                                }
                            } finally {
                                if (stagedLowRam) try { encSess.close() } catch (_: Exception) {}
                            }
                            encMs = System.currentTimeMillis() - encT0
                            if (activeGen.get() != expectedGen) return@synchronized null

                            val wavLen = max(CHUNK_SIZE, (durSec * SAMPLE_RATE).toInt())
                            val latentLen = max(1, (wavLen + CHUNK_SIZE - 1) / CHUNK_SIZE)
                            val rng = Random(42L + seqLen.toLong())
                            var noisy = FloatArray(LATENT_CHANNELS * latentLen) { rng.nextGaussian().toFloat() }
                            val latentMask = LongArray(latentLen) { 1L }
                            val numStepsArr = floatArrayOf(steps.toFloat())

                            val denT0 = System.currentTimeMillis()
                            val denSess = if (stagedLowRam) openSession(ortEnv, "onnx/latent_denoiser_quantized.onnx") else (denoiserSession ?: return@synchronized null)
                            try {
                                OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(encOutFlat), encOutShape).use { encOutTensor ->
                                    OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(latentMask), longArrayOf(1L, latentLen.toLong())).use { lMaskTensor ->
                                        OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(numStepsArr), longArrayOf(1L)).use { stepsTensor ->
                                            val latentShape = longArrayOf(1L, LATENT_CHANNELS.toLong(), latentLen.toLong())
                                            for (step in 0 until steps) {
                                                if (activeGen.get() != expectedGen) return@synchronized null
                                                val tArr = floatArrayOf(step.toFloat())
                                                OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(noisy), latentShape).use { noisyTensor ->
                                                    OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(tArr), longArrayOf(1L)).use { tTensor ->
                                                        val denInputs = mapOf(
                                                            "noisy_latents" to noisyTensor,
                                                            "encoder_outputs" to encOutTensor,
                                                            "latent_mask" to lMaskTensor,
                                                            "attention_mask" to maskTensor,
                                                            "timestep" to tTensor,
                                                            "num_inference_steps" to stepsTensor,
                                                            "style" to styleTensor,
                                                        )
                                                        val denResHandle = if (step == steps - 1 && shrinkRunOpts != null) {
                                                            denSess.run(denInputs, shrinkRunOpts)
                                                        } else {
                                                            denSess.run(denInputs)
                                                        }
                                                        denResHandle.use { denRes ->
                                                            val outTensor = denRes[0] as OnnxTensor
                                                            val outBuf = outTensor.floatBuffer
                                                            val next = FloatArray(outBuf.remaining())
                                                            outBuf.get(next)
                                                            noisy = next
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            } finally {
                                if (stagedLowRam) try { denSess.close() } catch (_: Exception) {}
                            }
                            denMs = System.currentTimeMillis() - denT0
                            if (activeGen.get() != expectedGen) return@synchronized null

                            val vocT0 = System.currentTimeMillis()
                            val decSess = if (stagedLowRam) openSession(ortEnv, "onnx/voice_decoder_fp16.onnx") else (decoderSession ?: return@synchronized null)
                            val wavFloats: FloatArray = try {
                                OnnxTensor.createTensor(
                                    ortEnv,
                                    FloatBuffer.wrap(noisy),
                                    longArrayOf(1L, LATENT_CHANNELS.toLong(), latentLen.toLong()),
                                ).use { finalLatents ->
                                    val decResHandle = if (shrinkRunOpts != null) {
                                        decSess.run(mapOf("latents" to finalLatents), shrinkRunOpts)
                                    } else {
                                        decSess.run(mapOf("latents" to finalLatents))
                                    }
                                    decResHandle.use { decRes ->
                                        val wTensor = decRes[0] as OnnxTensor
                                        val wb = wTensor.floatBuffer
                                        val arr = FloatArray(wb.remaining())
                                        wb.get(arr)
                                        arr
                                    }
                                }
                            } finally {
                                if (stagedLowRam) try { decSess.close() } catch (_: Exception) {}
                            }
                            vocMs = System.currentTimeMillis() - vocT0
                            if (!stagedLowRam) scheduleIdleUnload()
                            val nSamples = min(wavFloats.size, wavLen)
                            if (nSamples <= 0) return@synchronized null
                            // Trim leading/trailing near-silence so pipelined chunks stitch gaplessly
                            // with natural cadence and zero clipped consonants or audio clicks.
                            var startIdx = 0
                            var endIdx = nSamples - 1
                            val trimThresh = 0.004f
                            while (startIdx < endIdx && abs(wavFloats[startIdx]) < trimThresh) startIdx++
                            while (endIdx > startIdx && abs(wavFloats[endIdx]) < trimThresh) endIdx--
                            if (endIdx <= startIdx) {
                                startIdx = 0
                                endIdx = nSamples - 1
                            } else {
                                // Keep 25 ms leading pad and 35 ms trailing breath pad
                                startIdx = max(0, startIdx - (SAMPLE_RATE * 25) / 1000)
                                endIdx = min(nSamples - 1, endIdx + (SAMPLE_RATE * 35) / 1000)
                            }
                            val outSamples = endIdx - startIdx + 1
                            var peak = 0.001f
                            for (i in startIdx..endIdx) {
                                val a = abs(wavFloats[i])
                                if (a > peak) peak = a
                            }
                            val gain = if (peak < 0.72f) min(2.2f, 0.85f / peak) else 1.0f
                            val fadeLen = min(outSamples / 4, (SAMPLE_RATE * 4) / 1000) // 4 ms click-free edge fade
                            val pcm = ByteArray(outSamples * 2)
                            for (i in 0 until outSamples) {
                                var envScale = 1.0f
                                if (fadeLen > 0) {
                                    if (i < fadeLen) {
                                        envScale = i.toFloat() / fadeLen.toFloat()
                                    } else if (i >= outSamples - fadeLen) {
                                        envScale = (outSamples - 1 - i).toFloat() / fadeLen.toFloat()
                                    }
                                }
                                val v = (wavFloats[startIdx + i] * gain * envScale).coerceIn(-0.98f, 0.98f)
                                val s = (v * 32767.0f).toInt().coerceIn(-32768, 32767)
                                pcm[i * 2] = (s and 0xFF).toByte()
                                pcm[i * 2 + 1] = ((s shr 8) and 0xFF).toByte()
                            }
                            val synthMs = System.currentTimeMillis() - synthT0
                            Log.i(
                                TAG,
                                "Supertonic 3 synthesized $outSamples samples (${String.format("%.2f", outSamples.toDouble() / SAMPLE_RATE)}s in ${synthMs}ms [enc=${encMs} den=${denMs} voc=${vocMs}], chars=${cleaned.length}, steps=$steps, voice=$voiceId, lang=$lang, staged=$stagedLowRam)",
                            )
                            pcm
                        }
                    }
                }
            } catch (t: Throwable) {
                Log.e(TAG, "Supertonic 3 synthesis error: ${t.javaClass.simpleName}: ${t.message}")
                null
            } finally {
                try { shrinkRunOpts?.close() } catch (_: Exception) {}
            }
        }
    }

    fun splitForStreaming(
        rawText: String,
        rawLanguage: String,
        fastFirstChunk: Boolean = true,
        chunkSeqIndex: Int = if (fastFirstChunk) 0 else 2,
    ): List<String> {
        val lang = normalizeLangCode(rawLanguage) ?: "en"
        val isCjk = (lang == "ja" || lang == "ko")
        // Progressive gapless ramp tuned from ONNX stage profiling (denoiser = 82% of TTFA):
        // Chunk #1 capped at 30 chars (14 CJK) -> ~220-260 ms synth at safe steps=4 (zero clipping,
        // ~1.8s audio runway so Chunk #2 finishes seamlessly before Chunk #1 ends!).
        val firstMaxChars = if (isCjk) 14 else 30
        val secondMaxChars = if (isCjk) 30 else 54
        val nextMaxChars = if (isCjk) 52 else 82
        val clean = rawText.trim().replace(Regex("\\s+"), " ")
        if (clean.isEmpty()) return emptyList()
        fun limitFor(localIndex: Int): Int {
            val globalIdx = chunkSeqIndex + localIndex
            return when {
                globalIdx == 0 && fastFirstChunk -> firstMaxChars
                globalIdx <= 1 -> secondMaxChars
                else -> nextMaxChars
            }
        }
        val initialLimit = limitFor(0)
        if (clean.length <= initialLimit) return listOf(clean)

        val chunks = mutableListOf<String>()
        var remaining = clean
        while (remaining.isNotEmpty()) {
            val limit = limitFor(chunks.size)
            if (remaining.length <= limit) {
                chunks.add(remaining)
                break
            }
            var cut = -1
            val window = remaining.substring(0, limit)
            for (sep in listOf(". ", "! ", "? ", "。", "！", "？", "; ", ": ", ", ", ") ", "、", "，")) {
                val idx = window.lastIndexOf(sep)
                if (idx >= max(12, limit / 4)) {
                    cut = idx + sep.length
                    break
                }
            }
            if (cut <= 0) {
                val sp = window.lastIndexOf(' ')
                cut = if (sp > 14) sp + 1 else limit
            }
            val piece = remaining.substring(0, cut).trim()
            if (piece.isNotEmpty()) chunks.add(piece)
            remaining = remaining.substring(cut).trim()
        }
        return chunks
    }

    private fun normalizeTextForSupertonic(raw: String, lang: String): String {
        var s = Normalizer.normalize(raw.trim(), Normalizer.Form.NFKD)
        // Strip emojis / dingbats / pictographs
        val sb = StringBuilder(s.length)
        var i = 0
        while (i < s.length) {
            val cp = s.codePointAt(i)
            val isEmoji = (cp in 0x1F300..0x1FAFF) || (cp in 0x2600..0x27BF) || (cp in 0x1F1E6..0x1F1FF)
            if (!isEmoji) sb.appendCodePoint(cp)
            i += Character.charCount(cp)
        }
        s = sb.toString()
            .replace('\u2013', '-')
            .replace('\u2011', '-')
            .replace('\u2014', '-')
            .replace('_', ' ')
            .replace('“', '"')
            .replace('”', '"')
            .replace('‘', '\'')
            .replace('’', '\'')
            .replace('´', '\'')
            .replace('`', '\'')
            .replace('[', ' ')
            .replace(']', ' ')
            .replace('|', ' ')
            .replace('#', ' ')
            .replace('→', ' ')
            .replace('←', ' ')
            .replace("/", " ")
            .replace("@", " at ")
            .replace(Regex("\\s+"), " ")
            .trim()
        if (s.isEmpty()) return ""
        val last = s.last()
        if (last !in ".!?;:,\"')]}…。！？»›") {
            s = "$s."
        }
        return "<$lang>$s</$lang>"
    }

    private fun tokenize(normalized: String, voc: Map<String, Long>): LongArray {
        val ids = ArrayList<Long>(normalized.length)
        for (ch in normalized) {
            val id = voc[ch.toString()]
            if (id != null) {
                ids.add(id)
            }
        }
        return ids.toLongArray()
    }

    private fun unloadSessionsLocked(): Unit {
        idleHandler.removeCallbacks(idleUnloadRunnable)
        try { encoderSession?.close() } catch (_: Exception) {}
        try { denoiserSession?.close() } catch (_: Exception) {}
        try { decoderSession?.close() } catch (_: Exception) {}
        encoderSession = null
        denoiserSession = null
        decoderSession = null
        styleCache.clear()
    }

    fun unloadSessions(): Unit = synchronized(loadLock) {
        unloadSessionsLocked()
    }

    fun unloadSessionsAsync(): Unit {
        idleHandler.removeCallbacks(idleUnloadRunnable)
        try {
            unloadExec.execute { unloadSessions() }
        } catch (_: Exception) {}
    }

    fun dispose(): Unit {
        cancelDownloadFlag.set(true)
        idleHandler.removeCallbacks(idleUnloadRunnable)
        try {
            unloadExec.execute { unloadSessions() }
            unloadExec.shutdown()
        } catch (_: Exception) {}
    }
}
