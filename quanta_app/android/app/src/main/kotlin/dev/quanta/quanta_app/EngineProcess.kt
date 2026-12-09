package dev.quanta.quanta_app

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.PowerManager
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.URL
import java.util.ArrayDeque
import java.util.UUID
import java.util.concurrent.TimeUnit

internal class EngineProcess(context: Context, private val strings: NativeStrings) {
    private val nativeDirectory = File(context.applicationInfo.nativeLibraryDir)
    private val portable = File(nativeDirectory, "libquanta_engine.so")
    private val optimized = File(nativeDirectory, "libquanta_engine_armv82.so")
    private val quantaCore = File(nativeDirectory, "libquanta_core.so")
    private val quantaCoreI8mm = File(nativeDirectory, "libquanta_core_i8mm.so")
    private val cpuFeaturesAllCores by lazy {
        runCatching {
            File("/proc/cpuinfo").useLines { lines ->
                lines.filter { it.substringBefore(':').trim() == "Features" }
                    .map { it.substringAfter(':').trim().split(Regex("""\s+""")).toSet() }
                    .toList()
            }
        }.getOrDefault(emptyList())
    }
    private val hasI8mm by lazy {
        val required = setOf("asimddp", "i8mm", "asimdhp")
        cpuFeaturesAllCores.isNotEmpty() && cpuFeaturesAllCores.all { it.containsAll(required) }
    }
    private val hasDotprod by lazy {
        val required = setOf("asimddp", "asimdhp")
        cpuFeaturesAllCores.isNotEmpty() && cpuFeaturesAllCores.all { it.containsAll(required) }
    }
    private val useOptimized by lazy { optimized.canExecute() && hasI8mm }
    private val activeQuantaCore: File?
        get() = when {
            hasI8mm && quantaCoreI8mm.canExecute() -> quantaCoreI8mm
            hasDotprod && quantaCore.canExecute() -> quantaCore
            hasI8mm && quantaCore.canExecute() -> quantaCore
            // Some OEM kernels restrict /proc/cpuinfo feature flags; fall back to portable ARMv8.2 quanta_core
            // rather than silently routing Qwen4/MiniCPM5 to legacy llama.cpp.
            cpuFeaturesAllCores.isEmpty() && quantaCore.canExecute() -> quantaCore
            else -> null
        }
    private fun allowedCpus(): List<Int>? = runCatching {
        File("/proc/self/status").useLines { lines ->
            val list = lines.first { it.startsWith("Cpus_allowed_list:") }.substringAfter(':').trim()
            list.split(',').flatMap { range ->
                val first = range.substringBefore('-').toInt()
                val last = range.substringAfter('-', range).toInt()
                require(first >= 0 && last >= first)
                (first..last).toList()
            }.distinct().also { require(it.isNotEmpty()) }
        }
    }.getOrNull()

    private fun fastestCpus(allowed: List<Int>): List<Int>? = runCatching {
        allowed.map { cpu ->
            val path = "/sys/devices/system/cpu/cpu$cpu/cpufreq/cpuinfo_max_freq"
            val frequency = File(path).readText().trim().toLong()
            require(frequency > 0)
            cpu to frequency
        }.sortedWith(compareByDescending<Pair<Int, Long>> { it.second }.thenBy { it.first })
            .map { it.first }
    }.getOrNull()

    private fun fastPerformanceCpus(allowed: List<Int>): List<Int>? = runCatching {
        val freqs = allowed.map { cpu ->
            val path = "/sys/devices/system/cpu/cpu$cpu/cpufreq/cpuinfo_max_freq"
            val frequency = File(path).readText().trim().toLong()
            require(frequency > 0)
            cpu to frequency
        }.sortedWith(compareByDescending<Pair<Int, Long>> { it.second }.thenBy { it.first })
        val maxFreq = freqs.first().second
        val minFreq = freqs.last().second
        if (minFreq * 5 < maxFreq * 4) {
            val fast = freqs.filter { it.second > minFreq }.map { it.first }
            if (fast.size >= 2) return@runCatching fast
        }
        freqs.map { it.first }
    }.getOrNull()

    private fun affinityMask(ranked: List<Int>, threads: Int): String =
        "0x" + ranked.take(threads.coerceIn(1, ranked.size)).fold(java.math.BigInteger.ZERO) { mask, cpu ->
            mask.setBit(cpu)
        }.toString(16)

    private val appContext = context.applicationContext
    private val manager = requireNotNull(context.getSystemService(ActivityManager::class.java))
    private val powerManager = context.getSystemService(PowerManager::class.java)
    private val workingDir = context.cacheDir
    private val promptCache = PromptCache(File(context.noBackupFilesDir, "prompt-cache"))
    private val apiKeyFile = File(context.noBackupFilesDir, "usb_api_key.txt")
    private var session: Session? = null

    fun ensureApiKey(): String = stableApiKey()

    private fun stableApiKey(): String {
        val existing = runCatching { apiKeyFile.takeIf { it.isFile }?.readText()?.trim() }.getOrNull()
        if (!existing.isNullOrEmpty() && existing.length >= 24) return existing
        return rotateApiKey()
    }

    fun rotateApiKey(): String {
        val fresh = "tk-" + UUID.randomUUID().toString().replace("-", "").take(24)
        runCatching { apiKeyFile.writeText(fresh) }
        return fresh
    }

    fun isRunning(): Boolean = session?.process?.isAlive == true

    fun activeKey(): String? = session?.takeIf { it.process.isAlive }?.key

    private fun allocateLoopbackPort(): Int {
        // Reserve 127.0.0.1:8080 for RemoteBridge's lightweight USB-C / Web UI / Continuity proxy
        // so `adb -d forward tcp:8080 tcp:8080` serves /v1/*, TarkhWebApp (/), /tarkh/*, and non-blocking /health.
        for (attempt in 0..3) {
            val port = ServerSocket(0, 1, InetAddress.getByName("127.0.0.1")).use { it.localPort }
            if (port != 8080 || attempt == 3) return port
        }
        return ServerSocket(0, 1, InetAddress.getByName("127.0.0.1")).use { it.localPort }
    }

    private class Session(
        val process: Process,
        val model: ModelLibrary.Entry,
        val projector: ModelLibrary.Entry?,
        val port: Int,
        val key: String,
        val cacheScope: String,
        val lines: ArrayDeque<String> = ArrayDeque(),
        @Volatile var pid: Int? = null,
        @Volatile var vkLockedMib: Int = 0,
    )

    val available get() = portable.canExecute() || useOptimized || activeQuantaCore != null
    fun uses(id: String) = session?.let {
        it.process.isAlive && (it.model.id == id || it.projector?.id == id)
    } ?: false

    fun start(
        model: ModelLibrary.Entry,
        projector: ModelLibrary.Entry?,
        contextSize: Int,
        threads: Int,
        prefillThreads: Int,
        cacheFormat: String?,
        useGpuPrefill: Boolean = false,
        longContextTurbo: Boolean = false,
        codecSpec: String = "full",
        ramReserveGib: Int = -1,
        companionDirs: List<File> = emptyList(),
    ): Map<String, Any?> {
        check(available) { strings.text("The embedded engine is unavailable for this device architecture.", "Le moteur embarqué est indisponible pour l’architecture de cet appareil.") }
        stop()
        val port = allocateLoopbackPort()
        val key = stableApiKey()
        val isInkling = model.file.name.contains("inkling", ignoreCase = true)
        val isQwen4 = model.file.name.contains("qwen4", ignoreCase = true) ||
            model.file.name.contains("qwen-4", ignoreCase = true) ||
            model.file.name.contains("qwen_4", ignoreCase = true)
        val isMiniCpm5 = model.file.name.contains("minicpm5", ignoreCase = true) ||
            model.file.name.contains("minicpm-5", ignoreCase = true) ||
            model.file.name.contains("minicpm_5", ignoreCase = true)
        val isNanbeige = model.file.name.contains("nanbeige", ignoreCase = true)
        val requiresQuantaCore = isQwen4 || isMiniCpm5 || isNanbeige || ModelLibrary.requiresQuantaCore(model.file.name)
        val allowed = allowedCpus()
        val rankedAll = allowed?.let(::fastestCpus)
        val fastCores = allowed?.let(::fastPerformanceCpus)
        val fastCount = fastCores?.size
            ?: ((allowed?.size ?: Runtime.getRuntime().availableProcessors()) - 1).coerceAtLeast(1)
        val workerLimit = if (isInkling || isQwen4 || isMiniCpm5 || isNanbeige) fastCount else Int.MAX_VALUE
        val decodeThreads = threads.coerceAtMost(workerLimit)
        val batchThreads = if (prefillThreads > 0) prefillThreads else
            (threads * 2).coerceAtMost(fastCount)
        val effectiveBatchThreads = batchThreads.coerceAtMost(workerLimit)
        val cache = when (cacheFormat) {
            "f16" -> "f16"
            "q4" -> "q4_0"
            else -> "q8_0"
        }
        val qcBinary = activeQuantaCore
        if (requiresQuantaCore && qcBinary == null) {
            error(
                strings.text(
                    "This model requires Tarkh’s ARMv8.2+ Quanta Core engine (dotprod/fp16), which is unavailable on this CPU.",
                    "Ce modèle nécessite le moteur natif Quanta Core ARMv8.2+ (dotprod/fp16), indisponible sur ce processeur.",
                ),
            )
        }
        // Always route Qwen4 / MiniCPM5 / Tarkh-Mobile builds to quanta_core (never falling back to
        // legacy llama.cpp). Qwen4 natively consumes `--mmproj` via quanta_core/qwen4_vision.hpp!
        val effectiveProjector = if (requiresQuantaCore && !isQwen4) null else projector
        val useQuantaCore = (requiresQuantaCore || (isInkling && effectiveProjector == null)) && qcBinary != null
        val binary = when {
            useQuantaCore -> qcBinary
            useOptimized -> optimized
            else -> portable
        }
        val safeCodec = codecSpec.lowercase().filter { it in 'a'..'z' || it == ',' }
            .split(',').filter { it.isNotEmpty() }.joinToString(",").ifEmpty { "full" }
        val cacheScope = PromptCache.digest(buildString {
            append("v5:$contextSize:$cache:gpu=$useGpuPrefill:turbo=$longContextTurbo:codec=$safeCodec:ram=$ramReserveGib:${binary.name}:${binary.length()}:${binary.lastModified()}\n")
            if (isInkling) append("k7:repack=0:b=64:ub=32\n")
            for (entry in listOfNotNull(model, effectiveProjector)) {
                append(entry.id).append('\n')
                for (part in entry.parts) {
                    append(part.name).append(':').append(part.length()).append(':')
                        .append(part.lastModified()).append('\n')
                }
            }
        })
        val kvSpillDir = File(workingDir, "kv-spill").apply {
            mkdirs()
            listFiles()?.forEach { it.delete() }
        }
        val memInfo = ActivityManager.MemoryInfo().also { manager.getMemoryInfo(it) }
        val modelBytes = model.parts.sumOf { it.length() }
        val allCompanionDirs = (companionDirs + listOfNotNull(model.file.parentFile) +
            model.file.parentFile?.parentFile?.listFiles()?.filter { it.isDirectory && !it.name.startsWith('.') }.orEmpty()).distinct()
        val allEagleFiles = allCompanionDirs.asSequence()
            .flatMap { it.listFiles().orEmpty().asSequence() }
            .filter {
                it.isFile &&
                    (it.name.contains("hot16k", ignoreCase = true) ||
                        it.name.contains("eagle3", ignoreCase = true)) &&
                    it.name.endsWith(".bin", ignoreCase = true)
            }
            .toList()
        val isReap80 = model.file.name.contains("reap-80", ignoreCase = true) ||
            model.file.name.contains("reap80", ignoreCase = true)
        val isInkTurbo = model.file.name.contains("turbo", ignoreCase = true)
        val isInk48e = model.file.name.contains("48e", ignoreCase = true)
        val isInk128e = isInkling && (
            model.file.name.contains("128e", ignoreCase = true) ||
                (!isReap80 && !isInk48e &&
                    !model.file.name.contains("64e", ignoreCase = true) &&
                    !model.file.name.contains("80e", ignoreCase = true) &&
                    !model.file.name.contains("96e", ignoreCase = true))
            )
        val eagleCandidate = when {
            isReap80 -> allEagleFiles.firstOrNull { it.name.contains("reap80", ignoreCase = true) }
                ?: allEagleFiles.firstOrNull()
            isInkTurbo -> allEagleFiles.firstOrNull { it.name.contains("turbo", ignoreCase = true) }
                ?: allEagleFiles.firstOrNull()
            isInk48e -> allEagleFiles.firstOrNull {
                it.name.contains("48e", ignoreCase = true) && !it.name.contains("turbo", ignoreCase = true)
            } ?: allEagleFiles.firstOrNull { !it.name.contains("turbo", ignoreCase = true) }
                ?: allEagleFiles.firstOrNull()
            else -> allEagleFiles.firstOrNull {
                !it.name.contains("reap80", ignoreCase = true) && !it.name.contains("turbo", ignoreCase = true)
            } ?: allEagleFiles.firstOrNull()
        }
        val eagle3Qwen4Candidate = if (isQwen4) {
            val modelLower = model.file.name.lowercase()
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        it.name.contains("eagle3", ignoreCase = true) &&
                        it.name.contains("qwen4", ignoreCase = true) &&
                        it.name.endsWith(".pack", ignoreCase = true)
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { it.parentFile == model.file.parentFile },
                        { modelLower.contains("256e") && it.name.contains("256e", ignoreCase = true) },
                        { modelLower.contains("112e") && it.name.contains("112e", ignoreCase = true) },
                        { it.name.contains("chat", ignoreCase = true) || it.name.contains("v5", ignoreCase = true) },
                        { modelLower.contains("symq2") && (it.name.contains("symq2", ignoreCase = true) || it.name.contains("w13", ignoreCase = true)) },
                        { it.name.contains("s12k", ignoreCase = true) },
                        { it.name.contains("v4", ignoreCase = true) || it.name.contains("v3", ignoreCase = true) },
                        { it.lastModified() },
                    ),
                )
        } else null
        val df2Candidate = if (isQwen4 && eagle3Qwen4Candidate == null) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .firstOrNull {
                    it.isFile &&
                        it.name.contains("dflash2", ignoreCase = true) &&
                        it.name.contains("qwen4", ignoreCase = true) &&
                        it.name.endsWith(".pack", ignoreCase = true)
                }
        } else null
        val nanbeigeDf2Candidate = if (isNanbeige) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .firstOrNull {
                    it.isFile &&
                        it.name.contains("dflash2", ignoreCase = true) &&
                        it.name.contains("nanbeige", ignoreCase = true) &&
                        it.name.endsWith(".pack", ignoreCase = true)
                }
        } else null
        val mtpCandidate = if (isQwen4) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        it.name.contains("mtp", ignoreCase = true) &&
                        it.name.contains("qwen4", ignoreCase = true) &&
                        it.name.endsWith(".gguf", ignoreCase = true)
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { it.parentFile == model.file.parentFile },
                        { it.name.contains("dec7", ignoreCase = true) },
                        { it.name.contains("symq2", ignoreCase = true) },
                        { it.name.contains("stripped", ignoreCase = true) },
                        { it.lastModified() },
                    ),
                )
        } else null
        val minicpm5PredCandidate = if (isMiniCpm5) {
            val allPreds = allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        (it.name.contains("prefetch2l", ignoreCase = true) ||
                            it.name.contains("prefetch_predictor", ignoreCase = true) ||
                            it.name.contains("prefetch1l", ignoreCase = true)) &&
                        it.name.endsWith(".safetensors", ignoreCase = true)
                }
                .toList()
            allPreds.firstOrNull { it.name.contains("prefetch2l", ignoreCase = true) }
                ?: allPreds.firstOrNull()
        } else null
        val minicpm5Eagle3Candidate = if (isMiniCpm5) {
            val modelLower = model.file.name.lowercase()
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        it.name.contains("eagle3", ignoreCase = true) &&
                        it.name.contains("minicpm5", ignoreCase = true) &&
                        it.name.endsWith(".pack", ignoreCase = true)
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { it.parentFile == model.file.parentFile },
                        { modelLower.contains("hybrid8l") && it.name.contains("hybrid8l", ignoreCase = true) },
                        { modelLower.contains("hybrid4l") && it.name.contains("hybrid4l", ignoreCase = true) },
                        { it.name.contains("chat", ignoreCase = true) || it.name.contains("v4", ignoreCase = true) },
                        { it.name.contains("s12k", ignoreCase = true) },
                        { it.name.contains("v3", ignoreCase = true) },
                        { it.lastModified() },
                    ),
                )
        } else null
        val minicpm5DsparkCandidate = if (isMiniCpm5 && minicpm5Eagle3Candidate == null) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .firstOrNull {
                    it.isFile &&
                        it.name.contains("dspark", ignoreCase = true) &&
                        it.name.endsWith(".gguf", ignoreCase = true)
                }
        } else null
        val totalMemMib = (memInfo.totalMem / (1024L * 1024L)).toInt()
        // Empirical two-phone zero-swap law (verified live on 6 GB S20 FE -> 2.2 GiB & 12 GB S24 Ultra -> 5.9 GiB):
        // protects active weights in RssAnon with 0 MiB ZRAM swap and zero lmkd pressure.
        val safeAutoMib = ((totalMemMib * 68) / 100 - 1600).coerceIn(1024, 6656)
        val safeMaxMib = when {
            totalMemMib < 7000 -> ((totalMemMib * 48) / 100).coerceAtLeast(1024)
            totalMemMib >= 10000 -> ((totalMemMib * 72) / 100).coerceAtLeast(2048)
            else -> ((totalMemMib * 60) / 100).coerceAtLeast(2048)
        }
        val effectiveRamReserveMib = when {
            !useQuantaCore || (!isQwen4 && !isMiniCpm5) -> 0
            ramReserveGib == 0 -> 0 // Explicitly OFF (standard OS mmap)
            ramReserveGib > 0 -> (ramReserveGib * 1024).coerceAtMost(safeMaxMib)
            else -> safeAutoMib
        }
        val quantaThreads = if (threads <= 0 || threads == 4) fastCount else decodeThreads
        val command = if (useQuantaCore) {
            mutableListOf(
                binary.path,
                "--server",
                "--host", "127.0.0.1", "--port", port.toString(),
                "--model", model.file.path, "--alias", "quanta-local",
                "--ctx-size", contextSize.toString(),
                "--threads", quantaThreads.toString(),
                "--slot-save-path", promptCache.directory.path,
                "--kv-spill-dir", kvSpillDir.path,
            ).apply {
                if (effectiveRamReserveMib > 0) {
                    addAll(listOf("--ram-reserve-mib", effectiveRamReserveMib.toString()))
                }
                // Live S20 FE & S24 Ultra finding: subtract Qwen4's ~5.36 GiB on-disk PLE table from active RAM estimate!
                // When mostly RAM-resident (e.g. 4.4-5.6 GiB active RAM on 12 GB S24 Ultra), EAGLE-3 Tree-4 gives 1.5-2.5x speedup!
                val activeModelBytes = if (isQwen4 && modelBytes > 6_500_000_000L) {
                    (modelBytes - 5_400_000_000L).coerceAtLeast(3_000_000_000L)
                } else {
                    modelBytes
                }
                val fitsForSpec = effectiveRamReserveMib == 0 ||
                    activeModelBytes <= (effectiveRamReserveMib.toLong() * 1024L * 1024L * 3L) / 2L
                if (isMiniCpm5) {
                    // Dedicated MiniCPM5-15B-A2.5B engine: 4-row NEON SDOT/SMMLA Q4_K+Q6_K + T-MAC Q2_0_SYM + Two-Stage Hot-32K + RssAnon LRU slab cache!
                    // v1.3: Lossless K8V4 KV (-275 MiB @ 16K) + MiniMax MSA2 block-sparse (k=64 -> 2.14x decode & +52% prefill @ 16K, 100% needle!)
                    // Flagship default: --moe-top-p 0.90 --moe-k-min 8 for optimal mobile decode speed with lossless quality.
                    addAll(
                        listOf(
                            "--codec", safeCodec,
                            "--embd-cache-mib", "4",
                            "--hot-head-tau", "4.5",
                            "--no-prefault",
                            "--prefetch-k", "16",
                            "--io-threads", "2",
                            "--dspark", "off",
                            "--spec-k", "4",
                            "--lookup-max-t", "24",
                            "--moe-top-p", "0.90",
                            "--moe-k-min", "8",
                        ),
                    )
                    if (cache != "f16") {
                        add("--kv-k8v4")
                    }
                    if (contextSize >= 8192 || longContextTurbo) {
                        addAll(listOf("--kv-sparse-k", "64"))
                    }
                    if (minicpm5PredCandidate != null) {
                        addAll(listOf("--prefetch-pred", minicpm5PredCandidate.path))
                    }
                } else if (isQwen4 && (fitsForSpec || memInfo.totalMem >= 9_500_000_000L) && mtpCandidate != null) {
                    // v1.3m: Official Dec-7 Native Qwen4 MTP (Q40Core-SymQ2 246M or Q4K 464M) with Batched KV Sync
                    // + Lever confidence pruning (k=4, min_p=0.35) + S2-MoE cache-aware verify cap on flash-streamed 256E!
                    addAll(listOf("--draft-model", mtpCandidate.path, "--spec-k", "4", "--spec-min-p", "0.35", "--lookup-max-t", "24"))
                    if (!fitsForSpec) {
                        addAll(listOf("--moe-spec-budget", "8"))
                    }
                } else if (isNanbeige) {
                    // Dedicated Nanbeige4.3-3B Looped Transformer engine v3 (22 physical x 2 loops = 44L):
                    // TileQ4_K_4r + TileQ6_K_4r + TileQ4_0_4r (1-pass B=1..8 DOTPROD/i8mm), Shared-KV FlashAttention,
                    // 44x hoisted RoPE, zero-copy shared TileQ6_K_4r DFlash2 draft head (-357 MiB RAM, 0-ULP lossless!).
                    addAll(listOf("--codec", safeCodec, "--lookup-max-t", "24"))
                    if (cache != "f16") {
                        add("--kv-k8v4")
                    }
                    if (nanbeigeDf2Candidate != null && memInfo.totalMem >= 5_500_000_000L) {
                        addAll(
                            listOf(
                                "--dflash2", nanbeigeDf2Candidate.path,
                                "--draft-tap", "output",
                                "--spec-k", "5",
                                "--draft-conf", "0.20",
                            ),
                        )
                    }
                    if (memInfo.totalMem <= 5_500_000_000L) {
                        add("--no-pack-dense")
                    }
                } else if (isQwen4) {
                    // v1.3: Zero-RAM O(1) SuffixDrafterV5 (Wide-24, 0% prose overhead, 2x code-edit bursts!)
                    // Live S24 Ultra finding: B=5 Tree-4 neural verify (EAGLE-3/DFlash2) expands K=8 MoE experts ~3.5x on mobile DRAM,
                    // so pure B=1 + SuffixDrafterV5 (or Dec-7 MTP k=2 when installed) is strictly faster on mobile!
                    addAll(listOf("--spec-k", "4", "--lookup-max-t", "24"))
                } else {
                    // Proven on Snapdragon 8 Gen 3 for Inkling2: pure B=1 decode beats B=5 MoE verify.
                    add("--no-spec")
                    if (isInk128e) {
                        // Flagship Inkling-2-Mini 128E asymmetric loop-K schedule [pre, loop0, loop1, loop2, coda]
                        addAll(listOf("--loop-k-sched", "6,4,4,6,8"))
                    }
                }
                if (isQwen4) {
                    // Wave 12.5 + v1.3: Multi-script --codec + 4 MiB lazy pread() EmbdRowCache + Two-Stage Hot-64K + K8V4 KV + Native 40-Tensor QSA Sparse!
                    addAll(listOf("--codec", safeCodec, "--embd-cache-mib", "4", "--hot-head-tau", "4.5", "--kv-k8v4", "--no-prefault"))
                    if (effectiveProjector != null) {
                        addAll(listOf("--mmproj", effectiveProjector.file.path))
                    }
                    if (contextSize >= 8192 || longContextTurbo) {
                        addAll(listOf("--kv-sparse-k", "64"))
                    }
                }
                if (isQwen4 && memInfo.totalMem <= 13_500_000_000L) {
                    // On <=12 GB phones, attach pre-packed Q4_0 tiles read-only from mmap (0 MiB RssAnon, 0.06s load)
                    // so Qwen4 + DFlash2 stays completely swap-free alongside Android OneUI + Flutter UI.
                    add("--no-pack-dense")
                }
                if (useGpuPrefill) {
                    add("--adreno-prefill")
                }
                if (cache == "q4_0" || longContextTurbo) {
                    add("--kv-cold-q4")
                }
                if (longContextTurbo) {
                    if (isQwen4) {
                        addAll(listOf("--moe-thresh", "0.06", "--moe-k-min", "5"))
                    } else if (!isMiniCpm5 && !isNanbeige) {
                        addAll(listOf("--attn-quest", "4096", "--moe-thresh", "0.50", "--moe-k-min", "4"))
                    }
                }
                if (!isQwen4 && !isMiniCpm5 && !isNanbeige && eagleCandidate != null) {
                    // Two-Stage Hot-16k lm_head saves ~228 MiB RAM (skips cold head packing) + 3-5x faster lm_head!
                    addAll(listOf("--hot-head", eagleCandidate.path, "--hot-head-tau", "1.5"))
                }
                // Guard: keep modelBytes referenced for future RAM telemetry
                if (memInfo.availMem < modelBytes && !longContextTurbo) {
                    add("--kv-cold-q4")
                }
            }
        } else mutableListOf(
            binary.path,
            "--host", "127.0.0.1", "--port", port.toString(),
            "--model", model.file.path, "--alias", "quanta-local",
            "--ctx-size", contextSize.toString(), "--parallel", "1",
            "--threads", decodeThreads.toString(), "--threads-batch", effectiveBatchThreads.toString(),
            "--poll", "0",
            "--n-gpu-layers", "0", "--fit", "off", "--jinja", "--no-webui", "--no-ui-mcp-proxy",
            "--reasoning-format", "auto", "--offline", "--timeout", "1800",
            "--cache-ram", "0", "--ctx-checkpoints", "4",
            "--slot-save-path", promptCache.directory.path,
        )
        if (!useQuantaCore && isInkling) {
            command.addAll(listOf("-b", "64", "-ub", "32", "--no-warmup", "--no-repack"))
        }
        if (!useQuantaCore) {
            rankedAll?.let { ranked ->
                command.addAll(listOf(
                    "--cpu-mask", affinityMask(ranked, decodeThreads), "--cpu-strict", "1",
                    "--cpu-mask-batch", affinityMask(ranked, effectiveBatchThreads), "--cpu-strict-batch", "1",
                ))
            }
            if (cache != "f16") {
                command.addAll(listOf(
                    "--flash-attn", "on", "--cache-type-k", cache, "--cache-type-v", cache,
                ))
            }
            if (effectiveProjector != null) {
                command.addAll(listOf("--mmproj", effectiveProjector.file.path, "--no-mmproj-offload"))
            }
        }
        // Keep the child PID across exec without relying on hidden Java Process APIs.
        val launch = listOf(
            "/system/bin/sh", "-c", """printf 'quanta-pid:%s\n' "$$"; exec "$@" """,
            "quanta-engine",
        ) + command
        val process = ProcessBuilder(launch).directory(workingDir).redirectErrorStream(true)
            .apply {
                environment()["LLAMA_API_KEY"] = key
                if (isInkling) environment()["QUANTA_INKLING_PREFETCH_DENSE"] = "1"
            }
            .start()
        // Promote app + child engine to Foreground Service priority so lmkd protects Tarkh's RssAnon RAM reservation
        val fgBody = if (effectiveRamReserveMib > 0) {
            val gib = String.format(java.util.Locale.US, "%.1f", effectiveRamReserveMib / 1024.0)
            strings.text(
                "${model.file.name} · ${gib} GiB RAM reserved",
                "${model.file.name} · ${gib} Gio RAM réservée",
            )
        } else {
            model.file.name
        }
        EngineForegroundService.start(appContext, "Tarkh", fgBody)
        val started = Session(process, model, effectiveProjector, port, key, cacheScope)
        session = started
        Thread({
            runCatching {
                process.inputStream.bufferedReader().useLines { output ->
                    output.forEach { line ->
                        if (line.startsWith("quanta-pid:")) {
                            started.pid = line.removePrefix("quanta-pid:").toIntOrNull()
                            return@forEach
                        }
                        if (line.contains("vk_lock=")) {
                            Regex("""vk_lock=(\d+)M""").find(line)?.groupValues?.get(1)?.toIntOrNull()?.let {
                                started.vkLockedMib = it
                            }
                        }
                        synchronized(started.lines) {
                            if (started.lines.size == 32) started.lines.removeFirst()
                            started.lines.addLast(line.take(600))
                        }
                    }
                }
            }
        }, "quanta-engine-log").apply { isDaemon = true; start() }
        return mapOf("port" to port, "key" to key, "projector" to effectiveProjector?.file?.name)
    }

    fun calibrate(): Map<String, Any?> {
        val qcBin = activeQuantaCore
        check(qcBin != null && qcBin.canExecute()) {
            strings.text(
                "Quanta Core binary is unavailable on this device.",
                "Le moteur Quanta Core est indisponible sur cet appareil.",
            )
        }
        val proc = ProcessBuilder(listOf(qcBin.path, "--calibrate-json"))
            .directory(workingDir)
            .redirectErrorStream(true)
            .start()
        val output = proc.inputStream.bufferedReader().readText()
        val finished = proc.waitFor(30, TimeUnit.SECONDS)
        if (!finished) {
            proc.destroyForcibly()
            error(strings.text("Calibration timed out.", "Le calibrage a expiré."))
        }
        val jsonLine = output.lineSequence().lastOrNull { it.trim().startsWith("{") }
            ?: error(strings.text("Invalid calibration output.", "Sortie de calibrage invalide."))
        val obj = JSONObject(jsonLine)
        return mapOf(
            "totalCpus" to obj.optInt("total_cpus", 1),
            "fastCpus" to obj.optInt("fast_cpus", 1),
            "bestThreads" to obj.optInt("best_threads", 4),
            "peakCpuGbs" to obj.optDouble("peak_cpu_gbs", 0.0),
            "gpuName" to obj.optString("gpu_name", "none"),
            "gpuVulkan" to obj.optBoolean("gpu_vulkan", false),
            "gpuUma" to obj.optBoolean("gpu_uma", false),
            "gpuB32Speedup" to obj.optDouble("gpu_b32_speedup", 0.0),
            "recommendGpuPrefill" to obj.optBoolean("recommend_gpu_prefill", false),
            "memTotalMib" to obj.optLong("mem_total_mib", 0L),
            "memAvailMib" to obj.optLong("mem_avail_mib", 0L),
            "recommendCtx" to obj.optInt("recommend_ctx", 8192),
            "recommendKvHot" to obj.optInt("recommend_kv_hot", 4096),
        )
    }

    fun saveCache(chat: String) {
        val active = session?.takeIf { it.process.isAlive } ?: return
        promptCache.save(chat, active.cacheScope) { filename ->
            val response = slotAction(active, "save", filename)
            response.optInt("n_saved") > 0
        }
    }

    fun restoreCache(chat: String): Boolean {
        val active = session?.takeIf { it.process.isAlive } ?: return false
        return promptCache.restore(chat, active.cacheScope) { filename ->
            slotAction(active, "restore", filename).optInt("n_restored") > 0
        }
    }

    fun deleteChatCache(chat: String) = promptCache.deleteChat(chat)

    fun purgeCache() {
        promptCache.clear()
        session?.takeIf { it.process.isAlive }?.let { slotAction(it, "erase") }
    }

    private fun slotAction(active: Session, action: String, filename: String? = null): JSONObject {
        val conn = URL("http://127.0.0.1:${active.port}/slots/0?action=$action")
            .openConnection() as HttpURLConnection
        try {
            conn.requestMethod = "POST"
            conn.instanceFollowRedirects = false
            conn.connectTimeout = 1500
            conn.readTimeout = 12000
            conn.setRequestProperty("Authorization", "Bearer ${active.key}")
            conn.setRequestProperty("Content-Type", "application/json")
            conn.doOutput = true
            val body = JSONObject()
            if (filename != null) body.put("filename", filename)
            conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
            check(conn.responseCode == 200) { "Cache operation failed (HTTP ${conn.responseCode})." }
            return conn.inputStream.bufferedReader().use { JSONObject(it.readText()) }
        } finally {
            conn.disconnect()
        }
    }

    fun status(): Map<String, Any?> {
        val current = session ?: return mapOf("running" to false)
        if (current.process.isAlive) return mapOf("running" to true)
        val log = synchronized(current.lines) {
            val errors = current.lines.filter {
                it.contains("error", true) || it.contains("failed", true) ||
                    it.contains("cannot", true) || it.contains("invalid", true) ||
                    it.contains("unknown argument", true)
            }
            val cause = errors.firstOrNull {
                it.contains("error loading model", true) || it.contains("unknown argument", true) ||
                    it.contains("failed to allocate", true)
            }
            (listOfNotNull(cause) + errors.takeLast(2)).distinct()
                .joinToString("\n").replace(current.key, "[redacted]")
        }
        val code = current.process.exitValue()
        val hint = if (code == 137 || code == 9) strings.text(" The device may have run out of memory.", " Mémoire potentiellement insuffisante.") else ""
        return mapOf("running" to false, "error" to strings.text("The engine stopped ($code).$hint\n$log", "Le moteur s’est arrêté ($code).$hint\n$log").trim())
    }

    fun memory(): Map<String, Any?> {
        val info = ActivityManager.MemoryInfo().also(manager::getMemoryInfo)
        val active = session?.takeIf { it.process.isAlive }
        val resident = active?.pid?.let(::processMemory)
        val thermal = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            runCatching { powerManager?.currentThermalStatus ?: 0 }.getOrDefault(0)
        } else 0
        val thermalHeadroom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            runCatching {
                val h = powerManager?.getThermalHeadroom(10) ?: Float.NaN
                if (h.isFinite()) h.toDouble() else null
            }.getOrNull()
        } else null
        val ignoringBattery = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            runCatching { powerManager?.isIgnoringBatteryOptimizations(appContext.packageName) ?: false }.getOrDefault(false)
        } else true
        val isa = when {
            hasI8mm -> "i8mm"
            hasDotprod -> "dotprod"
            else -> "portable"
        }
        val swapTotalKb = memoryField(File("/proc/meminfo"), "SwapTotal") ?: 0L
        val swapFreeKb = memoryField(File("/proc/meminfo"), "SwapFree") ?: 0L
        val swapUsedBytes = ((swapTotalKb - swapFreeKb).coerceAtLeast(0L)) * 1024L
        return mapOf(
            "available" to info.availMem,
            "total" to info.totalMem,
            "model" to resident?.first,
            "kind" to resident?.second,
            "loaded" to (active != null),
            "optimized" to (activeQuantaCore != null || useOptimized),
            "cacheBytes" to promptCache.bytes,
            "cacheLimit" to PromptCache.LIMIT_BYTES,
            "thermalStatus" to thermal,
            "thermalHeadroom" to thermalHeadroom,
            "ignoringBatteryOptimizations" to ignoringBattery,
            "quantaCoreIsa" to isa,
            "swapUsed" to swapUsedBytes,
            "vkLockedMib" to (active?.vkLockedMib ?: 0),
        )
    }

    fun purgeBackgroundRam(): Map<String, Any?> {
        val before = ActivityManager.MemoryInfo().also(manager::getMemoryInfo).availMem
        val myPkg = appContext.packageName
        var killed = 0
        runCatching {
            val pm = appContext.packageManager
            val packages = linkedSetOf<String>()
            manager.runningAppProcesses.orEmpty().forEach { proc ->
                proc.pkgList?.forEach(packages::add)
            }
            @Suppress("DEPRECATION")
            pm.getInstalledApplications(0).forEach { app ->
                val isSystem = (app.flags and android.content.pm.ApplicationInfo.FLAG_SYSTEM) != 0
                if (!isSystem) packages.add(app.packageName)
            }
            packages.remove(myPkg)
            for (pkg in packages) {
                runCatching {
                    manager.killBackgroundProcesses(pkg)
                    killed += 1
                }
            }
        }
        System.gc()
        Thread.sleep(250)
        val afterInfo = ActivityManager.MemoryInfo().also(manager::getMemoryInfo)
        val swapTotalKb = memoryField(File("/proc/meminfo"), "SwapTotal") ?: 0L
        val swapFreeKb = memoryField(File("/proc/meminfo"), "SwapFree") ?: 0L
        val swapUsedBytes = ((swapTotalKb - swapFreeKb).coerceAtLeast(0L)) * 1024L
        return mapOf(
            "beforeBytes" to before,
            "afterBytes" to afterInfo.availMem,
            "freedBytes" to (afterInfo.availMem - before).coerceAtLeast(0L),
            "killedCount" to killed,
            "swapUsedBytes" to swapUsedBytes,
        )
    }

    private fun processMemory(pid: Int): Pair<Long, String>? {
        val pss = memoryField(File("/proc/$pid/smaps_rollup"), "Pss")
            ?: runCatching {
                manager.getProcessMemoryInfo(intArrayOf(pid)).firstOrNull()
                    ?.totalPss?.takeIf { it > 0 }?.toLong()
            }.getOrNull()
        if (pss != null) return pss * 1024 to "pss"
        return memoryField(File("/proc/$pid/status"), "VmRSS")?.let { it * 1024 to "rss" }
    }

    private fun memoryField(file: File, field: String): Long? = runCatching {
        file.useLines { lines ->
            lines.firstOrNull { it.startsWith("$field:") }
                ?.substringAfter(':')?.trim()?.substringBefore(' ')?.toLongOrNull()
        }
    }.getOrNull()

    fun stop() {
        EngineForegroundService.stop(appContext)
        val process = session?.process ?: return
        session = null
        process.destroyForcibly()
        check(process.waitFor(5, TimeUnit.SECONDS)) { strings.text("Could not stop the previous engine.", "Impossible d’arrêter le moteur précédent.") }
    }
}
