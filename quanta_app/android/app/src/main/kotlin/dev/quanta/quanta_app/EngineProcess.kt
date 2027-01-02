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
import java.util.Locale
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
    private fun hardwareCpus(): List<Int>? = runCatching {
        val raw = File("/sys/devices/system/cpu/present").readText().trim()
        raw.split(',').flatMap { range ->
            val first = range.substringBefore('-').toInt()
            val last = range.substringAfter('-', range).toInt()
            require(first >= 0 && last >= first)
            (first..last).toList()
        }.distinct().also { require(it.isNotEmpty()) }
    }.getOrNull() ?: runCatching {
        val n = Runtime.getRuntime().availableProcessors()
        if (n > 0) (0 until n).toList() else null
    }.getOrNull()

    private fun allowedCpus(): List<Int>? = hardwareCpus() ?: runCatching {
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

    internal data class CpuTopologyProfile(
        val fastCpus: List<Int>,
        val nonPrimeBigCpus: List<Int>,
        val nonPrimeBigCount: Int,
        val littleCount: Int,
        val isAllBigCore: Boolean,
        val recommendedDecodeThreads: Int,
        val recommendedPrefillThreads: Int,
    )

    companion object {
        private val ARM64_LITTLE_PARTS = setOf(
            0xd03, // Cortex-A53
            0xd04, // Cortex-A35
            0xd05, // Cortex-A55
            0xd46, // Cortex-A510
            0xd80, // Cortex-A520
            0xd88, // Cortex-A520AE
            0x803, // Kryo 385 Silver
            0x805, // Kryo 485 Silver
            0x516, // Kryo 260 Silver
        )

        internal fun isArm64LittlePart(part: Int): Boolean = part in ARM64_LITTLE_PARTS

        internal fun parseCpuPartsFromCpuinfo(cpuinfoText: String): Map<Int, Int> {
            val out = mutableMapOf<Int, Int>()
            var curCpu = -1
            for (line in cpuinfoText.lineSequence()) {
                val trimmed = line.trim()
                if (trimmed.startsWith("processor")) {
                    curCpu = trimmed.substringAfter(':', "").trim().toIntOrNull() ?: -1
                } else if (trimmed.startsWith("CPU part") && curCpu >= 0) {
                    val raw = trimmed.substringAfter(':', "").trim()
                    val parsed = if (raw.startsWith("0x", ignoreCase = true)) {
                        raw.substring(2).toIntOrNull(16)
                    } else {
                        raw.toIntOrNull()
                    }
                    if (parsed != null && parsed > 0) {
                        out[curCpu] = parsed
                    }
                }
            }
            return out
        }

        /**
         * Universal ARM64 microarchitecture-aware CPU classifier (mirrors C++ `quanta_core/pool.hpp`).
         * Correctly detects All-Big-Core SoCs (Dimensity 8400/9300/9400, Snapdragon 8 Elite 2+6,
         * Snapdragon 8s Gen 4 1+7) as well as Big.LITTLE SoCs (SD8G3 1+5+2, Exynos 2400 1+2+3+4,
         * Pixel Tensor G3/G4/G5, Dimensity 7300/8300).
         */
        internal fun classifyCpuTopology(
            allowed: List<Int>,
            freqByCpu: Map<Int, Long>,
            partByCpu: Map<Int, Int>,
        ): CpuTopologyProfile {
            val ranked = allowed.map { cpu ->
                Triple(cpu, freqByCpu[cpu] ?: 0L, partByCpu[cpu] ?: 0)
            }.sortedWith(
                compareBy<Triple<Int, Long, Int>> { isArm64LittlePart(it.third) }
                    .thenByDescending { it.second }
                    .thenBy { it.first },
            )
            if (ranked.isEmpty()) {
                return CpuTopologyProfile(emptyList(), emptyList(), 0, 0, false, 1, 1)
            }
            val nLittle = ranked.count { it.third != 0 && isArm64LittlePart(it.third) }
            val nBig = ranked.count { it.third != 0 && !isArm64LittlePart(it.third) }
            val hasArmParts = (nLittle + nBig) >= 2
            val positiveFreqs = ranked.map { it.second }.filter { it > 0L }
            val maxFreq = positiveFreqs.maxOrNull() ?: 0L
            val minFreq = positiveFreqs.minOrNull() ?: 0L
            val freqAsymmetric = maxFreq > 0L && minFreq > 0L && minFreq * 100L < maxFreq * 92L

            val fastEntries: List<Triple<Int, Long, Int>>
            val littleCount: Int
            val isAllBigCore: Boolean

            if (hasArmParts && nBig >= 2 && (nLittle >= 1 || nBig >= 4 || nBig * 2 >= ranked.size)) {
                fastEntries = ranked.filter { !isArm64LittlePart(it.third) }
                littleCount = nLittle
                isAllBigCore = (nLittle == 0 && freqAsymmetric && ranked.size >= 6)
            } else {
                val freqFast = if (freqAsymmetric) ranked.filter { it.second > minFreq } else emptyList()
                if (freqFast.size >= 2) {
                    fastEntries = freqFast
                    littleCount = ranked.size - freqFast.size
                    isAllBigCore = false
                } else {
                    fastEntries = ranked
                    littleCount = 0
                    isAllBigCore = false
                }
            }

            val fastCpus = fastEntries.map { it.first }
            val fastCount = fastCpus.size.coerceAtLeast(1)

            // Non-prime Big performance cores for Fast Cool Eco (excludes hottest maxFreq prime cluster
            // and in-order LITTLE cores, while keeping ALL remaining Big cores across both Big.LITTLE
            // and All-Big-Core SoCs such as Dimensity 8400 7x A725 and Snapdragon 8 Elite 6x Oryon-M!).
            val primeBig = if (maxFreq > 0L) fastEntries.filter { it.second == maxFreq } else emptyList()
            val nonPrimeBig = if (maxFreq > 0L && primeBig.size < fastEntries.size) {
                fastEntries.filter { it.second < maxFreq }
            } else {
                emptyList()
            }
            val littleEntries = ranked.filter { entry -> fastCpus.none { it == entry.first } }
            val ecoRanked = if (nonPrimeBig.size >= 2) {
                nonPrimeBig.map { it.first } + littleEntries.map { it.first } + primeBig.map { it.first }
            } else {
                ranked.map { it.first }
            }

            val (recDecode, recPrefill) = when {
                littleCount == 0 && fastCount >= 8 ->
                    minOf(6, fastCount - 2) to maxOf(minOf(6, fastCount - 2), fastCount - 1)
                littleCount == 0 && fastCount >= 6 ->
                    (fastCount - 1) to (fastCount - 1)
                else ->
                    fastCount to fastCount
            }

            return CpuTopologyProfile(
                fastCpus = fastCpus,
                nonPrimeBigCpus = ecoRanked,
                nonPrimeBigCount = nonPrimeBig.size,
                littleCount = littleCount,
                isAllBigCore = isAllBigCore,
                recommendedDecodeThreads = recDecode.coerceAtLeast(1),
                recommendedPrefillThreads = recPrefill.coerceAtLeast(1),
            )
        }
    }

    private fun readCpuTopologyProfile(allowed: List<Int>): CpuTopologyProfile? = runCatching {
        val onlineCpus = allowed.filter { cpu ->
            val onlineFile = File("/sys/devices/system/cpu/cpu$cpu/online")
            if (!onlineFile.exists()) true
            else runCatching { onlineFile.readText().trim() != "0" }.getOrDefault(true)
        }.ifEmpty { allowed }
        val freqByCpu = mutableMapOf<Int, Long>()
        for (cpu in onlineCpus) {
            val f = runCatching {
                File("/sys/devices/system/cpu/cpu$cpu/cpufreq/cpuinfo_max_freq").readText().trim().toLong()
            }.getOrNull()?.takeIf { it > 0L } ?: runCatching {
                File("/sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_max_freq").readText().trim().toLong()
            }.getOrNull() ?: 0L
            if (f > 0L) freqByCpu[cpu] = f
        }
        val partByCpu = runCatching {
            parseCpuPartsFromCpuinfo(File("/proc/cpuinfo").readText())
        }.getOrDefault(emptyMap())
        classifyCpuTopology(onlineCpus, freqByCpu, partByCpu)
    }.getOrNull()

    private fun fastPerformanceCpus(allowed: List<Int>): List<Int>? =
        readCpuTopologyProfile(allowed)?.fastCpus?.takeIf { it.isNotEmpty() }

    /**
     * Ranks Big performance cores ahead of the Prime thermal-spike cluster
     * (e.g. Cortex-A720/A725/Oryon-M ahead of Cortex-X4/X925/Oryon-L) for Eco power/thermal efficiency.
     */
    private fun bigNonPrimeCpus(allowed: List<Int>): List<Int>? =
        readCpuTopologyProfile(allowed)?.nonPrimeBigCpus?.takeIf { it.isNotEmpty() }

    /**
     * Counts non-prime Big performance cores (excluding both hottest Prime cores and LITTLE cores).
     */
    private fun bigNonPrimeCoreCount(allowed: List<Int>): Int =
        readCpuTopologyProfile(allowed)?.nonPrimeBigCount ?: 0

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
    @Volatile private var session: Session? = null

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
        val postReadyLines: ArrayDeque<String> = ArrayDeque(),
        @Volatile var pid: Int? = null,
        @Volatile var vkLockedMib: Int = 0,
        @Volatile var serverReady: Boolean = false,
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
        powerProfile: String = "sweetSpot",
        cpuCapPercent: Int = 85,
        gpuCapPercent: Int = 80,
        adaptiveSpeculative: Boolean = true,
        adaptiveThermal: Boolean = true,
        useVkDecode: Boolean = false,
    ): Map<String, Any?> {
        check(available) { strings.text("The embedded engine is unavailable for this device architecture.", "Le moteur embarqué est indisponible pour l’architecture de cet appareil.") }
        stop()
        val port = allocateLoopbackPort()
        val key = stableApiKey()
        val modelLabel = model.displayName
        val isTarkh = model.file.extension.equals("tarkh", ignoreCase = true)
        val isInkling = modelLabel.contains("inkling", ignoreCase = true)
        val isQwen4 = modelLabel.contains("qwen4", ignoreCase = true) ||
            modelLabel.contains("qwen-4", ignoreCase = true) ||
            modelLabel.contains("qwen_4", ignoreCase = true)
        val isMiniCpmO = ModelLibrary.isMiniCpmOModel(modelLabel)
        val isMiniCpm5 = !isMiniCpmO && (
            modelLabel.contains("minicpm5", ignoreCase = true) ||
                modelLabel.contains("minicpm-5", ignoreCase = true) ||
                modelLabel.contains("minicpm_5", ignoreCase = true)
            )
        val isNanbeige = modelLabel.contains("nanbeige", ignoreCase = true)
        val requiresQuantaCore = isTarkh || isQwen4 || isMiniCpmO || isMiniCpm5 || isNanbeige || ModelLibrary.requiresQuantaCore(modelLabel)
        val clampedCpuCap = cpuCapPercent.coerceIn(50, 100)
        val clampedGpuCap = gpuCapPercent.coerceIn(0, 100)
        val normalizedProfile = when (powerProfile.lowercase()) {
            "eco" -> "eco"
            "max" -> "max"
            else -> "sweetSpot"
        }
        val profileThreadFactor = when (normalizedProfile) {
            "eco" -> 0.60
            else -> 1.0 // sweetSpot & max use all perf cores for full cold-start burst; thermal-cap-c guards sustained heat
        }
        val effectiveThreadFactor = if (normalizedProfile == "eco") {
            minOf(profileThreadFactor, clampedCpuCap / 100.0)
        } else if (clampedCpuCap < 85) {
            clampedCpuCap / 100.0
        } else {
            1.0
        }
        val allowed = allowedCpus()
        val cpuTopo = allowed?.let(::readCpuTopologyProfile)
        val rankedAll = allowed?.let(::fastestCpus)
        val ecoRanked = cpuTopo?.nonPrimeBigCpus?.takeIf { it.isNotEmpty() } ?: rankedAll
        val nonPrimeBigCount = cpuTopo?.nonPrimeBigCount ?: 0
        val hasFastCoolEco = normalizedProfile == "eco" &&
            (ecoRanked?.size ?: 0) >= 4 &&
            nonPrimeBigCount >= 4
        val preferredCores = if (normalizedProfile == "eco") (ecoRanked ?: rankedAll) else rankedAll
        val fastCores = cpuTopo?.fastCpus?.takeIf { it.isNotEmpty() }
        val fastCount = fastCores?.size
            ?: ((allowed?.size ?: Runtime.getRuntime().availableProcessors()) - 1).coerceAtLeast(1)
        val autoQuantaDecodeThreads = cpuTopo?.recommendedDecodeThreads ?: fastCount
        val autoQuantaPrefillThreads = cpuTopo?.recommendedPrefillThreads ?: fastCount
        val workerLimit = if (isInkling || isQwen4 || isMiniCpmO || isMiniCpm5 || isNanbeige) fastCount else Int.MAX_VALUE
        val ecoThreads = 4.coerceAtMost(workerLimit)
        val requestedDecodeThreads = if (threads <= 0) 4 else threads
        val rawDecodeThreads = requestedDecodeThreads.coerceAtMost(workerLimit)
        val decodeThreads = if (hasFastCoolEco) {
            ecoThreads
        } else {
            kotlin.math.round(rawDecodeThreads * effectiveThreadFactor).toInt()
                .coerceIn(if (rawDecodeThreads >= 2) 2 else 1, workerLimit)
        }
        val batchThreads = if (prefillThreads > 0) prefillThreads else
            (requestedDecodeThreads * 2).coerceAtMost(fastCount)
        val effectiveBatchThreads = if (hasFastCoolEco) {
            ecoThreads
        } else {
            kotlin.math.round(batchThreads.coerceAtMost(workerLimit) * effectiveThreadFactor).toInt()
                .coerceIn(decodeThreads, workerLimit)
        }
        val effectiveGpuPrefill = useGpuPrefill && clampedGpuCap > 0
        val effectiveVkDecode = useVkDecode && clampedGpuCap > 0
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
        // Always route .tarkh / Qwen4 / MiniCPM-o 5.5 / MiniCPM5 / Tarkh-Mobile builds to quanta_core
        // (never falling back to legacy runtimes). Both Qwen4 and MiniCPM-o 5.5 natively consume `--mmproj`
        // via quanta_core/qwen4_vision.hpp (lazy 0 MiB idle RAM)!
        val effectiveProjector = if (requiresQuantaCore && !isQwen4 && !isMiniCpmO) null else projector
        val useQuantaCore = (requiresQuantaCore || (isInkling && effectiveProjector == null)) && qcBinary != null
        val binary = when {
            useQuantaCore -> qcBinary
            useOptimized -> optimized
            else -> portable
        }
        // Reclaim unused JVM/app buffers and (for large MoE models >= 3.5 GiB) automatically
        // purge idle background Android app caches BEFORE sampling MemAvailable and spawning
        // quanta_core so QuantaExpertPool claims the maximum clean RAM residency on every phone.
        val modelBytes = model.parts.sumOf { it.length() }
        if (useQuantaCore && modelBytes >= 3_500_000_000L) {
            runCatching {
                val res = purgeBackgroundRam()
                val freedMib = ((res["freedBytes"] as? Long) ?: 0L) / (1024L * 1024L)
                val afterMib = ((res["afterBytes"] as? Long) ?: 0L) / (1024L * 1024L)
                android.util.Log.i(
                    "TarkhEngine",
                    "Auto RAM purge before large MoE load: freed=${freedMib}MiB avail=${afterMib}MiB",
                )
            }
        } else {
            Runtime.getRuntime().gc()
        }
        val memInfo = ActivityManager.MemoryInfo().also { manager.getMemoryInfo(it) }
        val totalMemMib = (memInfo.totalMem / (1024L * 1024L)).toInt()
        // Adaptive zero-swap RAM ceiling scaling across 6 GB, 8 GB, 12 GB, 16 GB, and 24 GB phones:
        // leaves tight OS/LMKD headroom while reclaiming maximum usable RAM for active weights + Hot-Expert Pool.
        val safeMaxMib = when {
            totalMemMib < 7000 -> ((totalMemMib * 52) / 100).coerceAtLeast(1024)
            totalMemMib < 10000 -> ((totalMemMib * 64) / 100).coerceAtLeast(2048)
            totalMemMib < 15000 -> ((totalMemMib * 74) / 100).coerceAtLeast(4096)
            else -> ((totalMemMib * 80) / 100).coerceAtLeast(8192)
        }
        // When a multimodal vision projector (~586-687 MiB) is attached on <= 15 GB phones,
        // reserve 768 MiB of RAM headroom so Live Video + Whisper + Supertonic NEVER push Android
        // past the kswapd cliff and evict the active LLM hot-expert pool to UFS flash!
        val visionHeadroomMib = if (effectiveProjector != null && totalMemMib in 7000..15000) 768 else 0
        val safeAutoMib = when {
            totalMemMib < 7000 -> ((totalMemMib * 64) / 100 - 1500).coerceIn(1024, safeMaxMib)
            totalMemMib < 15000 -> ((totalMemMib * 72) / 100 - 1400 - visionHeadroomMib).coerceIn(1536, safeMaxMib)
            else -> ((totalMemMib * 78) / 100 - 1600).coerceIn(4096, safeMaxMib)
        }
        val effectiveRamReserveMib = when {
            !useQuantaCore || (!isQwen4 && !isMiniCpmO && !isMiniCpm5 && !isInkling) -> 0
            ramReserveGib == 0 -> 0 // Explicitly OFF (standard OS mmap)
            ramReserveGib > 0 -> (ramReserveGib * 1024).coerceAtMost(safeMaxMib)
            else -> safeAutoMib
        }
        // Live S20 FE & S24 Ultra finding:
        // - Monolithic GGUF Qwen4 (>14 GiB) embeds the 5.4 GB MADV_RANDOM PLE table on disk; subtract it from RAM.
        // - Native .tarkh Qwen4 (<14 GiB) ALREADY keeps PLE in external qwen4_ple.tarkh, so the full .tarkh
        //   weights + companion drafter (~220 MiB) stay hot in page cache and MUST NOT be underestimated or
        //   clamped down to GGUF's ramReserveMib (otherwise ctx=131072 allocates 1 GiB KV -> 739 MiB ZRAM thrash!).
        val drafterOverheadBytes = if (isTarkh) 256L * 1024L * 1024L else 0L
        val activeModelBytes = when {
            isQwen4 && isTarkh && modelBytes < 14_000_000_000L -> modelBytes + drafterOverheadBytes
            isQwen4 && isTarkh && modelBytes >= 14_000_000_000L -> 10_700_000_000L
            isQwen4 && modelBytes > 6_500_000_000L -> (modelBytes - 5_400_000_000L).coerceAtLeast(3_000_000_000L)
            else -> modelBytes + drafterOverheadBytes
        }
        val activeWeightsForKv = if (!isTarkh && effectiveRamReserveMib > 0) {
            minOf(activeModelBytes, effectiveRamReserveMib.toLong() * 1024L * 1024L)
        } else {
            activeModelBytes
        }
        // Exact per-model KV memory model & conservative Android LMKD / anti-ZRAM-swap RAM ceiling
        // (os_reserve = max(2.2 GiB, 25% of total RAM); avail_kv_ram = max(128 MiB, total - reserve - weights - workspace))
        val mibBytes = 1024L * 1024L
        val useK8v4 = cache != "f16"
        val kvBytesPerTok = when {
            isQwen4 || isMiniCpmO -> if (!useK8v4) 20480L else 8320L
            isNanbeige -> if (!useK8v4) 180224L else 73216L
            isMiniCpm5 -> if (useK8v4) 11648L else 28672L
            isInkling -> 8L * 8L * 4L * 68L
            else -> when (cache) {
                "q4_0" -> 24576L
                "q8_0" -> 36864L
                else -> 65536L
            }
        }
        val workspaceBytes = when {
            isQwen4 || isMiniCpmO -> 384L * mibBytes
            isNanbeige || isMiniCpm5 -> 320L * mibBytes
            isInkling -> 256L * mibBytes + (40L * 1024L * 8L * 4L * 68L)
            else -> 256L * mibBytes
        }
        val osReserveBytes = maxOf((22L * 1024L * mibBytes) / 10L, (memInfo.totalMem * 25L) / 100L)
        val nonKvBytes = osReserveBytes + activeWeightsForKv + workspaceBytes
        val availKvBytes = if (memInfo.totalMem > nonKvBytes + 128L * mibBytes) {
            memInfo.totalMem - nonKvBytes
        } else {
            128L * mibBytes
        }
        val rawSafeTokens = availKvBytes / kvBytesPerTok.coerceAtLeast(1L)
        val supports256k = useQuantaCore && (isQwen4 || isMiniCpmO || isMiniCpm5)
        val maxSafeRamCtx = ((rawSafeTokens / 1024L) * 1024L).toInt()
            .coerceIn(2048, if (supports256k) 262144 else 131072)

        // Allow up to 256K (262144) on Qwen4 / MiniCPM-o / MiniCPM5 via BinKV-Q4 + MFlashKV-Edge UFS spill
        // so 128K-256K never OOMs on mobile DRAM, while keeping strict RAM ceilings elsewhere.
        val effectiveContextSize = when {
            !useQuantaCore -> contextSize.coerceAtMost(maxSafeRamCtx).let { clamped ->
                when {
                    modelBytes >= 1_800_000_000L && memInfo.availMem < 3_500_000_000L -> clamped.coerceAtMost(8192)
                    modelBytes >= 1_800_000_000L && memInfo.availMem < 6_500_000_000L -> clamped.coerceAtMost(16384)
                    modelBytes >= 900_000_000L && memInfo.availMem < 3_000_000_000L -> clamped.coerceAtMost(16384)
                    else -> clamped
                }
            }
            supports256k -> contextSize.coerceIn(512, 262144)
            else -> contextSize.coerceIn(512, maxSafeRamCtx)
        }
        val enableKvSpill = useQuantaCore && (
            ((isQwen4 || isMiniCpmO) && effectiveContextSize >= 65536) ||
                (isMiniCpm5 && (effectiveContextSize > maxSafeRamCtx || effectiveContextSize >= 131072))
            )
        val kvCacheDir = File(workingDir, "kv_cache").apply { mkdirs() }
        val kvSpillDir = File(workingDir, "kv_spill").apply { mkdirs() }
        val safeCodec = codecSpec.lowercase().filter { it in 'a'..'z' || it == ',' }
            .split(',').filter { it.isNotEmpty() }.joinToString(",").ifEmpty { "full" }
        val cacheScope = PromptCache.digest(buildString {
            append("v7:$effectiveContextSize:$cache:gpu=$useGpuPrefill:vk=$effectiveVkDecode:turbo=$longContextTurbo:spill=$enableKvSpill:codec=$safeCodec:ram=$ramReserveGib:${binary.name}:${binary.length()}:${binary.lastModified()}\n")
            if (isInkling) append("k7:repack=0:b=64:ub=32\n")
            for (entry in listOfNotNull(model, effectiveProjector)) {
                append(entry.id).append('\n')
                for (part in entry.parts) {
                    append(part.name).append(':').append(part.length()).append(':')
                        .append(part.lastModified()).append('\n')
                }
            }
        })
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
        val isReap80 = modelLabel.contains("reap-80", ignoreCase = true) ||
            modelLabel.contains("reap80", ignoreCase = true)
        val isInkTurbo = modelLabel.contains("turbo", ignoreCase = true)
        val isInk48e = modelLabel.contains("48e", ignoreCase = true)
        val isInk128e = isInkling && (
            modelLabel.contains("128e", ignoreCase = true) ||
                (!isReap80 && !isInk48e &&
                    !modelLabel.contains("64e", ignoreCase = true) &&
                    !modelLabel.contains("80e", ignoreCase = true) &&
                    !modelLabel.contains("96e", ignoreCase = true))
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
            val modelLower = modelLabel.lowercase()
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
        val qwen4PleCandidate = if (isQwen4 && isTarkh) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        it.length() >= 100_000_000L &&
                        it.name.contains("qwen4", ignoreCase = true) &&
                        it.name.contains("ple", ignoreCase = true) &&
                        it.name.endsWith(".tarkh", ignoreCase = true)
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { it.parentFile == model.file.parentFile },
                        { it.lastModified() },
                    ),
                )
        } else null
        if (isQwen4 && isTarkh && qwen4PleCandidate == null && model.file.length() < 16_000_000_000L) {
            error(
                strings.text(
                    "Missing required companion file: qwen4_ple.tarkh (5.07 GB). Tap \"Download missing files\" in Models to complete the pack without overwriting existing files.",
                    "Fichier compagnon obligatoire manquant : qwen4_ple.tarkh (5,07 Go). Appuyez sur « Télécharger les fichiers manquants » dans Modèles pour compléter le pack sans écraser les fichiers existants.",
                ),
            )
        }
        // Prefer official multilingual+code drafters by default so non-chat workloads
        // (code, JSON, tool-calling, bilingual prompts) never regress. Skip packs
        // explicitly locked to a foreign language, and only fall back to a matching
        // single-language pack when no general official drafter is present.
        val activeLang = Locale.getDefault().language.lowercase(Locale.ROOT).take(2)
        val knownDrafterLangs = listOf("fr", "en", "es", "de", "ja", "zh")
        fun drafterLangTag(fileName: String): String? {
            val low = fileName.lowercase(Locale.ROOT)
            return knownDrafterLangs.firstOrNull { l ->
                low.contains("-$l-8k") || low.contains("-$l-12k") ||
                    low.contains("-$l-s8k") || low.contains("-$l.pack")
            }
        }
        fun isCompatibleDrafterLang(fileName: String): Boolean {
            val tag = drafterLangTag(fileName)
            return tag == null || tag == activeLang
        }
        fun isOfficialGeneralDrafter(fileName: String): Boolean = drafterLangTag(fileName) == null
        fun isDflash2Pack(fileName: String): Boolean {
            val low = fileName.lowercase(Locale.ROOT)
            return low.endsWith(".pack") &&
                (low.contains("dflash2") || low.contains("df2") || low.contains("-5l-"))
        }

        val qwen4TarkhDf2Candidate = if (isQwen4 && isTarkh) {
            val modelLower = modelLabel.lowercase()
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        isDflash2Pack(it.name) &&
                        it.name.contains("qwen4", ignoreCase = true) &&
                        isCompatibleDrafterLang(it.name)
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { isOfficialGeneralDrafter(it.name) },
                        {
                            val low = it.name.lowercase(Locale.ROOT)
                            when {
                                low.contains("prexon-v9") || low.contains("tarkh-sel") || low.contains("v2.6") -> 5
                                low.contains("v2.5.pack") || low.contains("v25.pack") -> 4
                                low.contains("v2.5") || low.contains("v25") -> 3
                                low.contains("v2.1") || low.contains("v21") || low.contains("onpolicy") -> 2
                                low.contains("tarkh-v2") -> 1
                                else -> 0
                            }
                        },
                        { it.parentFile == model.file.parentFile },
                        { modelLower.contains("turbo20") && it.name.contains("turbo20", ignoreCase = true) && it.name.contains("b8", ignoreCase = true) },
                        { modelLower.contains("apex20") && it.name.contains("apex20", ignoreCase = true) && it.name.contains("5l", ignoreCase = true) },
                        { !it.name.contains("block12", ignoreCase = true) && !it.name.contains("slim", ignoreCase = true) },
                        { it.name.contains("aligned", ignoreCase = true) },
                        { it.lastModified() },
                    ),
                )
        } else null
        val df2Candidate = if (isQwen4 && eagle3Qwen4Candidate == null) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        isDflash2Pack(it.name) &&
                        it.name.contains("qwen4", ignoreCase = true) &&
                        isCompatibleDrafterLang(it.name)
                }
                .maxWithOrNull(compareBy<File>({ isOfficialGeneralDrafter(it.name) }, { it.lastModified() }))
        } else null
        val nanbeigeDf2Candidate = if (isNanbeige) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        isDflash2Pack(it.name) &&
                        it.name.contains("nanbeige", ignoreCase = true) &&
                        isCompatibleDrafterLang(it.name)
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { isOfficialGeneralDrafter(it.name) },
                        { it.parentFile == model.file.parentFile },
                        { !it.name.contains("block16", ignoreCase = true) && !it.name.contains("block12", ignoreCase = true) },
                        { it.name.contains("ultra20bnd-aligned-5l-q4", ignoreCase = true) },
                        { it.name.contains("b8kd", ignoreCase = true) },
                        { it.name.contains("aligned", ignoreCase = true) },
                        { it.lastModified() },
                    ),
                )
        } else null
        val inklingDf2Candidate = if (isInkling && isTarkh) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        isDflash2Pack(it.name) &&
                        it.name.contains("inkling", ignoreCase = true) &&
                        isCompatibleDrafterLang(it.name)
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { isOfficialGeneralDrafter(it.name) },
                        { it.name.contains("v2.1", ignoreCase = true) || it.name.contains("v21", ignoreCase = true) },
                        { it.parentFile == model.file.parentFile },
                        { it.name.contains("aligned", ignoreCase = true) },
                        { it.lastModified() },
                    ),
                )
        } else null
        val minicpmoDsparkCandidate = if (isMiniCpmO && isTarkh) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    val low = it.name.lowercase(Locale.ROOT)
                    it.isFile &&
                        low.contains("dspark") &&
                        (low.contains("minicpm-o") || low.contains("minicpm_o") || low.contains("minicpmo") || low.contains("o55")) &&
                        low.endsWith(".dspk")
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { it.name.contains("hot24k", ignoreCase = true) },
                        { it.parentFile == model.file.parentFile },
                        { it.lastModified() },
                    ),
                )
        } else null
        val minicpmoDf2Candidate = if (isMiniCpmO && isTarkh) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    val low = it.name.lowercase(Locale.ROOT)
                    it.isFile &&
                        isDflash2Pack(it.name) &&
                        (low.contains("minicpm-o") || low.contains("minicpm_o") || low.contains("minicpmo") || low.contains("o55")) &&
                        isCompatibleDrafterLang(it.name)
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { isOfficialGeneralDrafter(it.name) },
                        { it.parentFile == model.file.parentFile },
                        { it.name.contains("v2.5", ignoreCase = true) || it.name.contains("v25", ignoreCase = true) },
                        { it.lastModified() },
                    ),
                )
        } else null
        val minicpm5Df2Candidate = if (isMiniCpm5 && isTarkh) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        isDflash2Pack(it.name) &&
                        it.name.contains("minicpm5", ignoreCase = true) &&
                        isCompatibleDrafterLang(it.name)
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { isOfficialGeneralDrafter(it.name) },
                        { it.parentFile == model.file.parentFile },
                        { it.name.contains("3l", ignoreCase = true) },
                        { it.lastModified() },
                    ),
                )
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
                        { it.name.contains("onpolicy", ignoreCase = true) || it.name.contains("v1.4", ignoreCase = true) },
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
            val modelLower = modelLabel.lowercase()
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        it.name.contains("eagle3", ignoreCase = true) &&
                        it.name.contains("minicpm5", ignoreCase = true) &&
                        it.name.endsWith(".pack", ignoreCase = true) &&
                        isCompatibleDrafterLang(it.name)
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { isOfficialGeneralDrafter(it.name) },
                        { it.parentFile == model.file.parentFile },
                        { isTarkh && (it.name.contains("v2.1", ignoreCase = true) || it.name.contains("v22", ignoreCase = true) || it.name.contains("v21", ignoreCase = true) || it.name.contains("v2-", ignoreCase = true) || it.name.contains("tarkh-v2", ignoreCase = true)) },
                        { isTarkh && it.name.contains("apex20pro", ignoreCase = true) },
                        { isTarkh && it.name.contains("v14", ignoreCase = true) },
                        { modelLower.contains("hybrid8l") && it.name.contains("hybrid8l", ignoreCase = true) },
                        { modelLower.contains("hybrid4l") && it.name.contains("hybrid4l", ignoreCase = true) },
                        { it.name.contains("chat", ignoreCase = true) || it.name.contains("v4", ignoreCase = true) },
                        { it.name.contains("s12k", ignoreCase = true) },
                        { it.name.contains("v3", ignoreCase = true) },
                        { it.lastModified() },
                    ),
                )
        } else null
        val minicpm5DsparkCandidate = if (isMiniCpm5) {
            allCompanionDirs.asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    val low = it.name.lowercase(Locale.ROOT)
                    it.isFile &&
                        low.contains("dspark") &&
                        !low.contains("minicpm-o") &&
                        !low.contains("minicpm_o") &&
                        !low.contains("minicpmo") &&
                        (low.endsWith(".dspk") ||
                            low.endsWith(".pack") ||
                            low.endsWith(".gguf"))
                }
                .maxWithOrNull(
                    compareBy<File>(
                        { it.name.endsWith(".dspk", ignoreCase = true) },
                        { it.name.contains("hot16k", ignoreCase = true) },
                        { it.name.contains("d2t12k", ignoreCase = true) },
                        { it.parentFile == model.file.parentFile },
                        { it.lastModified() },
                    ),
                )
        } else null
        val steerFamilyKey = when {
            isQwen4 -> "qwen4"
            isMiniCpmO -> "minicpm-o"
            isMiniCpm5 -> "minicpm5"
            isInkling -> "inkling"
            isNanbeige -> "nanbeige"
            else -> ""
        }
        val isAlreadyAbliterated = modelLabel.contains("abliterated", ignoreCase = true) ||
            modelLabel.contains("uncensored", ignoreCase = true)
        val steerCandidate = if (!isAlreadyAbliterated) {
            allCompanionDirs
                .asSequence()
                .flatMap { it.listFiles().orEmpty().asSequence() }
                .filter {
                    it.isFile &&
                        it.name.endsWith(".steer", ignoreCase = true) &&
                        it.length() in 64L..(16L * 1024L * 1024L)
                }
                .firstOrNull { f ->
                    val fStem = f.nameWithoutExtension.lowercase()
                    val mStem = model.file.nameWithoutExtension.lowercase()
                    fStem == mStem ||
                        fStem == "$mStem.uncensored" ||
                        fStem == "$mStem.abliterated" ||
                        fStem == "model" ||
                        (steerFamilyKey.isNotEmpty() && f.name.lowercase().contains(steerFamilyKey))
                }
        } else null
        val rawQuantaThreads = if (threads <= 0) autoQuantaDecodeThreads else rawDecodeThreads
        val quantaThreads = if (hasFastCoolEco) {
            ecoThreads
        } else {
            kotlin.math.round(rawQuantaThreads * effectiveThreadFactor).toInt()
                .coerceIn(if (fastCount >= 2) 2 else 1, workerLimit)
        }
        val rawQuantaPrefillThreads = when {
            prefillThreads > 0 -> prefillThreads.coerceAtMost(workerLimit)
            threads > 0 -> rawDecodeThreads
            else -> autoQuantaPrefillThreads
        }
        val quantaPrefillThreads = if (hasFastCoolEco) {
            ecoThreads
        } else {
            kotlin.math.round(rawQuantaPrefillThreads * effectiveThreadFactor).toInt()
                .coerceIn(quantaThreads, workerLimit)
        }
        val command = if (useQuantaCore) {
            mutableListOf(
                binary.path,
                "--server",
                "--host", "127.0.0.1", "--port", port.toString(),
                "--model", model.file.path, "--alias", "quanta-local",
                "--ctx-size", effectiveContextSize.toString(),
                "--threads", quantaThreads.toString(),
                "--slot-save-path", promptCache.directory.path,
                "--log-progress",
            ).apply {
                if (quantaPrefillThreads > quantaThreads) {
                    addAll(listOf("--threads-batch", quantaPrefillThreads.toString()))
                }
                // Empirical S24 Ultra finding: Snapdragon 8 Gen 3 CPU die (`cpu-1-2-1`) hits 80-83 C during
                // normal cold-battery (32-36 C) bursts, so passing --thermal-cap-c 78 caused PowerGovernor to
                // sleep 40-60% of every token! Keep sweetSpot/max 100% unthrottled (hardware DVFS guards die
                // natively). On 8-core SoCs with >= 4 non-prime Big cores (Fast Cool Eco 4T A720), avoid the
                // 75% sleep duty penalty while keeping --thermal-cap-c 86 as the hardware safety ceiling;
                // on devices with < 4 non-prime Big cores, keep the conservative 75% duty cap.
                val effectiveDutyPct = when {
                    hasFastCoolEco -> clampedCpuCap.coerceAtMost(100)
                    normalizedProfile == "eco" -> clampedCpuCap.coerceAtMost(75)
                    clampedCpuCap < 85 -> clampedCpuCap
                    else -> 100
                }
                if (effectiveDutyPct < 100) {
                    addAll(listOf("--cpu-duty-pct", effectiveDutyPct.toString()))
                }
                if (normalizedProfile == "eco") {
                    addAll(listOf("--thermal-cap-c", "86"))
                }
                if (effectiveRamReserveMib > 0) {
                    addAll(listOf("--ram-reserve-mib", effectiveRamReserveMib.toString()))
                }
                if (steerCandidate != null) {
                    addAll(listOf("--steer", steerCandidate.path))
                }
                val fitsForSpec = effectiveRamReserveMib == 0 ||
                    activeModelBytes <= (effectiveRamReserveMib.toLong() * 1024L * 1024L * 3L) / 2L
                if (isTarkh) {
                    // Persistent UFS 4.0 KV prefix caching enabled automatically for native .tarkh models.
                    addAll(listOf("--kv-cache-dir", kvCacheDir.path))
                    // TARKH-VQ v1 (.tarkh) Native Hardware-Prepacked Flagship Profiles (Tarkh-Turbo v17.4 i8mm/SDOT):
                    // 100% EXACT full-vocab logits (no aggressive HotVocabHead shortlist) so multilingual text,
                    // proper nouns, code identifiers, and JSON/XML tool-calling stay bit-exact lossless!
                    if (isQwen4) {
                        if (cache != "f16") {
                            // Tarkh v2.5: Native K4V4 KV (-28.3% KV RAM, 3/3 needles, 100% identical SHA on S24U & Pi 5).
                            add("--kv-k4v4")
                        }
                        if (effectiveContextSize >= 8192 || longContextTurbo) {
                            add("--kv-binkv-q4")
                            add("--kv-binkv-adaptive")
                        }
                        if (qwen4PleCandidate != null) {
                            addAll(listOf("--ple-file", qwen4PleCandidate.path))
                        }
                        // Tarkh-Spec v3.2 Law #1/#3: EMNLP 2026 Eq. 4 router scaling + K=6 flagship routing
                        // + 0-ULP exact full-vocab lm_head + full B=8 block (spec_k=7) under Oracle-O1 Hazard-K*(0..7)
                        // + exact full-expert verify (moe_spec_budget=0) -> up to 48.8 tok/s (63.9 peak) on S24 Ultra!
                        // Keep --k 6 active on ALL profiles (including Max) so Max is strictly fastest with
                        // identical GSM8K/MMLU quality (Eq. 4 recovers full K=8 accuracy at K=6).
                        add("--moe-eq4")
                        addAll(listOf("--k", "6"))
                        if (qwen4TarkhDf2Candidate != null) {
                            addAll(
                                listOf(
                                    "--dflash2", qwen4TarkhDf2Candidate.path,
                                    "--moe-spec-budget", "0",
                                    "--spec-k", "7",
                                    "--draft-conf", "0.35",
                                ),
                            )
                        }
                        if (effectiveProjector != null) {
                            addAll(listOf("--mmproj", effectiveProjector.file.path))
                        }
                    } else if (isMiniCpmO) {
                        // MiniCPM-o 5.5 (40L Qwen3.5-MoE hybrid, 10 Full-Attn GQA NKV=2 D=256, zero PLE):
                        // K4V4 KV (-72% vs FP16) + BinKV-Q4 + K=6 renorm routing on compact tiers (v2-XS/S/M,
                        // -25% MoE BW + lower KL on compact TVQ; preserve full native K=8 on HQ v2-L / v2-XL)
                        // + Official MiniCPM-o 5.5 DSpark drafter (preferred over legacy DFlash-2)
                        // + automatic lazy Q8_0-Pad32 Vision projector.
                        if (cache != "f16") {
                            add("--kv-k4v4")
                        }
                        if (effectiveContextSize >= 8192 || longContextTurbo) {
                            add("--kv-binkv-q4")
                            add("--kv-binkv-adaptive")
                        }
                        val o55Base = model.file.name.lowercase(Locale.ROOT)
                        val isMiniCpmOHq = model.file.length() >= 12_348_030_976L ||
                            o55Base.contains("-v2-l.") || o55Base.contains("_v2_l.") ||
                            o55Base.contains("-v2-xl.") || o55Base.contains("_v2_xl.") ||
                            o55Base.endsWith("-l.tarkh") || o55Base.endsWith("_l.tarkh") ||
                            o55Base.endsWith("-xl.tarkh") || o55Base.endsWith("_xl.tarkh")
                        if (!isMiniCpmOHq) {
                            addAll(listOf("--moe-layer-k", "6,6,6"))
                        }
                        if (minicpmoDsparkCandidate != null) {
                            addAll(
                                listOf(
                                    "--dspark", minicpmoDsparkCandidate.path,
                                    "--dspark-q4",
                                    "--dspark-k", "3",
                                    "--dspark-pmin", "0.55",
                                ),
                            )
                        } else if (minicpmoDf2Candidate != null) {
                            addAll(
                                listOf(
                                    "--dflash2", minicpmoDf2Candidate.path,
                                    "--moe-spec-budget", "0",
                                    "--spec-k", "4",
                                    "--draft-conf", "0.35",
                                ),
                            )
                        }
                        if (effectiveProjector != null) {
                            addAll(listOf("--mmproj", effectiveProjector.file.path))
                        }
                    } else if (isMiniCpm5) {
                        // 100% EXACT 0-drop routing (NEVER --moe-spec-budget 20 on top-16 MoE!) & exact full-vocab head.
                        // Keep exact FP16 KV at <=16K (NKV=2 is only 28 KiB/tok = 112 MiB @ 4K, 224 MiB @ 8K) and
                        // MFlashKV-Q8 at >=32K: MiniCPM5 has NKV=2 (GQA-16) with NO QK-Norm, so Q4_0 K (--kv-k4v4)
                        // corrupts multilingual attention (FR->ES drift & repetition loops) and is slower than FP16.
                        if (effectiveContextSize >= 8192 || longContextTurbo) {
                            add("--kv-binkv-q4")
                            add("--kv-binkv-adaptive")
                        }
                        if (minicpm5DsparkCandidate != null) {
                            addAll(
                                listOf(
                                    "--dspark", minicpm5DsparkCandidate.path,
                                    "--dspark-k", "4",
                                    "--dspark-pmin", "0.40",
                                ),
                            )
                        } else if (minicpm5Eagle3Candidate != null) {
                            // B=4 (2 exact SMMLA pairs) optimal on MiniCPM5 160E top-16 (+63% over B=8 -> 46+ tok/s EN code,
                            // with Eagle3AdaptiveCtrl B=6 turbo-burst & instant B=1 zero-regression guard on prose); B=5 on SDOT.
                            val isI8mm = binary.name.contains("i8mm", ignoreCase = true)
                            val cpmTreeNodes = if (isI8mm) "4" else "5"
                            val cpmSpecK = if (isI8mm) "3" else "4"
                            addAll(
                                listOf(
                                    "--eagle3", minicpm5Eagle3Candidate.path,
                                    "--spec-tree",
                                    "--tree-max-nodes", cpmTreeNodes,
                                    "--spec-k", cpmSpecK,
                                ),
                            )
                        } else if (minicpm5Df2Candidate != null) {
                            addAll(
                                listOf(
                                    "--dflash2", minicpm5Df2Candidate.path,
                                    "--spec-k", "4",
                                    "--draft-conf", "0.45",
                                    "--df2-vocab", "12288",
                                ),
                            )
                        }
                    } else if (isInkling) {
                        // EXACT K=8 loop routing (no --loop-k-sched) + DFLASH-2 + exact full-vocab head
                        if (cache != "f16") {
                            add("--kv-k8v4")
                        }
                        if (effectiveContextSize >= 8192 || longContextTurbo) {
                            add("--kv-binkv-q4")
                        }
                        if (inklingDf2Candidate != null) {
                            // Full B=8 block (spec_k=7) on ARM64 i8mm (+10.5% EN code + higher peaks, guarded by Dflash2BreakEvenCtrl);
                            // spec_k=5 on lower-bandwidth non-i8mm SDOT devices.
                            val inkSpecK = if (binary.name.contains("i8mm", ignoreCase = true)) "7" else "5"
                            addAll(
                                listOf(
                                    "--dflash2", inklingDf2Candidate.path,
                                    "--spec-k", inkSpecK,
                                    "--draft-conf", "0.35",
                                ),
                            )
                        } else {
                            add("--no-spec")
                        }
                    } else if (isNanbeige) {
                        if (cache != "f16") {
                            add("--kv-k8v4")
                        }
                        if (effectiveContextSize >= 8192 || longContextTurbo) {
                            add("--kv-binkv-q4")
                        }
                        if (nanbeigeDf2Candidate != null) {
                            addAll(
                                listOf(
                                    "--dflash2", nanbeigeDf2Candidate.path,
                                    "--draft-tap", "output",
                                    "--spec-k", "7",
                                    "--draft-conf", "0.55",
                                    "--df2-vocab", "8192",
                                ),
                            )
                        }
                    }
                } else if (isMiniCpm5) {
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
                    if (effectiveContextSize >= 8192 || longContextTurbo) {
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
                    // 44x hoisted RoPE, lazy grow-on-demand KV cache, zero-copy shared TileQ6_K_4r DFlash2 draft head!
                    addAll(listOf("--codec", safeCodec, "--lookup-max-t", "24"))
                    if (cache != "f16") {
                        add("--kv-k8v4")
                    }
                    if (nanbeigeDf2Candidate != null &&
                        memInfo.totalMem >= 5_500_000_000L &&
                        memInfo.availMem >= modelBytes + 550_000_000L
                    ) {
                        addAll(
                            listOf(
                                "--dflash2", nanbeigeDf2Candidate.path,
                                "--draft-tap", "output",
                                "--spec-k", "5",
                                "--draft-conf", "0.20",
                            ),
                        )
                    }
                    if (memInfo.totalMem <= 5_500_000_000L || memInfo.availMem < modelBytes + 850_000_000L) {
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
                if (!isTarkh && isQwen4) {
                    // Wave 12.5 + v1.3: Multi-script --codec + 4 MiB lazy pread() EmbdRowCache + Two-Stage Hot-64K + K8V4 KV + Native 40-Tensor QSA Sparse!
                    addAll(listOf("--codec", safeCodec, "--embd-cache-mib", "4", "--hot-head-tau", "4.5", "--kv-k8v4", "--no-prefault"))
                    if (effectiveProjector != null) {
                        addAll(listOf("--mmproj", effectiveProjector.file.path))
                    }
                    if (effectiveContextSize >= 8192 || longContextTurbo) {
                        addAll(listOf("--kv-sparse-k", "64"))
                    }
                }
                if (!isTarkh && isQwen4 && memInfo.totalMem <= 13_500_000_000L) {
                    // On <=12 GB phones, attach pre-packed Q4_0 tiles read-only from mmap (0 MiB RssAnon, 0.06s load)
                    // so Qwen4 + DFlash2 stays completely swap-free alongside Android OneUI + Flutter UI.
                    add("--no-pack-dense")
                }
                if (!isTarkh && effectiveGpuPrefill) {
                    add("--adreno-prefill")
                }
                if (isTarkh && clampedGpuCap == 0) {
                    addAll(listOf("--compute-mode", "cpu"))
                }
                if (isTarkh && effectiveVkDecode) {
                    add("--vk-decode")
                }
                if (!isTarkh && (cache == "q4_0" || longContextTurbo)) {
                    add("--kv-cold-q4")
                }
                if (!isTarkh && longContextTurbo) {
                    if (isQwen4) {
                        addAll(listOf("--moe-thresh", "0.06", "--moe-k-min", "5"))
                    } else if (!isMiniCpm5 && !isNanbeige) {
                        addAll(listOf("--attn-quest", "4096", "--moe-thresh", "0.50", "--moe-k-min", "4"))
                    }
                }
                if (!isTarkh && !isQwen4 && !isMiniCpm5 && !isNanbeige && eagleCandidate != null) {
                    // Two-Stage Hot-16k lm_head saves ~228 MiB RAM (skips cold head packing) + 3-5x faster lm_head!
                    addAll(listOf("--hot-head", eagleCandidate.path, "--hot-head-tau", "1.5"))
                }
                // Native .tarkh long-context (>=32K on <=18.5 GB phones): ALWAYS use MFlashKV-Edge (80-113 MiB bounded hot arena
                // + lazy app-private ext4/f2fs spill file) instead of legacy PagedKV (which reserved 2.33 GiB & starved preload!).
                val enableTarkhMflash = isTarkh && effectiveContextSize >= 32768 && memInfo.totalMem <= 18_500_000_000L
                if (enableTarkhMflash) {
                    if (!contains("--kv-binkv-q4")) {
                        add("--kv-binkv-q4")
                    }
                    if (!contains("--kv-mflash")) {
                        add("--kv-mflash")
                    }
                    if (!contains("--kv-spill-dir")) {
                        addAll(listOf("--kv-spill-dir", kvSpillDir.path))
                    }
                } else if (enableKvSpill) {
                    // Legacy GGUF or >18.5 GB device over-RAM PagedKV spill fallback
                    if (!contains("--kv-binkv-q4")) {
                        add("--kv-binkv-q4")
                    }
                    if (!contains("--kv-spill-dir")) {
                        addAll(listOf("--kv-spill-dir", kvSpillDir.path))
                    }
                }
                // Guard: keep modelBytes referenced for future RAM telemetry
                if (!isTarkh && memInfo.availMem < modelBytes && !longContextTurbo) {
                    add("--kv-cold-q4")
                }
            }
        } else mutableListOf(
            binary.path,
            "--host", "127.0.0.1", "--port", port.toString(),
            "--model", model.file.path, "--alias", "quanta-local",
            "--ctx-size", effectiveContextSize.toString(), "--parallel", "1",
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
            preferredCores?.let { ranked ->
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
                environment()["TMPDIR"] = workingDir.absolutePath
                environment()["LLAMA_API_KEY"] = key
                environment()["QUANTA_POWER_PROFILE"] = normalizedProfile
                environment()["QUANTA_CPU_CAP_PCT"] = clampedCpuCap.toString()
                environment()["QUANTA_GPU_CAP_PCT"] = clampedGpuCap.toString()
                if (clampedGpuCap == 0) {
                    environment()["TARKH_NO_VK"] = "1"
                }
                environment()["QUANTA_SPEC_ADAPTIVE"] = if (adaptiveSpeculative) "1" else "0"
                environment()["QUANTA_THERMAL_ADAPTIVE"] = if (adaptiveThermal) "1" else "0"
                if (isInkling) environment()["QUANTA_INKLING_PREFETCH_DENSE"] = "1"
            }
            .start()
        promptCache.registerScope(model.id, cacheScope)
        // Promote app + child engine to Foreground Service priority so lmkd protects Tarkh's RssAnon RAM reservation
        val fgBody = if (effectiveRamReserveMib > 0) {
            val gib = String.format(java.util.Locale.US, "%.1f", effectiveRamReserveMib / 1024.0)
            strings.text(
                "${model.displayName} · ${gib} GiB RAM reserved",
                "${model.displayName} · ${gib} Gio RAM réservée",
            )
        } else {
            model.displayName
        }
        EngineForegroundService.start(
            appContext,
            strings.text("Tarkh · Server active", "Tarkh · Serveur actif"),
            fgBody,
            strings.text("Stop server", "Couper le serveur"),
        )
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
                        if (line.contains("[tarkh-crash]")) {
                            android.util.Log.e("QuantaCore", line.take(400))
                        } else if (
                            line.contains("[qwen4-vision]") ||
                            line.contains("[minicpmo5-vision]") ||
                            line.contains("[chat]") ||
                            line.contains("[duplex]") ||
                            line.contains("[tarkh-qwen4]") ||
                            line.contains("[tarkh-minicpmo5]") ||
                            line.contains("[tarkh-vk]") ||
                            line.contains("[tarkh-profile]") ||
                            line.contains("[pool]") ||
                            line.contains("[think-budget]") ||
                            line.contains("[preload-qwen4]") ||
                            line.contains("[quanta-pool]") ||
                            line.contains("[zipf-pin]")
                        ) {
                            android.util.Log.i("QuantaCore", line.take(400))
                        }
                        synchronized(started.lines) {
                            if (started.lines.size >= 500) started.lines.removeFirst()
                            val clipped = line.take(600)
                            started.lines.addLast(clipped)
                            if (started.serverReady) {
                                if (started.postReadyLines.size >= 200) started.postReadyLines.removeFirst()
                                started.postReadyLines.addLast(clipped)
                            } else if (
                                line.contains("quanta_core server listening") ||
                                line.contains("HTTP server is listening")
                            ) {
                                started.serverReady = true
                            }
                        }
                    }
                }
            }
        }, "quanta-engine-log").apply { isDaemon = true; start() }
        return mapOf(
            "port" to port,
            "key" to key,
            "projector" to effectiveProjector?.file?.name,
            "engine" to (if (useQuantaCore) "quanta_core" else "llama.cpp"),
        )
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
        val outputRef = java.util.concurrent.atomic.AtomicReference("")
        val reader = Thread({
            outputRef.set(
                runCatching { proc.inputStream.bufferedReader().use { it.readText() } }
                    .getOrDefault(""),
            )
        }, "quanta-calibrate-read").apply {
            isDaemon = true
            start()
        }
        val finished = proc.waitFor(30, TimeUnit.SECONDS)
        if (!finished) {
            proc.destroyForcibly()
            proc.waitFor(2, TimeUnit.SECONDS)
            runCatching { proc.inputStream.close() }
            reader.join(1_000)
            error(strings.text("Calibration timed out.", "Le calibrage a expiré."))
        }
        reader.join(2_000)
        val output = outputRef.get()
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

    fun deleteModelCache(modelId: String): Long = promptCache.deleteModel(modelId)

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

    fun recentLogs(limit: Int = 400): List<String> {
        val current = session ?: return emptyList()
        val cap = limit.coerceIn(1, 500)
        return synchronized(current.lines) {
            current.lines.toList().takeLast(cap).map { line ->
                if (current.key.isNotEmpty()) line.replace(current.key, "[redacted]") else line
            }
        }
    }

    fun status(): Map<String, Any?> {
        val current = session ?: return mapOf("running" to false)
        if (current.process.isAlive) return mapOf("running" to true)
        val log = synchronized(current.lines) {
            // If the engine was already serving requests before crashing, inspect post-ready
            // runtime lines so benign startup probe messages (e.g. Mali UMA fallback) are never
            // misreported as the cause of a later runtime crash.
            val sourceLines = if (current.serverReady && current.postReadyLines.isNotEmpty()) {
                current.postReadyLines
            } else {
                current.lines
            }
            val errors = sourceLines.filter {
                it.contains("[tarkh-crash]", true) ||
                    it.contains("fatal", true) || it.contains("error", true) || it.contains("failed", true) ||
                    it.contains("cannot", true) || it.contains("invalid", true) ||
                    it.contains("unknown argument", true) || it.contains("exception", true) ||
                    it.contains("terminate", true) || it.contains("bad_alloc", true) ||
                    it.contains("missing", true) || it.contains("unsupported", true) ||
                    it.contains("mismatch", true) || it.contains("permission", true) ||
                    it.contains("address already in use", true) || it.contains("bind:", true)
            }
            val cause = errors.firstOrNull {
                it.contains("[tarkh-crash]", true) ||
                    it.contains("fatal", true) || it.contains("error loading model", true) ||
                    it.contains("unknown argument", true) || it.contains("failed to allocate", true) ||
                    it.contains("bad_alloc", true)
            }
            val selected = if (errors.isNotEmpty()) {
                (listOfNotNull(cause) + errors.takeLast(3)).distinct()
            } else {
                sourceLines.filter { it.isNotBlank() }.takeLast(6)
            }
            val joined = selected.joinToString("\n")
            if (current.key.isNotEmpty()) joined.replace(current.key, "[redacted]") else joined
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
        val battery = SystemTelemetry.readBatteryTelemetry(appContext)
        val hw = SystemTelemetry.readHardwareSnapshot()
        val (cpuMaxFreqMhz, cpuCurFreqMhz) = SystemTelemetry.readCpuFreqsMhz()
        val cpuDieTempC = SystemTelemetry.readCpuDieTempC()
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
            "batteryWatts" to battery.watts,
            "batteryTempC" to battery.tempC,
            "deviceManufacturer" to hw.manufacturer,
            "deviceModel" to hw.model,
            "socModel" to hw.socModel,
            "osVersion" to hw.osVersion,
            "cpuCores" to hw.cpuCores,
            "batteryPct" to battery.pct,
            "isCharging" to battery.isCharging,
            "cpuMaxFreqMhz" to cpuMaxFreqMhz,
            "cpuCurFreqMhz" to cpuCurFreqMhz,
            "cpuDieTempC" to cpuDieTempC,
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

    /**
     * Defense-in-depth orphan reaper: kills any stale `libquanta_core*` or `libquanta_engine*`
     * child process still running under our UID (e.g. after an Activity restart or crash) so
     * two 35B models can never compete for mobile RAM and trigger ZRAM thrashing.
     */
    private fun reapOrphanEngines(excludePid: Int? = null) {
        val myUid = runCatching { android.os.Process.myUid() }.getOrNull() ?: return
        val myPid = runCatching { android.os.Process.myPid() }.getOrNull() ?: return
        val killedPids = mutableListOf<Int>()
        runCatching {
            val entries = File("/proc").listFiles() ?: return@runCatching
            for (entry in entries) {
                val pid = entry.name.toIntOrNull() ?: continue
                if (pid <= 1 || pid == myPid || pid == excludePid) continue
                val uid = runCatching { android.system.Os.stat(entry.path).st_uid }.getOrNull() ?: continue
                if (uid != myUid) continue
                val cmdline = runCatching {
                    File(entry, "cmdline").readBytes().toString(Charsets.UTF_8)
                }.getOrNull() ?: continue
                if (cmdline.contains("--calibrate-json")) continue
                val isEngine = cmdline.contains("libquanta_core") || cmdline.contains("libquanta_engine")
                if (!isEngine) continue
                runCatching {
                    android.os.Process.killProcess(pid)
                    killedPids.add(pid)
                }
            }
        }
        if (killedPids.isNotEmpty()) {
            val deadline = System.currentTimeMillis() + 800L
            while (System.currentTimeMillis() < deadline) {
                if (killedPids.none { File("/proc/$it").exists() }) break
                runCatching { Thread.sleep(40) }
            }
        }
    }

    fun stop() {
        EngineForegroundService.stop(appContext)
        val current = session
        if (current != null) {
            val process = current.process
            try {
                process.destroyForcibly()
                check(process.waitFor(5, TimeUnit.SECONDS)) {
                    strings.text(
                        "Could not stop the previous engine.",
                        "Impossible d’arrêter le moteur précédent.",
                    )
                }
            } finally {
                if (!process.isAlive && session === current) {
                    session = null
                }
            }
        }
        reapOrphanEngines()
    }
}
