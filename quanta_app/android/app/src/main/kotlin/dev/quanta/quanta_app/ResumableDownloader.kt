package dev.quanta.quanta_app

import org.json.JSONObject
import java.io.EOFException
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.ConnectException
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.Proxy
import java.net.ProxySelector
import java.net.SocketException
import java.net.SocketTimeoutException
import java.net.URL
import java.net.UnknownHostException
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import javax.net.ssl.SSLException

internal data class DownloadFileSpec(
    val url: String,
    val safeName: String,
    val expectedBytes: Long = -1L,
)

internal data class DownloadProgressEvent(
    val active: Boolean,
    val modelId: String,
    val modelName: String,
    val fileIndex: Int,
    val fileCount: Int,
    val fileName: String,
    val fileBytes: Long,
    val fileTotal: Long,
    val overallFraction: Double,
    val bytesPerSecond: Double? = null,
    val etaSeconds: Int? = null,
    val resumedBytes: Long = 0L,
    val error: String? = null,
    val activeSource: String? = null,
    val status: String = when {
        active -> "downloading"
        error != null -> "failed"
        overallFraction >= 1.0 -> "completed"
        else -> "cancelled"
    },
) {
    fun toMap(): Map<String, Any?> = mapOf(
        "active" to active,
        "status" to status,
        "modelId" to modelId,
        "modelName" to modelName,
        "fileIndex" to fileIndex,
        "fileCount" to fileCount,
        "fileName" to fileName,
        "fileBytes" to fileBytes,
        "fileTotal" to fileTotal,
        "overallFraction" to overallFraction.coerceIn(0.0, 1.0),
        "bytesPerSecond" to bytesPerSecond,
        "etaSeconds" to etaSeconds,
        "resumedBytes" to resumedBytes,
        "error" to error,
        "activeSource" to activeSource,
    )
}

internal data class BundleDownloadOutcome(
    val ok: Boolean,
    val downloadedCount: Int,
    val totalBytes: Long,
    val activeSource: String? = null,
)

internal data class BundleSpaceCheck(
    val hasEnoughSpace: Boolean,
    val requiredBytes: Long,
    val remainingBytes: Long,
    val availableBytes: Long,
    val headroomBytes: Long,
)

internal class DownloadCancelledException(message: String) : IOException(message)

internal class FriendlyDownloadException(
    val code: String,
    override val message: String,
    cause: Throwable? = null,
) : IOException(message, cause)

internal data class PartMetadata(
    val etag: String? = null,
    val lastModified: String? = null,
    val total: Long = -1L,
    val url: String = "",
) {
    val ifRangeValidator: String?
        get() = etag?.takeIf { it.isNotBlank() } ?: lastModified?.takeIf { it.isNotBlank() }

    fun toJsonString(): String = JSONObject()
        .put("etag", etag ?: "")
        .put("lastModified", lastModified ?: "")
        .put("total", total)
        .put("url", url)
        .toString()

    companion object {
        fun readFrom(file: File): PartMetadata? {
            if (!file.isFile) return null
            return runCatching {
                val obj = JSONObject(file.readText(Charsets.UTF_8))
                PartMetadata(
                    etag = obj.optString("etag", "").trim().takeIf { it.isNotEmpty() },
                    lastModified = obj.optString("lastModified", "").trim().takeIf { it.isNotEmpty() },
                    total = obj.optLong("total", -1L),
                    url = obj.optString("url", ""),
                )
            }.getOrNull()
        }

        fun writeTo(file: File, meta: PartMetadata) {
            runCatching { file.writeText(meta.toJsonString(), Charsets.UTF_8) }
        }
    }
}

/**
 * Pure, testable resumable HTTP bundle downloader with:
 *  - Sidecar `.part.meta` (`ETag` / `Last-Modified`) + `If-Range` validation
 *  - Clean `200` restart (truncate) on validator mismatch or range ignored
 *  - Clean `416` handling (verifies remote `Content-Length` and finalizes if already complete)
 *  - Upfront total-bundle free disk space pre-check (all remaining bundle files + 512 MiB headroom)
 *  - Exponential backoff auto-retry (2s -> 5s -> 10s) on transient network errors
 *  - Complete `.part` + `.part.meta` cleanup on explicit user cancellation
 *  - Friendly localized error messages (zero raw Java exception class names)
 */
internal class ResumableDownloader(
    private val strings: NativeStrings,
    private val freeBytesProvider: (File) -> Long,
    private val clockMs: () -> Long = System::currentTimeMillis,
    private val sleepMs: (Long) -> Unit = Thread::sleep,
    private val retryBackoffsMs: LongArray = DEFAULT_RETRY_BACKOFFS_MS,
    private val safetyHeadroomBytes: Long = SAFETY_HEADROOM_BYTES,
    private val connectTimeoutMs: Int = 20_000,
    private val failoverConnectTimeoutMs: Int = DownloadSourceResolver.DEFAULT_FAILOVER_CONNECT_TIMEOUT_MS,
    private val readTimeoutMs: Int = 30_000,
    private val maxRedirects: Int = 6,
    private val dnsResolver: (String) -> Array<InetAddress> = { InetAddress.getAllByName(it) },
    private val isVpnActive: () -> Boolean = { false },
    private val hasProxyForUrl: (URL) -> Boolean = Companion::defaultHasProxyForUrl,
    private val downloadSource: DownloadSource = DownloadSource.AUTO,
    private val preferChinaMirrors: Boolean = false,
    private val candidateResolver: (String) -> List<DownloadCandidate> = { raw ->
        DownloadSourceResolver.resolveCandidates(raw, downloadSource, preferChinaMirrors)
    },
) {
    private val activeConnection = AtomicReference<HttpURLConnection?>(null)

    private class FailoverSessionState {
        var preferredSource: DownloadSource? = null
        var lastActiveSourceCode: String? = null
        val deadRepoSources: MutableSet<Pair<DownloadSource, String>> = linkedSetOf()
    }

    private fun orderedCandidatesFor(
        rawUrl: String,
        session: FailoverSessionState,
    ): List<DownloadCandidate> {
        val base = candidateResolver(rawUrl)
        return DownloadSourceResolver.prioritizeWithSessionHints(
            candidates = base,
            preferredSource = session.preferredSource,
            deadRepoSources = session.deadRepoSources,
        )
    }

    fun abortActiveConnection() {
        runCatching { activeConnection.getAndSet(null)?.disconnect() }
    }

    fun partFile(destDir: File, safeName: String): File = File(destDir, ".$safeName.part")
    fun metaFile(destDir: File, safeName: String): File = File(destDir, ".$safeName.part.meta")

    fun checkBundleSpace(
        destDir: File,
        items: List<DownloadFileSpec>,
        probeHeadWhenUnknown: Boolean = true,
        cancelled: AtomicBoolean = AtomicBoolean(false),
    ): BundleSpaceCheck = checkBundleSpaceInternal(
        destDir = destDir,
        items = items,
        probeHeadWhenUnknown = probeHeadWhenUnknown,
        cancelled = cancelled,
        session = FailoverSessionState(),
    )

    private fun checkBundleSpaceInternal(
        destDir: File,
        items: List<DownloadFileSpec>,
        probeHeadWhenUnknown: Boolean,
        cancelled: AtomicBoolean,
        session: FailoverSessionState,
    ): BundleSpaceCheck {
        destDir.mkdirs()
        var totalRemaining = 0L
        for (item in items) {
            if (cancelled.get()) {
                throw DownloadCancelledException(
                    strings.text("Download canceled.", "Téléchargement annulé."),
                )
            }
            val existingComplete = findExistingCompleteFile(destDir, item.safeName, item.expectedBytes)
            if (existingComplete != null) {
                continue
            }
            val dest = File(destDir, item.safeName)
            val part = partFile(destDir, item.safeName)
            val existingPart = if (part.isFile && part.length() > 0L) part.length() else 0L
            val metaTotal = PartMetadata.readFrom(metaFile(destDir, item.safeName))?.total ?: -1L
            var expected = when {
                existingPart > 0L && metaTotal > 0L -> metaTotal
                item.expectedBytes > 0L -> item.expectedBytes
                metaTotal > 0L -> metaTotal
                probeHeadWhenUnknown -> probeRemoteMetaWithFailover(item.url, cancelled, session).contentLength
                else -> -1L
            }
            if (dest.isFile && dest.length() > 0L && probeHeadWhenUnknown && dest.length() != expected) {
                val headLen = probeRemoteMetaWithFailover(item.url, cancelled, session).contentLength
                if (headLen > 0L) expected = headLen
            }
            if (expected > 0L) {
                if (dest.isFile && isPlausiblyComplete(dest, expected)) {
                    continue
                }
                totalRemaining += (expected - existingPart).coerceAtLeast(0L)
            }
        }
        val available = freeBytesProvider(destDir)
        val required = totalRemaining + safetyHeadroomBytes
        return BundleSpaceCheck(
            hasEnoughSpace = available >= required,
            requiredBytes = required,
            remainingBytes = totalRemaining,
            availableBytes = available,
            headroomBytes = safetyHeadroomBytes,
        )
    }

    /**
     * Checks whether [candidate] is a non-partial complete file matching [expectedBytes]
     * (exact or >= 90% of rounded GB catalog estimate, and no sibling `.part` file).
     */
    internal fun isPlausiblyComplete(candidate: File, expectedBytes: Long): Boolean {
        if (!candidate.isFile) return false
        val len = candidate.length()
        if (len <= 0L) return false
        val siblingPart = File(candidate.parentFile, "${candidate.name}.part")
        if (siblingPart.isFile && siblingPart.length() > 0L) return false
        if (expectedBytes <= 0L) return false
        val minComplete = ((expectedBytes * 90L) / 100L).coerceAtLeast(1L)
        return len >= minComplete
    }

    /**
     * Searches `destDir`, `destDir/drafters`, and direct 1-level model subfolders
     * for an already-complete copy of [safeName] so 1-click installs/upgrades NEVER
     * overwrite or re-download already-installed files.
     */
    internal fun findExistingCompleteFile(
        destDir: File,
        safeName: String,
        expectedBytes: Long,
    ): File? {
        if (safeName.isEmpty() || !destDir.isDirectory) return null
        val candidates = ArrayList<File>()
        candidates.add(File(destDir, safeName))
        val draftersDir = File(destDir, "drafters")
        if (draftersDir.isDirectory) {
            candidates.add(File(draftersDir, safeName))
        }
        destDir.listFiles()?.forEach { child ->
            if (child.isDirectory && child.name != "drafters" && !child.name.startsWith(".")) {
                candidates.add(File(child, safeName))
            }
        }
        for (cand in candidates) {
            if (isPlausiblyComplete(cand, expectedBytes)) {
                return cand
            }
        }
        return null
    }

    fun existingBundleBytesOnDisk(destDir: File, safeFileNames: List<String>): Long {
        if (!destDir.isDirectory || safeFileNames.isEmpty()) return 0L
        var onDisk = 0L
        val seen = HashSet<String>()
        for (rawName in safeFileNames) {
            val safeName = File(rawName).name.replace(Regex("[^A-Za-z0-9._-]"), "_")
            if (safeName.isEmpty() || !seen.add(safeName)) continue
            val dest = File(destDir, safeName)
            val part = partFile(destDir, safeName)
            var foundBytes = when {
                dest.isFile && dest.length() > 0L -> dest.length()
                part.isFile && part.length() > 0L -> part.length()
                else -> 0L
            }
            if (foundBytes == 0L) {
                val inDrafters = File(File(destDir, "drafters"), safeName)
                if (inDrafters.isFile && inDrafters.length() > 0L) {
                    foundBytes = inDrafters.length()
                } else {
                    val inSub = destDir.listFiles()?.firstOrNull { child ->
                        child.isDirectory && !child.name.startsWith(".") &&
                            File(child, safeName).let { it.isFile && it.length() > 0L }
                    }?.let { File(it, safeName) }
                    if (inSub != null) foundBytes = inSub.length()
                }
            }
            onDisk += foundBytes
        }
        return onDisk
    }

    fun hasEnoughSpaceForBytes(
        destDir: File,
        totalBundleBytes: Long,
        safeFileNames: List<String> = emptyList(),
    ): BundleSpaceCheck {
        destDir.mkdirs()
        val available = freeBytesProvider(destDir)
        val alreadyOnDisk = existingBundleBytesOnDisk(destDir, safeFileNames)
        val remaining = (totalBundleBytes - alreadyOnDisk).coerceAtLeast(0L)
        val required = remaining + safetyHeadroomBytes
        return BundleSpaceCheck(
            hasEnoughSpace = available >= required,
            requiredBytes = required,
            remainingBytes = remaining,
            availableBytes = available,
            headroomBytes = safetyHeadroomBytes,
        )
    }

    fun downloadBundle(
        destDir: File,
        modelId: String,
        modelName: String,
        items: List<DownloadFileSpec>,
        cancelled: AtomicBoolean,
        preservePartOnCancel: AtomicBoolean = AtomicBoolean(false),
        onProgress: (DownloadProgressEvent) -> Unit,
    ): BundleDownloadOutcome {
        require(items.isNotEmpty()) {
            strings.text("No valid model files to download.", "Aucun fichier de modèle valide à télécharger.")
        }
        destDir.mkdirs()

        val session = FailoverSessionState()

        // Pre-check total bundle disk space upfront (all remaining files + 512 MiB headroom).
        val space = checkBundleSpaceInternal(
            destDir = destDir,
            items = items,
            probeHeadWhenUnknown = true,
            cancelled = cancelled,
            session = session,
        )
        if (!space.hasEnoughSpace) {
            throw FriendlyDownloadException(
                code = "insufficient_storage",
                message = insufficientStorageMessage(space.requiredBytes, space.availableBytes),
            )
        }

        val fileCount = items.size
        var totalDownloadedBytes = 0L
        var downloadedCount = 0

        try {
            for ((idx, item) in items.withIndex()) {
                checkNotCancelled(cancelled)
                val fileNum = idx + 1
                val written = downloadSingleFileWithRetry(
                    destDir = destDir,
                    modelId = modelId,
                    modelName = modelName,
                    item = item,
                    fileIndex = fileNum,
                    fileCount = fileCount,
                    cancelled = cancelled,
                    session = session,
                    onProgress = onProgress,
                )
                totalDownloadedBytes += written
                downloadedCount += 1
            }

            onProgress(
                DownloadProgressEvent(
                    active = false,
                    modelId = modelId,
                    modelName = modelName,
                    fileIndex = fileCount,
                    fileCount = fileCount,
                    fileName = items.last().safeName,
                    fileBytes = totalDownloadedBytes,
                    fileTotal = totalDownloadedBytes,
                    overallFraction = 1.0,
                    activeSource = session.lastActiveSourceCode,
                    status = "completed",
                ),
            )
            return BundleDownloadOutcome(
                ok = true,
                downloadedCount = downloadedCount,
                totalBytes = totalDownloadedBytes,
                activeSource = session.lastActiveSourceCode,
            )
        } catch (t: Throwable) {
            if (cancelled.get() || t is DownloadCancelledException) {
                if (!preservePartOnCancel.get()) {
                    cleanupBundleParts(destDir, items)
                }
                throw DownloadCancelledException(
                    strings.text("Download canceled.", "Téléchargement annulé."),
                )
            }
            if (t is FriendlyDownloadException) throw t
            throw translateThrowable(t)
        }
    }

    private fun cleanupBundleParts(destDir: File, items: List<DownloadFileSpec>) {
        for (item in items) {
            runCatching { partFile(destDir, item.safeName).delete() }
            runCatching { metaFile(destDir, item.safeName).delete() }
        }
    }

    private fun downloadSingleFileWithRetry(
        destDir: File,
        modelId: String,
        modelName: String,
        item: DownloadFileSpec,
        fileIndex: Int,
        fileCount: Int,
        cancelled: AtomicBoolean,
        session: FailoverSessionState,
        onProgress: (DownloadProgressEvent) -> Unit,
    ): Long {
        var attempt = 0
        while (true) {
            checkNotCancelled(cancelled)
            val candidates = orderedCandidatesFor(item.url, session)
            if (candidates.isEmpty()) {
                throw FriendlyDownloadException(
                    code = "download_error",
                    message = strings.text(
                        "Invalid download URL for ${item.safeName}.",
                        "URL de téléchargement invalide pour ${item.safeName}.",
                    ),
                )
            }

            var lastError: Throwable? = null
            var anyTransient = false

            for ((idx, candidate) in candidates.withIndex()) {
                checkNotCancelled(cancelled)
                val hasMoreFallbacks = idx < candidates.lastIndex
                val connTimeout = if (hasMoreFallbacks) {
                    minOf(connectTimeoutMs, failoverConnectTimeoutMs)
                } else {
                    connectTimeoutMs
                }
                try {
                    val bytes = downloadSingleFileOnce(
                        destDir = destDir,
                        modelId = modelId,
                        modelName = modelName,
                        item = item,
                        candidate = candidate,
                        connectTimeoutMsOverride = connTimeout,
                        fileIndex = fileIndex,
                        fileCount = fileCount,
                        cancelled = cancelled,
                        onProgress = onProgress,
                    )
                    if (!candidate.isDirect) {
                        session.preferredSource = candidate.source
                    }
                    session.lastActiveSourceCode = candidate.sourceCode
                    return bytes
                } catch (t: Throwable) {
                    if (cancelled.get() || t is DownloadCancelledException) {
                        throw DownloadCancelledException(
                            strings.text("Download canceled.", "Téléchargement annulé."),
                        )
                    }
                    if (t is FriendlyDownloadException &&
                        (t.code == "insufficient_storage" || t.code == "io_finalize")
                    ) {
                        throw t
                    }
                    if (t is FriendlyDownloadException &&
                        t.code == "http_not_found" &&
                        candidate.repoKey != null
                    ) {
                        session.deadRepoSources.add(candidate.source to candidate.repoKey)
                    }
                    if (isTransientError(t)) {
                        anyTransient = true
                    }
                    lastError = t
                    // Immediately try the next fallback mirror without backoff delay.
                    if (hasMoreFallbacks) {
                        continue
                    }
                }
            }

            val err = lastError ?: IOException("Download failed")
            if (!anyTransient || attempt >= retryBackoffsMs.size) {
                if (err is FriendlyDownloadException) throw err
                throw translateThrowable(err)
            }
            val delayMs = retryBackoffsMs[attempt]
            attempt += 1
            sleepInterruptible(delayMs, cancelled)
        }
    }

    private fun downloadSingleFileOnce(
        destDir: File,
        modelId: String,
        modelName: String,
        item: DownloadFileSpec,
        candidate: DownloadCandidate,
        connectTimeoutMsOverride: Int,
        fileIndex: Int,
        fileCount: Int,
        cancelled: AtomicBoolean,
        onProgress: (DownloadProgressEvent) -> Unit,
    ): Long {
        val safeName = item.safeName
        val candidateUrl = candidate.url
        val activeSourceCode = candidate.sourceCode
        val dest = File(destDir, safeName)
        val part = partFile(destDir, safeName)
        val meta = metaFile(destDir, safeName)
        val fileIdxZero = fileIndex - 1

        var existingPartBytes = if (part.isFile && part.length() > 0L) part.length() else 0L
        var savedMeta = if (existingPartBytes > 0L) PartMetadata.readFrom(meta) else null

        // Strictly idempotent skip: if target already exists and is complete in models/,
        // models/drafters/, or a model subfolder, NEVER overwrite or re-download it.
        val existingComplete = findExistingCompleteFile(destDir, safeName, item.expectedBytes)
        if (existingComplete != null) {
            val existingLen = existingComplete.length()
            runCatching { part.delete() }
            runCatching { meta.delete() }
            onProgress(
                DownloadProgressEvent(
                    active = true,
                    modelId = modelId,
                    modelName = modelName,
                    fileIndex = fileIndex,
                    fileCount = fileCount,
                    fileName = safeName,
                    fileBytes = existingLen,
                    fileTotal = existingLen,
                    overallFraction = fileIndex.toDouble() / fileCount.toDouble(),
                    activeSource = activeSourceCode,
                ),
            )
            return existingLen
        }

        onProgress(
            DownloadProgressEvent(
                active = true,
                modelId = modelId,
                modelName = modelName,
                fileIndex = fileIndex,
                fileCount = fileCount,
                fileName = safeName,
                fileBytes = existingPartBytes,
                fileTotal = item.expectedBytes.coerceAtLeast(0L),
                overallFraction = fileIdxZero.toDouble() / fileCount.toDouble(),
                resumedBytes = existingPartBytes,
                activeSource = activeSourceCode,
            ),
        )

        var conn: HttpURLConnection? = null
        try {
            var (opened, code) = openWithRedirects(
                urlStr = candidateUrl,
                method = "GET",
                rangeStart = existingPartBytes,
                ifRange = if (existingPartBytes > 0L) savedMeta?.ifRangeValidator else null,
                cancelled = cancelled,
                connectTimeoutMsOverride = connectTimeoutMsOverride,
            )

            // Handle HTTP 416 cleanly: check remote Content-Length before deciding to finalize vs restart.
            if (code == 416 && existingPartBytes > 0L) {
                val rangeTotal416 = parseContentRangeTotal(opened.getHeaderField("Content-Range"))
                val etag416 = opened.getHeaderField("ETag")?.trim()?.takeIf { it.isNotEmpty() }
                val lm416 = opened.getHeaderField("Last-Modified")?.trim()?.takeIf { it.isNotEmpty() }
                opened.disconnect()

                val headInfo = if (rangeTotal416 <= 0L || (savedMeta?.ifRangeValidator != null && etag416 == null && lm416 == null)) {
                    probeRemoteMeta(candidateUrl, cancelled, connectTimeoutMsOverride)
                } else {
                    RemoteHeadInfo(rangeTotal416, etag416, lm416)
                }
                val remoteTotal = if (rangeTotal416 > 0L) rangeTotal416 else headInfo.contentLength
                val remoteEtag = etag416 ?: headInfo.etag
                val remoteLm = lm416 ?: headInfo.lastModified

                val validatorConflict =
                    (savedMeta?.etag != null && remoteEtag != null && savedMeta.etag != remoteEtag) ||
                        (savedMeta?.etag == null && savedMeta?.lastModified != null && remoteLm != null && savedMeta.lastModified != remoteLm)

                if (!validatorConflict && remoteTotal > 0L && part.length() == remoteTotal) {
                    // Local .part is already 100% complete -> finalize atomically without re-downloading!
                    finalizePartAtomic(part, meta, dest, safeName)
                    onProgress(
                        DownloadProgressEvent(
                            active = true,
                            modelId = modelId,
                            modelName = modelName,
                            fileIndex = fileIndex,
                            fileCount = fileCount,
                            fileName = safeName,
                            fileBytes = remoteTotal,
                            fileTotal = remoteTotal,
                            overallFraction = fileIndex.toDouble() / fileCount.toDouble(),
                            resumedBytes = remoteTotal,
                            activeSource = activeSourceCode,
                        ),
                    )
                    return remoteTotal
                }

                // Stale or oversized .part -> remove cleanly and restart from byte 0.
                runCatching { part.delete() }
                runCatching { meta.delete() }
                existingPartBytes = 0L
                savedMeta = null
                val restarted = openWithRedirects(
                    urlStr = candidateUrl,
                    method = "GET",
                    rangeStart = 0L,
                    ifRange = null,
                    cancelled = cancelled,
                    connectTimeoutMsOverride = connectTimeoutMsOverride,
                )
                opened = restarted.first
                code = restarted.second
            }

            conn = opened
            activeConnection.set(opened)

            if (code != 200 && code != 206) {
                throw httpStatusException(code, safeName)
            }

            val respEtag = opened.getHeaderField("ETag")?.trim()?.takeIf { it.isNotEmpty() }
            val respLm = opened.getHeaderField("Last-Modified")?.trim()?.takeIf { it.isNotEmpty() }
            val contentRange = opened.getHeaderField("Content-Range")

            var resumed = code == 206 && existingPartBytes > 0L
            if (resumed && !contentRange.isNullOrBlank()) {
                val rangeStartParsed = parseContentRangeStart(contentRange)
                if (rangeStartParsed != null && rangeStartParsed != existingPartBytes) {
                    // Server returned an unexpected byte range; abort and restart from 0 cleanly.
                    opened.disconnect()
                    activeConnection.compareAndSet(opened, null)
                    runCatching { part.delete() }
                    runCatching { meta.delete() }
                    existingPartBytes = 0L
                    savedMeta = null
                    val fresh = openWithRedirects(
                        urlStr = candidateUrl,
                        method = "GET",
                        rangeStart = 0L,
                        ifRange = null,
                        cancelled = cancelled,
                        connectTimeoutMsOverride = connectTimeoutMsOverride,
                    )
                    conn = fresh.first
                    activeConnection.set(fresh.first)
                    if (fresh.second != 200) throw httpStatusException(fresh.second, safeName)
                    resumed = false
                }
            }

            val activeConn = conn
            val activeEtag = activeConn.getHeaderField("ETag")?.trim()?.takeIf { it.isNotEmpty() } ?: respEtag
            val activeLm = activeConn.getHeaderField("Last-Modified")?.trim()?.takeIf { it.isNotEmpty() } ?: respLm
            val activeContentRange = activeConn.getHeaderField("Content-Range")

            if (!resumed && existingPartBytes > 0L) {
                // Server returned 200 (If-Range mismatch or range ignored) -> truncate .part and restart cleanly!
                existingPartBytes = 0L
            }

            val expectedTotal = if (resumed) {
                val fromHeader = parseContentRangeTotal(activeContentRange)
                when {
                    fromHeader > 0L -> fromHeader
                    activeConn.contentLengthLong > 0L -> existingPartBytes + activeConn.contentLengthLong
                    else -> item.expectedBytes
                }
            } else {
                val cl = activeConn.contentLengthLong
                if (cl > 0L) cl else item.expectedBytes
            }

            // Skip re-downloading if exact completed file already exists on disk.
            if (dest.isFile && expectedTotal > 0L && dest.length() == expectedTotal) {
                activeConn.disconnect()
                runCatching { part.delete() }
                runCatching { meta.delete() }
                onProgress(
                    DownloadProgressEvent(
                        active = true,
                        modelId = modelId,
                        modelName = modelName,
                        fileIndex = fileIndex,
                        fileCount = fileCount,
                        fileName = safeName,
                        fileBytes = expectedTotal,
                        fileTotal = expectedTotal,
                        overallFraction = fileIndex.toDouble() / fileCount.toDouble(),
                        activeSource = activeSourceCode,
                    ),
                )
                return expectedTotal
            }

            // Re-verify free space including 512 MiB safety headroom when server reveals actual size.
            if (expectedTotal > 0L) {
                val remainingNeeded = (expectedTotal - existingPartBytes).coerceAtLeast(0L)
                val requiredWithHeadroom = remainingNeeded + safetyHeadroomBytes
                val freeNow = freeBytesProvider(destDir)
                if (requiredWithHeadroom > freeNow) {
                    throw FriendlyDownloadException(
                        code = "insufficient_storage",
                        message = insufficientStorageMessage(requiredWithHeadroom, freeNow),
                    )
                }
            }

            // Persist sidecar metadata BEFORE streaming bytes so interrupted transfers always send If-Range.
            PartMetadata.writeTo(
                meta,
                PartMetadata(
                    etag = activeEtag ?: savedMeta?.etag,
                    lastModified = activeLm ?: savedMeta?.lastModified,
                    total = expectedTotal,
                    url = candidateUrl,
                ),
            )

            var fileWritten = existingPartBytes
            var sessionWritten = 0L
            val startMs = clockMs()
            var lastEmit = startMs
            var lastWindowMs = startMs
            var lastWindowBytes = 0L
            var emaBps = 0.0

            activeConn.inputStream.use { inp ->
                // append = resumed; when resumed == false (HTTP 200), FileOutputStream truncates .part to 0!
                FileOutputStream(part, resumed).use { out ->
                    val buf = ByteArray(256 * 1024)
                    while (true) {
                        checkNotCancelled(cancelled)
                        val n = inp.read(buf)
                        if (n < 0) break
                        if (n == 0) continue
                        out.write(buf, 0, n)
                        fileWritten += n
                        sessionWritten += n
                        val now = clockMs()
                        if (now - lastEmit >= 250L) {
                            val windowMs = (now - lastWindowMs).coerceAtLeast(1L)
                            val instBps = ((sessionWritten - lastWindowBytes) * 1000.0) / windowMs.toDouble()
                            emaBps = if (emaBps <= 0.0) instBps else (emaBps * 0.65 + instBps * 0.35)
                            lastWindowMs = now
                            lastWindowBytes = sessionWritten
                            val speedBps = if (emaBps > 0.0) emaBps else {
                                val totalMs = (now - startMs).coerceAtLeast(1L)
                                (sessionWritten * 1000.0) / totalMs.toDouble()
                            }
                            val etaSec = if (expectedTotal > 0L && speedBps > 1024.0) {
                                val remaining = (expectedTotal - fileWritten).coerceAtLeast(0L)
                                (remaining / speedBps).toInt().coerceAtLeast(0)
                            } else null
                            val fileFrac = if (expectedTotal > 0L) {
                                (fileWritten.toDouble() / expectedTotal.toDouble()).coerceIn(0.0, 1.0)
                            } else 0.0
                            val overall = (fileIdxZero.toDouble() + fileFrac) / fileCount.toDouble()
                            onProgress(
                                DownloadProgressEvent(
                                    active = true,
                                    modelId = modelId,
                                    modelName = modelName,
                                    fileIndex = fileIndex,
                                    fileCount = fileCount,
                                    fileName = safeName,
                                    fileBytes = fileWritten,
                                    fileTotal = expectedTotal.coerceAtLeast(0L),
                                    overallFraction = overall,
                                    bytesPerSecond = speedBps,
                                    etaSeconds = etaSec,
                                    resumedBytes = if (resumed) existingPartBytes else 0L,
                                    activeSource = activeSourceCode,
                                ),
                            )
                            lastEmit = now
                        }
                    }
                    out.flush()
                    runCatching { out.fd.sync() }
                }
            }
            activeConn.disconnect()
            activeConnection.compareAndSet(activeConn, null)

            if (expectedTotal > 0L && fileWritten != expectedTotal) {
                throw EOFException("Truncated stream: expected $expectedTotal bytes, got $fileWritten")
            }

            finalizePartAtomic(part, meta, dest, safeName)
            onProgress(
                DownloadProgressEvent(
                    active = true,
                    modelId = modelId,
                    modelName = modelName,
                    fileIndex = fileIndex,
                    fileCount = fileCount,
                    fileName = safeName,
                    fileBytes = fileWritten,
                    fileTotal = expectedTotal.coerceAtLeast(fileWritten),
                    overallFraction = fileIndex.toDouble() / fileCount.toDouble(),
                    resumedBytes = if (resumed) existingPartBytes else 0L,
                    activeSource = activeSourceCode,
                ),
            )
            return fileWritten
        } finally {
            activeConnection.compareAndSet(conn, null)
            runCatching { conn?.disconnect() }
        }
    }

    private fun finalizePartAtomic(part: File, meta: File, dest: File, safeName: String) {
        if (dest.exists() && !dest.delete()) {
            throw FriendlyDownloadException(
                code = "io_finalize",
                message = strings.text(
                    "Could not replace existing file $safeName.",
                    "Impossible de remplacer le fichier existant $safeName.",
                ),
            )
        }
        if (!part.renameTo(dest)) {
            throw FriendlyDownloadException(
                code = "io_finalize",
                message = strings.text(
                    "Could not finalize $safeName.",
                    "Impossible de finaliser $safeName.",
                ),
            )
        }
        runCatching { meta.delete() }
    }

    private data class RemoteHeadInfo(
        val contentLength: Long,
        val etag: String?,
        val lastModified: String?,
    )

    private fun probeRemoteMetaWithFailover(
        rawUrl: String,
        cancelled: AtomicBoolean,
        session: FailoverSessionState,
    ): RemoteHeadInfo {
        val candidates = orderedCandidatesFor(rawUrl, session)
        for ((idx, candidate) in candidates.withIndex()) {
            checkNotCancelled(cancelled)
            val hasMoreFallbacks = idx < candidates.lastIndex
            val connTimeout = if (hasMoreFallbacks) {
                minOf(connectTimeoutMs, failoverConnectTimeoutMs)
            } else {
                connectTimeoutMs
            }
            val (info, code) = probeRemoteMetaWithCode(candidate.url, cancelled, connTimeout)
            if (code in 200..299 && info.contentLength > 0L) {
                if (!candidate.isDirect) {
                    session.preferredSource = candidate.source
                }
                return info
            }
            if (code == 404 && candidate.repoKey != null) {
                session.deadRepoSources.add(candidate.source to candidate.repoKey)
            }
        }
        return RemoteHeadInfo(-1L, null, null)
    }

    private fun probeRemoteMeta(
        urlStr: String,
        cancelled: AtomicBoolean,
        connectTimeoutMsOverride: Int = connectTimeoutMs,
    ): RemoteHeadInfo = probeRemoteMetaWithCode(urlStr, cancelled, connectTimeoutMsOverride).first

    private fun probeRemoteMetaWithCode(
        urlStr: String,
        cancelled: AtomicBoolean,
        connectTimeoutMsOverride: Int,
    ): Pair<RemoteHeadInfo, Int> {
        checkNotCancelled(cancelled)
        return try {
            val (conn, code) = openWithRedirects(
                urlStr = urlStr,
                method = "HEAD",
                rangeStart = 0L,
                ifRange = null,
                cancelled = cancelled,
                connectTimeoutMsOverride = connectTimeoutMsOverride,
            )
            try {
                if (code in 200..299) {
                    RemoteHeadInfo(
                        contentLength = conn.contentLengthLong,
                        etag = conn.getHeaderField("ETag")?.trim()?.takeIf { it.isNotEmpty() },
                        lastModified = conn.getHeaderField("Last-Modified")?.trim()?.takeIf { it.isNotEmpty() },
                    ) to code
                } else {
                    RemoteHeadInfo(-1L, null, null) to code
                }
            } finally {
                conn.disconnect()
            }
        } catch (e: DownloadCancelledException) {
            throw e
        } catch (_: Throwable) {
            RemoteHeadInfo(-1L, null, null) to -1
        }
    }

    private fun extractEmbeddedIpv4Prefix(addr: InetAddress): Pair<Int, Int>? {
        val b = addr.address
        if (b.size == 4) {
            return (b[0].toInt() and 0xFF) to (b[1].toInt() and 0xFF)
        }
        if (b.size == 16) {
            val b0 = b[0].toInt() and 0xFF
            val b1 = b[1].toInt() and 0xFF
            val b2 = b[2].toInt() and 0xFF
            val b3 = b[3].toInt() and 0xFF
            val isV4Mapped = (0 until 10).all { b[it].toInt() == 0 } &&
                (b[10].toInt() and 0xFF) == 0xFF &&
                (b[11].toInt() and 0xFF) == 0xFF
            if (isV4Mapped) {
                return (b[12].toInt() and 0xFF) to (b[13].toInt() and 0xFF)
            }
            val isNat64 = b0 == 0x00 && b1 == 0x64 && b2 == 0xFF && b3 == 0x9B &&
                (4 until 12).all { b[it].toInt() == 0 }
            if (isNat64) {
                return (b[12].toInt() and 0xFF) to (b[13].toInt() and 0xFF)
            }
            val isV4Compat = (0 until 12).all { b[it].toInt() == 0 }
            if (isV4Compat) {
                return (b[12].toInt() and 0xFF) to (b[13].toInt() and 0xFF)
            }
            if (b0 == 0x20 && b1 == 0x02) {
                return b2 to b3
            }
        }
        return null
    }

    private fun isPublicAddress(addr: InetAddress): Boolean {
        if (addr.isAnyLocalAddress ||
            addr.isLoopbackAddress ||
            addr.isLinkLocalAddress ||
            addr.isSiteLocalAddress ||
            addr.isMulticastAddress
        ) {
            return false
        }
        fun isPublicIpv4(b0: Int, b1: Int): Boolean {
            if (b0 == 0 || b0 == 10 || b0 == 127) return false
            if (b0 == 100 && b1 in 64..127) return false // CGNAT 100.64.0.0/10
            if (b0 == 169 && b1 == 254) return false // Link-local / metadata
            if (b0 == 172 && b1 in 16..31) return false // RFC1918
            if (b0 == 192 && b1 == 168) return false // RFC1918
            if (b0 == 198 && (b1 == 18 || b1 == 19)) return false // Benchmark
            if (b0 >= 224) return false // Multicast / reserved / broadcast
            return true
        }
        val embeddedV4 = extractEmbeddedIpv4Prefix(addr)
        if (embeddedV4 != null) {
            return isPublicIpv4(embeddedV4.first, embeddedV4.second)
        }
        val b = addr.address
        if (b.size == 16) {
            val b0 = b[0].toInt() and 0xFF
            val b1 = b[1].toInt() and 0xFF
            if ((b0 and 0xFE) == 0xFC) return false // ULA fc00::/7
            if (b0 == 0xFE && (b1 and 0xC0) == 0x80) return false // fe80::/10
            if (b0 == 0xFE && (b1 and 0xC0) == 0xC0) return false // fec0::/10
            if (b0 == 0xFF) return false // ff00::/8 multicast
        }
        return true
    }

    /**
     * Recognizes standard Fake-IP DNS pools allocated by TUN VPN proxies
     * (Clash / Mihomo / Sing-box / v2ray / Surge / Shadowrocket / OpenClash):
     *  - `198.18.0.0/15` (RFC 2544, non-routable on LANs)
     *  - `fc00::/18` (Sing-box / Clash Fake-IPv6; real RFC 4193 LAN ULAs use `fd00::/8`)
     *  - `fdfe:dcba:9876::/48` (Clash / Mihomo default Fake-IPv6 pool)
     *
     * Only ever consulted for resolved DNS answers of genuine multi-label public
     * domain names (never for raw IP literals or local hostnames).
     */
    internal fun isVpnFakeIpAddress(addr: InetAddress): Boolean {
        if (addr.isAnyLocalAddress ||
            addr.isLoopbackAddress ||
            addr.isLinkLocalAddress ||
            addr.isMulticastAddress
        ) {
            return false
        }
        val embeddedV4 = extractEmbeddedIpv4Prefix(addr)
        if (embeddedV4 != null) {
            return embeddedV4.first == 198 && (embeddedV4.second == 18 || embeddedV4.second == 19)
        }
        val b = addr.address
        if (b.size == 16) {
            val b0 = b[0].toInt() and 0xFF
            val b1 = b[1].toInt() and 0xFF
            val b2 = b[2].toInt() and 0xFF
            val b3 = b[3].toInt() and 0xFF
            val b4 = b[4].toInt() and 0xFF
            val b5 = b[5].toInt() and 0xFF
            if (b0 == 0xFC && b1 == 0x00 && (b2 and 0xC0) == 0x00) return true // fc00::/18
            if (b0 == 0xFD && b1 == 0xFE && b2 == 0xDC && b3 == 0xBA && b4 == 0x98 && b5 == 0x76) {
                return true // fdfe:dcba:9876::/48
            }
        }
        return false
    }

    /**
     * Recognizes custom TUN/VPN synthetic DNS pools (`10.0.0.0/8`, `100.64.0.0/10`,
     * `172.16.0.0/12`, `198.18.0.0/15`, `fc00::/7`) ONLY when Android reports an active
     * `TRANSPORT_VPN` and the redirect target is a genuine HTTPS public domain name
     * (whose TLS certificate still authenticates the remote host).
     * Always continues blocking loopback, unspecified, link-local/metadata, multicast,
     * and home LAN `192.168.0.0/16`.
     */
    private fun isVpnRoutedTunnelPoolAddress(addr: InetAddress): Boolean {
        if (addr.isAnyLocalAddress ||
            addr.isLoopbackAddress ||
            addr.isLinkLocalAddress ||
            addr.isMulticastAddress
        ) {
            return false
        }
        val embeddedV4 = extractEmbeddedIpv4Prefix(addr)
        if (embeddedV4 != null) {
            val (b0, b1) = embeddedV4
            if (b0 == 0 || b0 == 127 || (b0 == 169 && b1 == 254) || (b0 == 192 && b1 == 168) || b0 >= 224) {
                return false
            }
            return b0 == 10 ||
                (b0 == 100 && b1 in 64..127) ||
                (b0 == 172 && b1 in 16..31) ||
                (b0 == 198 && (b1 == 18 || b1 == 19))
        }
        val b = addr.address
        if (b.size == 16) {
            val b0 = b[0].toInt() and 0xFF
            val b1 = b[1].toInt() and 0xFF
            if (b0 == 0xFE && (b1 and 0xC0) == 0x80) return false // fe80::/10
            if (b0 == 0xFE && (b1 and 0xC0) == 0xC0) return false // fec0::/10
            if (b0 == 0xFF) return false // ff00::/8
            return (b0 and 0xFE) == 0xFC // fc00::/7
        }
        return false
    }

    private fun looksLikeIpOrObfuscatedNumericHost(host: String): Boolean {
        if (host.contains(':')) return true
        val parts = host.split('.')
        if (parts.isEmpty() || parts.size > 4) return false
        return parts.all { p ->
            p.isNotEmpty() &&
                (p.all { it in '0'..'9' } ||
                    (p.length > 2 && p.startsWith("0x") && p.substring(2).all {
                        it in '0'..'9' || it in 'a'..'f'
                    }))
        }
    }

    internal fun validateRedirectTarget(prevUrl: URL, nextUrl: URL) {
        val prevProto = prevUrl.protocol.lowercase(Locale.ROOT)
        val nextProto = nextUrl.protocol.lowercase(Locale.ROOT)
        if ((nextProto != "https" && nextProto != "http") ||
            (prevProto == "https" && nextProto != "https")
        ) {
            throw FriendlyDownloadException(
                code = "invalid_redirect",
                message = strings.text(
                    "Blocked insecure redirect from the model server.",
                    "Redirection non sécurisée bloquée depuis le serveur de modèles.",
                ),
            )
        }
        var host = nextUrl.host.orEmpty().trim().lowercase(Locale.ROOT)
        if (host.startsWith("[") && host.endsWith("]")) {
            host = host.substring(1, host.length - 1)
        }
        while (host.endsWith(".")) {
            host = host.substring(0, host.length - 1)
        }
        if (host.isEmpty() ||
            host == "localhost" ||
            host.endsWith(".localhost") ||
            host == "local" ||
            host.endsWith(".local") ||
            host == "internal" ||
            host.endsWith(".internal") ||
            host == "localdomain" ||
            host.endsWith(".localdomain") ||
            host == "home.arpa" ||
            host.endsWith(".home.arpa") ||
            host == "ip6-localhost" ||
            host == "ip6-loopback" ||
            host == "metadata" ||
            host == "metadata.google.internal" ||
            host == "instance-data"
        ) {
            throw FriendlyDownloadException(
                code = "invalid_redirect",
                message = strings.text(
                    "Blocked redirect to a private or local network host.",
                    "Redirection bloquée vers un hôte réseau privé ou local.",
                ),
            )
        }

        val isIpLiteral = looksLikeIpOrObfuscatedNumericHost(host)
        // Single-label non-IPv6 hostnames (e.g. intranet, router) are never public FQDNs.
        if (!isIpLiteral && !host.contains('.')) {
            throw FriendlyDownloadException(
                code = "invalid_redirect",
                message = strings.text(
                    "Blocked redirect to a private or local network host.",
                    "Redirection bloquée vers un hôte réseau privé ou local.",
                ),
            )
        }

        if (isIpLiteral) {
            // Reject obfuscated / non-standard IPv4 notations (hex, octal, shorthand, integer).
            if (!host.contains(':')) {
                val parts = host.split('.')
                val strictIpv4 = parts.size == 4 && parts.all { p ->
                    p.isNotEmpty() && p.length <= 3 && !(p.length > 1 && p.startsWith("0")) &&
                        p.toIntOrNull()?.let { it in 0..255 } == true
                }
                if (!strictIpv4) {
                    throw FriendlyDownloadException(
                        code = "invalid_redirect",
                        message = strings.text(
                            "Blocked redirect to a private or local network host.",
                            "Redirection bloquée vers un hôte réseau privé ou local.",
                        ),
                    )
                }
            }
            // Raw IP literals NEVER qualify for VPN Fake-IP exemptions.
            val resolved = dnsResolver(host)
            if (resolved.isEmpty() || resolved.any { !isPublicAddress(it) }) {
                throw FriendlyDownloadException(
                    code = "invalid_redirect",
                    message = strings.text(
                        "Blocked redirect to a private or local network host.",
                        "Redirection bloquée vers un hôte réseau privé ou local.",
                    ),
                )
            }
            return
        }

        // Genuine multi-label public domain name (e.g. cas-bridge.xethub.hf.co).
        // When an explicit HTTP/SOCKS proxy is configured for an HTTPS redirect, the proxy
        // resolves DNS remotely and TLS still verifies the remote domain certificate.
        if (nextProto == "https" && hasProxyForUrl(nextUrl)) {
            return
        }

        val resolved = dnsResolver(host)
        val vpnHttps = nextProto == "https" && isVpnActive()
        val allAllowed = resolved.isNotEmpty() && resolved.all { addr ->
            isPublicAddress(addr) ||
                isVpnFakeIpAddress(addr) ||
                (vpnHttps && isVpnRoutedTunnelPoolAddress(addr))
        }
        if (!allAllowed) {
            throw FriendlyDownloadException(
                code = "invalid_redirect",
                message = strings.text(
                    "Blocked redirect to a private or local network host.",
                    "Redirection bloquée vers un hôte réseau privé ou local.",
                ),
            )
        }
    }

    private fun openWithRedirects(
        urlStr: String,
        method: String,
        rangeStart: Long,
        ifRange: String?,
        cancelled: AtomicBoolean,
        connectTimeoutMsOverride: Int = connectTimeoutMs,
    ): Pair<HttpURLConnection, Int> {
        var currentUrl = urlStr
        for (hop in 0 until maxRedirects) {
            checkNotCancelled(cancelled)
            val c = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                requestMethod = method
                instanceFollowRedirects = false
                connectTimeout = connectTimeoutMsOverride
                readTimeout = readTimeoutMs
                setRequestProperty("User-Agent", "Tarkh/2.0")
                if (method == "GET" && rangeStart > 0L) {
                    setRequestProperty("Range", "bytes=$rangeStart-")
                    if (!ifRange.isNullOrBlank()) {
                        setRequestProperty("If-Range", ifRange)
                    }
                }
            }
            activeConnection.set(c)
            val code = c.responseCode
            if (code in 300..399) {
                val loc = c.getHeaderField("Location")
                c.disconnect()
                activeConnection.compareAndSet(c, null)
                if (loc.isNullOrBlank()) {
                    throw FriendlyDownloadException(
                        code = "invalid_redirect",
                        message = strings.text(
                            "The model server returned an invalid redirect.",
                            "Le serveur de modèles a renvoyé une redirection invalide.",
                        ),
                    )
                }
                val prevUrl = URL(currentUrl)
                val nextUrl = URL(prevUrl, loc)
                validateRedirectTarget(prevUrl, nextUrl)
                currentUrl = nextUrl.toString()
                continue
            }
            return c to code
        }
        throw FriendlyDownloadException(
            code = "too_many_redirects",
            message = strings.text(
                "Too many redirects while contacting the model server.",
                "Trop de redirections lors de la connexion au serveur de modèles.",
            ),
        )
    }

    private fun checkNotCancelled(cancelled: AtomicBoolean) {
        if (cancelled.get()) {
            throw DownloadCancelledException(
                strings.text("Download canceled.", "Téléchargement annulé."),
            )
        }
    }

    private fun sleepInterruptible(totalMs: Long, cancelled: AtomicBoolean) {
        if (totalMs <= 0L) return
        var remaining = totalMs
        while (remaining > 0L) {
            checkNotCancelled(cancelled)
            val chunk = minOf(remaining, 100L)
            try {
                sleepMs(chunk)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                checkNotCancelled(cancelled)
                break
            }
            remaining -= chunk
        }
    }

    private fun isTransientError(t: Throwable): Boolean {
        if (t is DownloadCancelledException) return false
        if (t is FriendlyDownloadException) {
            return t.code == "http_retryable" || t.code == "network_timeout" || t.code == "network_lost"
        }
        val msg = t.message.orEmpty()
        if (msg.contains("ENOSPC", ignoreCase = true) || msg.contains("No space left", ignoreCase = true)) {
            return false
        }
        return t is SocketTimeoutException ||
            t is SocketException ||
            t is ConnectException ||
            t is UnknownHostException ||
            t is SSLException ||
            t is EOFException ||
            t is IOException
    }

    private fun httpStatusException(code: Int, safeName: String): FriendlyDownloadException {
        return when {
            code == 404 -> FriendlyDownloadException(
                code = "http_not_found",
                message = strings.text(
                    "Model file not found on server ($safeName).",
                    "Fichier modèle introuvable sur le serveur ($safeName).",
                ),
            )
            code == 401 || code == 403 -> FriendlyDownloadException(
                code = "http_forbidden",
                message = strings.text(
                    "Access denied by the model server (HTTP $code).",
                    "Accès refusé par le serveur de modèles (HTTP $code).",
                ),
            )
            code == 408 || code == 429 -> FriendlyDownloadException(
                code = "http_retryable",
                message = strings.text(
                    "The server is busy (HTTP $code). Please try again shortly.",
                    "Le serveur est occupé (HTTP $code). Réessayez dans un instant.",
                ),
            )
            code >= 500 -> FriendlyDownloadException(
                code = "http_retryable",
                message = strings.text(
                    "The model server is temporarily unavailable (HTTP $code).",
                    "Le serveur de modèles est temporairement indisponible (HTTP $code).",
                ),
            )
            else -> FriendlyDownloadException(
                code = "http_error",
                message = strings.text(
                    "Download failed with server error HTTP $code.",
                    "Le téléchargement a échoué avec l’erreur serveur HTTP $code.",
                ),
            )
        }
    }

    internal fun translateThrowable(t: Throwable): FriendlyDownloadException {
        if (t is FriendlyDownloadException) return t
        val raw = t.message.orEmpty()
        return when {
            raw.contains("ENOSPC", ignoreCase = true) ||
                raw.contains("No space left", ignoreCase = true) -> FriendlyDownloadException(
                code = "insufficient_storage",
                message = strings.text(
                    "Not enough free storage on this device.",
                    "Espace de stockage libre insuffisant sur cet appareil.",
                ),
                cause = t,
            )
            t is UnknownHostException -> FriendlyDownloadException(
                code = "no_network",
                message = strings.text(
                    "No internet connection. Check Wi-Fi or mobile data and try again.",
                    "Aucune connexion Internet. Vérifiez le Wi-Fi ou les données mobiles et réessayez.",
                ),
                cause = t,
            )
            t is SocketTimeoutException -> FriendlyDownloadException(
                code = "network_timeout",
                message = strings.text(
                    "Connection timed out while downloading. Tap Download again to resume.",
                    "Délai de connexion dépassé pendant le téléchargement. Touchez Télécharger pour reprendre.",
                ),
                cause = t,
            )
            t is SSLException -> FriendlyDownloadException(
                code = "tls_error",
                message = strings.text(
                    "Secure connection error. Check your network or device clock.",
                    "Erreur de connexion sécurisée. Vérifiez votre réseau ou l’horloge de l’appareil.",
                ),
                cause = t,
            )
            t is ConnectException || t is SocketException || t is EOFException -> FriendlyDownloadException(
                code = "network_lost",
                message = strings.text(
                    "Connection interrupted during download. Tap Download again to resume.",
                    "Connexion interrompue pendant le téléchargement. Touchez Télécharger pour reprendre.",
                ),
                cause = t,
            )
            else -> FriendlyDownloadException(
                code = "download_error",
                message = strings.text(
                    "Download failed due to a network or storage error. Please try again.",
                    "Le téléchargement a échoué suite à une erreur réseau ou de stockage. Veuillez réessayer.",
                ),
                cause = t,
            )
        }
    }

    private fun insufficientStorageMessage(requiredBytes: Long, availableBytes: Long): String {
        val needGb = String.format(Locale.US, "%.2f", requiredBytes / 1073741824.0)
        val freeGb = String.format(Locale.US, "%.2f", availableBytes / 1073741824.0)
        return strings.text(
            "Not enough storage ($needGb GB needed including safety headroom, $freeGb GB free).",
            "Espace de stockage insuffisant ($needGb Go requis avec marge de sécurité, $freeGb Go libres).",
        )
    }

    companion object {
        const val SAFETY_HEADROOM_BYTES: Long = 512L * 1024L * 1024L
        val DEFAULT_RETRY_BACKOFFS_MS: LongArray = longArrayOf(2_000L, 5_000L, 10_000L)

        internal fun defaultHasProxyForUrl(url: URL): Boolean = runCatching {
            val proxies = ProxySelector.getDefault()?.select(url.toURI()).orEmpty()
            proxies.any { it.type() != Proxy.Type.DIRECT }
        }.getOrDefault(false)

        internal fun parseContentRangeTotal(header: String?): Long {
            if (header.isNullOrBlank()) return -1L
            val slash = header.lastIndexOf('/')
            if (slash < 0 || slash + 1 >= header.length) return -1L
            return header.substring(slash + 1).trim().toLongOrNull() ?: -1L
        }

        internal fun parseContentRangeStart(header: String?): Long? {
            if (header.isNullOrBlank()) return null
            val trimmed = header.trim()
            if (!trimmed.startsWith("bytes ", ignoreCase = true)) return null
            val rangePart = trimmed.substring(6).substringBefore('/').trim()
            val dash = rangePart.indexOf('-')
            if (dash <= 0) return null
            return rangePart.substring(0, dash).trim().toLongOrNull()
        }
    }
}
