package dev.quanta.quanta_app

import android.content.Context
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.atomic.AtomicBoolean

internal enum class DownloadSource(
    val code: String,
    val displayName: String,
) {
    AUTO("auto", "Auto"),
    MODELSCOPE("modelscope", "ModelScope"),
    HF_MIRROR("hfMirror", "hf-mirror.com"),
    HUGGINGFACE("huggingface", "HuggingFace");

    companion object {
        fun fromCode(raw: String?): DownloadSource {
            val norm = raw?.trim()?.lowercase(Locale.ROOT).orEmpty()
            return when (norm) {
                "modelscope", "modelscope.cn", "ms" -> MODELSCOPE
                "hfmirror", "hf-mirror", "hf_mirror", "hf-mirror.com" -> HF_MIRROR
                "huggingface", "huggingface.co", "hf" -> HUGGINGFACE
                else -> AUTO
            }
        }

        fun displayNameForCode(raw: String?): String {
            val norm = raw?.trim()?.lowercase(Locale.ROOT).orEmpty()
            return when (norm) {
                "modelscope", "modelscope.cn" -> "ModelScope"
                "hfmirror", "hf-mirror", "hf_mirror", "hf-mirror.com" -> "hf-mirror.com"
                "huggingface", "huggingface.co" -> "HuggingFace"
                "direct" -> "Direct"
                else -> raw?.trim().orEmpty()
            }
        }
    }
}

internal data class DownloadCandidate(
    val source: DownloadSource,
    val url: String,
    val repoKey: String? = null,
    val isDirect: Boolean = false,
) {
    val sourceCode: String get() = if (isDirect) "direct" else source.code
    val displayName: String get() = if (isDirect) "Direct" else source.displayName
}

internal data class ParsedHubFileUrl(
    val owner: String,
    val repo: String,
    val revision: String,
    val filePath: String,
    val query: String? = null,
    val fromModelScope: Boolean = false,
) {
    val repoKey: String get() = "$owner/$repo"
}

internal data class FailoverConnection(
    val connection: HttpURLConnection,
    val candidate: DownloadCandidate,
    val responseCode: Int,
)

/**
 * Process-wide shared store for the user's preferred download source and UI
 * language hint so `ModelDownloadService`, `SupertonicTts`, `NeuralStt`, and
 * remote/WebUI downloads all respect the same setting without extra IPC hops.
 */
internal object DownloadSourceStore {
    private const val PREFS_NAME = "tarkh_download_prefs"
    private const val KEY_SOURCE = "download_source"
    private const val KEY_LANGUAGE = "language_code"

    @Volatile
    private var cachedSource: DownloadSource? = null

    @Volatile
    private var cachedLanguageCode: String? = null

    fun set(context: Context?, source: DownloadSource) {
        cachedSource = source
        if (context != null) {
            runCatching {
                context.applicationContext
                    .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                    .edit()
                    .putString(KEY_SOURCE, source.code)
                    .apply()
            }
        }
    }

    fun setLanguageCode(context: Context?, languageCode: String?) {
        val clean = languageCode?.trim()?.takeIf { it.isNotEmpty() } ?: return
        cachedLanguageCode = clean
        if (context != null) {
            runCatching {
                context.applicationContext
                    .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                    .edit()
                    .putString(KEY_LANGUAGE, clean)
                    .apply()
            }
        }
    }

    fun get(context: Context? = null): DownloadSource {
        cachedSource?.let { return it }
        if (context != null) {
            val loaded = runCatching {
                context.applicationContext
                    .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                    .getString(KEY_SOURCE, null)
            }.getOrNull()
            val parsed = DownloadSource.fromCode(loaded)
            cachedSource = parsed
            return parsed
        }
        return DownloadSource.AUTO
    }

    fun getLanguageCode(context: Context? = null): String? {
        cachedLanguageCode?.let { return it }
        if (context != null) {
            val loaded = runCatching {
                context.applicationContext
                    .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                    .getString(KEY_LANGUAGE, null)
            }.getOrNull()?.trim()?.takeIf { it.isNotEmpty() }
            if (loaded != null) {
                cachedLanguageCode = loaded
                return loaded
            }
        }
        return null
    }
}

/**
 * Shared download-source resolver & failover engine for all Tarkh Android
 * downloaders (LLM `.tarkh`/`.gguf`, Vision `mmproj`, `.steer`, Voice TTS,
 * and Neural STT).
 */
internal object DownloadSourceResolver {
    const val HUGGINGFACE_HOST = "huggingface.co"
    const val HF_MIRROR_HOST = "hf-mirror.com"
    const val MODELSCOPE_HOST = "www.modelscope.cn"
    const val DEFAULT_FAILOVER_CONNECT_TIMEOUT_MS = 8_000
    const val DEFAULT_FINAL_CONNECT_TIMEOUT_MS = 20_000
    const val DEFAULT_READ_TIMEOUT_MS = 35_000

    private val CHINA_TIMEZONES = setOf(
        "asia/shanghai",
        "asia/chongqing",
        "asia/harbin",
        "asia/urumqi",
        "asia/kashgar",
        "prc",
    )

    fun prefersChinaMirrors(
        languageCode: String? = null,
        locale: Locale = Locale.getDefault(),
        timeZone: TimeZone = TimeZone.getDefault(),
    ): Boolean {
        val langNorm = languageCode?.trim()?.replace('_', '-')?.lowercase(Locale.ROOT).orEmpty()
        if (langNorm == "zh" || langNorm == "zh-cn" || langNorm == "zh-hans" || langNorm == "zh-hans-cn") {
            return true
        }
        if (locale.country.equals("CN", ignoreCase = true)) {
            return true
        }
        if (timeZone.id.trim().lowercase(Locale.ROOT) in CHINA_TIMEZONES) {
            return true
        }
        return false
    }

    fun priorityOrder(
        preference: DownloadSource,
        preferChinaMirrors: Boolean = false,
    ): List<DownloadSource> = when (preference) {
        DownloadSource.AUTO -> if (preferChinaMirrors) {
            listOf(DownloadSource.HF_MIRROR, DownloadSource.MODELSCOPE, DownloadSource.HUGGINGFACE)
        } else {
            listOf(DownloadSource.HUGGINGFACE, DownloadSource.HF_MIRROR, DownloadSource.MODELSCOPE)
        }
        DownloadSource.MODELSCOPE -> listOf(
            DownloadSource.MODELSCOPE,
            DownloadSource.HF_MIRROR,
            DownloadSource.HUGGINGFACE,
        )
        DownloadSource.HF_MIRROR -> listOf(
            DownloadSource.HF_MIRROR,
            DownloadSource.MODELSCOPE,
            DownloadSource.HUGGINGFACE,
        )
        DownloadSource.HUGGINGFACE -> listOf(
            DownloadSource.HUGGINGFACE,
            DownloadSource.HF_MIRROR,
            DownloadSource.MODELSCOPE,
        )
    }

    private fun isHuggingFaceHost(host: String): Boolean {
        val h = host.lowercase(Locale.ROOT)
        return h == "huggingface.co" || h == "www.huggingface.co"
    }

    private fun isHfMirrorHost(host: String): Boolean {
        val h = host.lowercase(Locale.ROOT)
        return h == "hf-mirror.com" || h == "www.hf-mirror.com"
    }

    private fun isModelScopeHost(host: String): Boolean {
        val h = host.lowercase(Locale.ROOT)
        return h == "modelscope.cn" || h == "www.modelscope.cn"
    }

    fun parseHubFileUrl(rawUrl: String): ParsedHubFileUrl? {
        val trimmed = rawUrl.trim()
        if (trimmed.isEmpty()) return null
        val uri = runCatching { URI(trimmed) }.getOrNull() ?: return null
        val scheme = uri.scheme?.lowercase(Locale.ROOT).orEmpty()
        if (scheme != "https" && scheme != "http") return null
        val host = uri.host?.lowercase(Locale.ROOT).orEmpty()
        val rawPath = uri.rawPath.orEmpty()
        val segs = rawPath.split('/').filter { it.isNotEmpty() }
        val query = uri.rawQuery?.takeIf { it.isNotEmpty() }

        if (isHuggingFaceHost(host) || isHfMirrorHost(host)) {
            if (segs.size >= 5 && segs[2] == "resolve") {
                return ParsedHubFileUrl(
                    owner = segs[0],
                    repo = segs[1],
                    revision = segs[3],
                    filePath = segs.subList(4, segs.size).joinToString("/"),
                    query = query,
                    fromModelScope = false,
                )
            }
            return null
        }

        if (isModelScopeHost(host)) {
            if (segs.size >= 6 && segs[0] == "models" && segs[3] == "resolve") {
                return ParsedHubFileUrl(
                    owner = segs[1],
                    repo = segs[2],
                    revision = segs[4],
                    filePath = segs.subList(5, segs.size).joinToString("/"),
                    query = query,
                    fromModelScope = true,
                )
            }
            return null
        }

        return null
    }

    fun buildHubFileUrl(parsed: ParsedHubFileUrl, concreteSource: DownloadSource): String {
        val suffix = if (!parsed.query.isNullOrEmpty()) "?${parsed.query}" else ""
        return when (concreteSource) {
            DownloadSource.MODELSCOPE -> {
                val msRev = if (parsed.revision == "main") "master" else parsed.revision
                "https://$MODELSCOPE_HOST/models/${parsed.owner}/${parsed.repo}/resolve/$msRev/${parsed.filePath}$suffix"
            }
            DownloadSource.HF_MIRROR -> {
                val hfRev = if (parsed.fromModelScope && parsed.revision == "master") "main" else parsed.revision
                "https://$HF_MIRROR_HOST/${parsed.owner}/${parsed.repo}/resolve/$hfRev/${parsed.filePath}$suffix"
            }
            DownloadSource.HUGGINGFACE, DownloadSource.AUTO -> {
                val hfRev = if (parsed.fromModelScope && parsed.revision == "master") "main" else parsed.revision
                "https://$HUGGINGFACE_HOST/${parsed.owner}/${parsed.repo}/resolve/$hfRev/${parsed.filePath}$suffix"
            }
        }
    }

    fun resolveCandidates(
        rawUrl: String,
        preference: DownloadSource = DownloadSource.AUTO,
        preferChinaMirrors: Boolean = false,
    ): List<DownloadCandidate> {
        val trimmed = rawUrl.trim()
        if (trimmed.isEmpty()) return emptyList()
        val parsed = parseHubFileUrl(trimmed)
            ?: return listOf(
                DownloadCandidate(
                    source = DownloadSource.HUGGINGFACE,
                    url = trimmed,
                    repoKey = null,
                    isDirect = true,
                ),
            )
        val order = priorityOrder(preference, preferChinaMirrors)
        val seen = LinkedHashSet<String>()
        val out = ArrayList<DownloadCandidate>(order.size)
        for (src in order) {
            val url = buildHubFileUrl(parsed, src)
            if (seen.add(url)) {
                out.add(
                    DownloadCandidate(
                        source = src,
                        url = url,
                        repoKey = parsed.repoKey,
                        isDirect = false,
                    ),
                )
            }
        }
        return out
    }

    /**
     * Orders [candidates] so a previously successful source in the current
     * download session is tried first and any `(source, repoKey)` pair that
     * already returned 404 is deprioritized/skipped when alternatives remain.
     */
    fun prioritizeWithSessionHints(
        candidates: List<DownloadCandidate>,
        preferredSource: DownloadSource?,
        deadRepoSources: Set<Pair<DownloadSource, String>>,
    ): List<DownloadCandidate> {
        if (candidates.size <= 1) return candidates
        val filtered = candidates.filter { cand ->
            cand.repoKey == null || (cand.source to cand.repoKey) !in deadRepoSources
        }
        val activeList = if (filtered.isNotEmpty()) filtered else candidates
        if (preferredSource == null) return activeList
        val promoted = activeList.filter { it.source == preferredSource }
        if (promoted.isEmpty()) return activeList
        val rest = activeList.filter { it.source != preferredSource }
        return promoted + rest
    }

    /**
     * Opens a redirected HTTP/HTTPS GET connection across ordered mirror
     * candidates with automatic failover on HTTP non-2xx (including 404 on
     * unmirrored ModelScope repos) or network/timeout failures.
     *
     * Used by Voice packs (`SupertonicTts`, `NeuralStt`) so they share the exact
     * same mirror selection, fast failover timeout, and active-source reporting
     * as `ResumableDownloader`.
     */
    fun openWithFailover(
        rawUrl: String,
        preference: DownloadSource = DownloadSource.AUTO,
        preferChinaMirrors: Boolean = false,
        preferredSource: DownloadSource? = null,
        deadRepoSources: MutableSet<Pair<DownloadSource, String>> = mutableSetOf(),
        cancelled: AtomicBoolean = AtomicBoolean(false),
        userAgent: String = "Tarkh-Android/2.5",
        failoverConnectTimeoutMs: Int = DEFAULT_FAILOVER_CONNECT_TIMEOUT_MS,
        finalConnectTimeoutMs: Int = DEFAULT_FINAL_CONNECT_TIMEOUT_MS,
        readTimeoutMs: Int = DEFAULT_READ_TIMEOUT_MS,
        maxRedirects: Int = 8,
        onTryingSource: ((DownloadCandidate) -> Unit)? = null,
        candidateResolver: ((String) -> List<DownloadCandidate>)? = null,
    ): FailoverConnection {
        val baseCandidates = candidateResolver?.invoke(rawUrl)
            ?: resolveCandidates(rawUrl, preference, preferChinaMirrors)
        val ordered = prioritizeWithSessionHints(baseCandidates, preferredSource, deadRepoSources)
        if (ordered.isEmpty()) {
            throw IOException("Empty download URL")
        }

        var lastError: Throwable? = null
        for ((idx, candidate) in ordered.withIndex()) {
            if (cancelled.get()) {
                throw InterruptedException("cancelled")
            }
            val hasMoreFallbacks = idx < ordered.lastIndex
            val connTimeout = if (hasMoreFallbacks) failoverConnectTimeoutMs else finalConnectTimeoutMs
            onTryingSource?.invoke(candidate)
            try {
                val (conn, code) = openRedirectedGet(
                    startUrl = candidate.url,
                    userAgent = userAgent,
                    connectTimeoutMs = connTimeout,
                    readTimeoutMs = readTimeoutMs,
                    maxRedirects = maxRedirects,
                    cancelled = cancelled,
                )
                if (code in 200..299) {
                    return FailoverConnection(
                        connection = conn,
                        candidate = candidate,
                        responseCode = code,
                    )
                }
                conn.disconnect()
                if (code == 404 && candidate.repoKey != null) {
                    deadRepoSources.add(candidate.source to candidate.repoKey)
                }
                lastError = IOException("HTTP $code from ${candidate.displayName}")
            } catch (e: InterruptedException) {
                throw e
            } catch (t: Throwable) {
                if (cancelled.get()) {
                    throw InterruptedException("cancelled")
                }
                lastError = t
            }
        }
        throw lastError ?: IOException("All download sources failed")
    }

    private fun openRedirectedGet(
        startUrl: String,
        userAgent: String,
        connectTimeoutMs: Int,
        readTimeoutMs: Int,
        maxRedirects: Int,
        cancelled: AtomicBoolean,
    ): Pair<HttpURLConnection, Int> {
        var current = startUrl
        for (hop in 0 until maxRedirects) {
            if (cancelled.get()) throw InterruptedException("cancelled")
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                instanceFollowRedirects = false
                connectTimeout = connectTimeoutMs
                readTimeout = readTimeoutMs
                setRequestProperty("User-Agent", userAgent)
            }
            val code = conn.responseCode
            if (code in 301..308) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) {
                    throw IOException("Redirect without Location")
                }
                val prevUrl = URL(current)
                val nextUrl = URL(prevUrl, loc)
                val prevProto = prevUrl.protocol.lowercase(Locale.ROOT)
                val nextProto = nextUrl.protocol.lowercase(Locale.ROOT)
                if ((nextProto != "https" && nextProto != "http") ||
                    (prevProto == "https" && nextProto != "https")
                ) {
                    throw IOException("Blocked insecure redirect")
                }
                current = nextUrl.toString()
                continue
            }
            return conn to code
        }
        throw IOException("Too many redirects")
    }
}
