package dev.quanta.quanta_app

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.core.content.FileProvider
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

internal class AppUpdateInstaller(
    private val context: Context,
    private val strings: NativeStrings,
) {
    private data class UpdateState(
        val phase: String = "idle",
        val downloadedBytes: Long = 0L,
        val totalBytes: Long = 0L,
        val fraction: Double = 0.0,
        val fileName: String = "",
        val sha256: String? = null,
        val verified: Boolean = false,
        val message: String? = null,
    ) {
        fun toMap(): Map<String, Any?> = mapOf(
            "phase" to phase,
            "status" to phase,
            "downloadedBytes" to downloadedBytes,
            "totalBytes" to totalBytes,
            "fraction" to fraction,
            "fileName" to fileName,
            "sha256" to sha256,
            "verified" to verified,
            "message" to message,
        )
    }

    private data class CachedDownloadRecord(
        val apkUrl: String,
        val fileName: String,
        val sizeBytes: Long,
        val sha256: String,
    )

    private val running = AtomicBoolean(false)
    private val cancelled = AtomicBoolean(false)
    @Volatile private var currentState = UpdateState()
    @Volatile private var lastDownloaded: CachedDownloadRecord? = null

    fun getAppVersion(): Map<String, Any> {
        return runCatching {
            val info = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                context.packageManager.getPackageInfo(
                    context.packageName,
                    PackageManager.PackageInfoFlags.of(0),
                )
            } else {
                @Suppress("DEPRECATION")
                context.packageManager.getPackageInfo(context.packageName, 0)
            }
            val versionName = info.versionName?.trim().orEmpty().ifEmpty { "2.2.2" }
            val versionCode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                info.longVersionCode
            } else {
                @Suppress("DEPRECATION")
                info.versionCode.toLong()
            }
            mapOf(
                "versionName" to versionName,
                "versionCode" to versionCode,
            )
        }.getOrDefault(
            mapOf(
                "versionName" to "2.2.2",
                "versionCode" to 20202L,
            ),
        )
    }

    fun getDownloadState(): Map<String, Any?> = currentState.toMap()

    fun cancelDownload(): Boolean {
        if (!running.get()) return false
        cancelled.set(true)
        return true
    }

    fun downloadAndInstallUpdate(
        apkUrl: String,
        fileName: String?,
        expectedSha256: String?,
        onProgress: (Map<String, Any?>) -> Unit = {},
    ): Map<String, Any?> {
        val trimmedUrl = apkUrl.trim()
        if (!isAllowedInitialReleaseUrl(trimmedUrl)) {
            return publishError(
                fileName = sanitizeApkFileName(fileName),
                message = strings.text(
                    "Refused untrusted update URL. Only official GitHub releases are allowed.",
                    "URL de mise à jour refusée. Seules les releases GitHub officielles sont autorisées.",
                ),
                onProgress = onProgress,
            )
        }

        val normalizedExpected: String? = if (!expectedSha256.isNullOrBlank()) {
            val parsed = normalizeSha256(expectedSha256)
            if (parsed == null) {
                return publishError(
                    fileName = sanitizeApkFileName(fileName),
                    message = strings.text(
                        "Invalid SHA-256 checksum format.",
                        "Format de somme SHA-256 invalide.",
                    ),
                    onProgress = onProgress,
                )
            }
            parsed
        } else {
            null
        }

        if (!running.compareAndSet(false, true)) {
            return currentState.toMap()
        }
        cancelled.set(false)

        val safeName = sanitizeApkFileName(fileName)
        val updatesDir = File(context.cacheDir, "updates").apply { mkdirs() }
        val targetFile = File(updatesDir, safeName)
        val tempFile = File(updatesDir, "$safeName.part")

        try {
            // Reuse an already downloaded and verified APK in cacheDir/updates/ (for example,
            // right after returning from Android's "Install unknown apps" permission screen).
            if (targetFile.isFile && targetFile.length() > 0L) {
                if (normalizedExpected != null && verifyFileSha256(targetFile, normalizedExpected)) {
                    return launchInstaller(
                        apkFile = targetFile,
                        sha256 = normalizedExpected,
                        verified = true,
                        onProgress = onProgress,
                    )
                }
                val prev = lastDownloaded
                if (normalizedExpected == null &&
                    prev != null &&
                    prev.apkUrl == trimmedUrl &&
                    prev.fileName == safeName &&
                    prev.sizeBytes == targetFile.length()
                ) {
                    return launchInstaller(
                        apkFile = targetFile,
                        sha256 = prev.sha256,
                        verified = false,
                        onProgress = onProgress,
                    )
                }
                runCatching { targetFile.delete() }
            }

            // Clean stale cached update files while preserving the active filename.
            updatesDir.listFiles()?.forEach { child ->
                if (child.name != safeName && child.name != "$safeName.part") {
                    runCatching { child.delete() }
                }
            }
            if (tempFile.exists()) runCatching { tempFile.delete() }

            val versionName = (getAppVersion()["versionName"] as? String) ?: "2.2.2"
            val userAgent = "Tarkh-Mobile/$versionName"

            publishState(
                UpdateState(
                    phase = "downloading",
                    downloadedBytes = 0L,
                    totalBytes = 0L,
                    fraction = 0.0,
                    fileName = safeName,
                ),
                onProgress,
            )

            val connection = openValidatedConnection(trimmedUrl, userAgent)
            try {
                val totalBytes = connection.contentLengthLong.coerceAtLeast(0L)
                val digest = MessageDigest.getInstance("SHA-256")
                var downloaded = 0L
                var lastEmitMs = 0L
                var lastEmitPct = -1

                connection.inputStream.use { input ->
                    FileOutputStream(tempFile).use { output ->
                        val buffer = ByteArray(64 * 1024)
                        while (true) {
                            if (cancelled.get()) {
                                throw UpdateCancelledException()
                            }
                            val read = input.read(buffer)
                            if (read < 0) break
                            if (read == 0) continue
                            output.write(buffer, 0, read)
                            digest.update(buffer, 0, read)
                            downloaded += read.toLong()

                            val nowMs = System.currentTimeMillis()
                            val fraction = if (totalBytes > 0L) {
                                (downloaded.toDouble() / totalBytes.toDouble()).coerceIn(0.0, 1.0)
                            } else {
                                0.0
                            }
                            val pct = (fraction * 100.0).toInt()
                            if (nowMs - lastEmitMs >= 120L || pct != lastEmitPct) {
                                lastEmitMs = nowMs
                                lastEmitPct = pct
                                publishState(
                                    UpdateState(
                                        phase = "downloading",
                                        downloadedBytes = downloaded,
                                        totalBytes = totalBytes,
                                        fraction = fraction,
                                        fileName = safeName,
                                    ),
                                    onProgress,
                                )
                            }
                        }
                        output.flush()
                    }
                }

                if (downloaded <= 0L || (totalBytes > 0L && downloaded != totalBytes)) {
                    runCatching { tempFile.delete() }
                    return publishError(
                        fileName = safeName,
                        message = strings.text(
                            "Incomplete APK download. Please retry.",
                            "Téléchargement APK incomplet. Veuillez réessayer.",
                        ),
                        onProgress = onProgress,
                    )
                }

                publishState(
                    UpdateState(
                        phase = "verifying",
                        downloadedBytes = downloaded,
                        totalBytes = if (totalBytes > 0L) totalBytes else downloaded,
                        fraction = 1.0,
                        fileName = safeName,
                    ),
                    onProgress,
                )

                val actualSha256 = digest.digest().toHexString()
                if (normalizedExpected != null && !sha256Equals(actualSha256, normalizedExpected)) {
                    runCatching { tempFile.delete() }
                    runCatching { targetFile.delete() }
                    return publishError(
                        fileName = safeName,
                        message = strings.text(
                            "SHA-256 verification failed. The downloaded APK was deleted for your safety.",
                            "Vérification SHA-256 échouée. L'APK téléchargé a été supprimé par sécurité.",
                        ),
                        onProgress = onProgress,
                    )
                }

                if (!tempFile.renameTo(targetFile)) {
                    tempFile.copyTo(targetFile, overwrite = true)
                    runCatching { tempFile.delete() }
                }

                lastDownloaded = CachedDownloadRecord(
                    apkUrl = trimmedUrl,
                    fileName = safeName,
                    sizeBytes = targetFile.length(),
                    sha256 = actualSha256,
                )

                return launchInstaller(
                    apkFile = targetFile,
                    sha256 = actualSha256,
                    verified = normalizedExpected != null,
                    onProgress = onProgress,
                )
            } finally {
                connection.disconnect()
            }
        } catch (_: UpdateCancelledException) {
            runCatching { tempFile.delete() }
            val canceledState = UpdateState(
                phase = "idle",
                fileName = safeName,
                message = strings.text("Update download canceled.", "Téléchargement annulé."),
            )
            publishState(canceledState, onProgress)
            return canceledState.toMap()
        } catch (err: Exception) {
            runCatching { tempFile.delete() }
            return publishError(
                fileName = safeName,
                message = err.message?.takeIf { it.isNotBlank() }
                    ?: strings.text("APK download failed.", "Échec du téléchargement de l'APK."),
                onProgress = onProgress,
            )
        } finally {
            running.set(false)
        }
    }

    private fun openValidatedConnection(initialUrl: String, userAgent: String): HttpURLConnection {
        var currentUrl = initialUrl
        var redirects = 0
        while (redirects <= MAX_REDIRECTS) {
            val allowed = if (redirects == 0) {
                isAllowedInitialReleaseUrl(currentUrl)
            } else {
                isAllowedRedirectUrl(currentUrl)
            }
            if (!allowed) {
                throw SecurityException(
                    strings.text(
                        "Blocked redirect to untrusted update host.",
                        "Redirection bloquée vers un hôte non fiable.",
                    ),
                )
            }

            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = READ_TIMEOUT_MS
                requestMethod = "GET"
                setRequestProperty("User-Agent", userAgent)
                setRequestProperty("Accept", "application/vnd.android.package-archive, application/octet-stream, */*")
            }

            val code = conn.responseCode
            if (code == HttpURLConnection.HTTP_MOVED_PERM ||
                code == HttpURLConnection.HTTP_MOVED_TEMP ||
                code == HttpURLConnection.HTTP_SEE_OTHER ||
                code == 307 ||
                code == 308
            ) {
                val location = conn.getHeaderField("Location")?.trim().orEmpty()
                conn.disconnect()
                if (location.isEmpty()) {
                    throw IOException("Empty redirect location")
                }
                currentUrl = URI(currentUrl).resolve(location).toString()
                redirects++
                continue
            }

            if (code != HttpURLConnection.HTTP_OK) {
                conn.disconnect()
                throw IOException("HTTP $code")
            }
            return conn
        }
        throw IOException("Too many redirects while downloading APK")
    }

    private fun launchInstaller(
        apkFile: File,
        sha256: String,
        verified: Boolean,
        onProgress: (Map<String, Any?>) -> Unit,
    ): Map<String, Any?> {
        val fileLen = apkFile.length()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O &&
            !context.packageManager.canRequestPackageInstalls()
        ) {
            val permIntent = Intent(
                Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                Uri.parse("package:${context.packageName}"),
            ).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            runCatching { context.startActivity(permIntent) }
            val state = UpdateState(
                phase = "permissionRequired",
                downloadedBytes = fileLen,
                totalBytes = fileLen,
                fraction = 1.0,
                fileName = apkFile.name,
                sha256 = sha256,
                verified = verified,
                message = strings.text(
                    "Allow app installs from Tarkh in Android settings, then tap Install again. The verified APK is already saved.",
                    "Autorisez l'installation d'apps depuis Tarkh dans les réglages Android, puis touchez Installer à nouveau. L'APK vérifié est déjà enregistré.",
                ),
            )
            publishState(state, onProgress)
            return state.toMap()
        }

        val apkUri = FileProvider.getUriForFile(
            context,
            "${context.packageName}.exports",
            apkFile,
        )
        val installIntent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(apkUri, "application/vnd.android.package-archive")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(installIntent)

        val state = UpdateState(
            phase = "installing",
            downloadedBytes = fileLen,
            totalBytes = fileLen,
            fraction = 1.0,
            fileName = apkFile.name,
            sha256 = sha256,
            verified = verified,
            message = strings.text(
                "Android installer opened.",
                "Installateur Android ouvert.",
            ),
        )
        publishState(state, onProgress)
        return state.toMap()
    }

    private fun publishState(
        state: UpdateState,
        onProgress: (Map<String, Any?>) -> Unit,
    ) {
        currentState = state
        onProgress(state.toMap())
    }

    private fun publishError(
        fileName: String,
        message: String,
        onProgress: (Map<String, Any?>) -> Unit,
    ): Map<String, Any?> {
        val errState = UpdateState(
            phase = "error",
            fileName = fileName,
            message = message,
        )
        publishState(errState, onProgress)
        return errState.toMap()
    }

    private class UpdateCancelledException : RuntimeException("Update download cancelled")

    companion object {
        private const val CONNECT_TIMEOUT_MS = 15_000
        private const val READ_TIMEOUT_MS = 30_000
        private const val MAX_REDIRECTS = 5
        private const val DEFAULT_APK_NAME = "Tarkh-update.apk"
        private const val MAX_FILE_NAME_LEN = 96

        private val ALLOWED_CDN_HOSTS = setOf(
            "objects.githubusercontent.com",
            "release-assets.githubusercontent.com",
        )

        private val SHA256_REGEX = Regex("^[0-9a-f]{64}$")

        /**
         * Validates that an initial APK download URL strictly targets an HTTPS release
         * path under `https://github.com/RubenTorney/tarkh/`.
         */
        internal fun isAllowedInitialReleaseUrl(rawUrl: String): Boolean {
            val uri = parseStrictHttpsUri(rawUrl) ?: return false
            val host = uri.host?.lowercase(Locale.US) ?: return false
            if (host != "github.com") return false
            val path = uri.rawPath.orEmpty()
            if (path.contains("..") || path.contains("%2e", ignoreCase = true)) return false
            return path.lowercase(Locale.US).startsWith("/rubentorney/tarkh/")
        }

        /**
         * Validates a GitHub release redirect target: either `https://github.com/RubenTorney/tarkh/`
         * or official GitHub asset CDN hosts (`objects.githubusercontent.com`,
         * `release-assets.githubusercontent.com`).
         */
        internal fun isAllowedRedirectUrl(rawUrl: String): Boolean {
            if (isAllowedInitialReleaseUrl(rawUrl)) return true
            val uri = parseStrictHttpsUri(rawUrl) ?: return false
            val host = uri.host?.lowercase(Locale.US) ?: return false
            if (host !in ALLOWED_CDN_HOSTS) return false
            val path = uri.rawPath.orEmpty()
            if (path.isEmpty() || path.contains("..") || path.contains("%2e", ignoreCase = true)) {
                return false
            }
            return true
        }

        /**
         * General allowlist helper matching official release URLs and GitHub CDN hosts.
         */
        internal fun isAllowedDownloadUrl(rawUrl: String): Boolean = isAllowedRedirectUrl(rawUrl)

        private fun parseStrictHttpsUri(rawUrl: String): URI? {
            val trimmed = rawUrl.trim()
            if (trimmed.isEmpty()) return null
            if (trimmed.contains('\\')) return null
            for (ch in trimmed) {
                if (ch.code <= 0x20 || ch.code == 0x7F) return null
            }
            val uri = runCatching { URI(trimmed) }.getOrNull() ?: return null
            if (!uri.scheme.equals("https", ignoreCase = true)) return null
            if (uri.userInfo != null) return null
            if (uri.port != -1 && uri.port != 443) return null
            if (uri.host.isNullOrBlank()) return null
            return uri
        }

        /**
         * Sanitizes an untrusted APK asset filename into a flat, traversal-free `.apk` basename.
         */
        internal fun sanitizeApkFileName(rawName: String?): String {
            val raw = rawName?.trim().orEmpty()
            if (raw.isEmpty()) return DEFAULT_APK_NAME
            val normalizedSlashes = raw.replace('\\', '/')
            val base = normalizedSlashes.substringAfterLast('/')
            val hadExt = base.lowercase(Locale.US).endsWith(".apk")
            val rawStem = if (hadExt) base.dropLast(4) else base
            val cleanedStem = rawStem
                .replace(Regex("[^A-Za-z0-9._-]"), "_")
                .replace(Regex("_+"), "_")
                .replace(Regex("\\.{2,}"), ".")
                .trim('.', '_')
            if (cleanedStem.isEmpty()) {
                return DEFAULT_APK_NAME
            }
            val withExt = "$cleanedStem.apk"
            return if (withExt.length <= MAX_FILE_NAME_LEN) {
                withExt
            } else {
                val stemMax = MAX_FILE_NAME_LEN - 4
                "${cleanedStem.substring(0, stemMax).trimEnd('.', '_')}.apk"
            }
        }

        /**
         * Normalizes a SHA-256 hex string (stripping optional `sha256:` prefix) and validates 64 hex chars.
         */
        internal fun normalizeSha256(raw: String?): String? {
            if (raw == null) return null
            var cleaned = raw.trim().lowercase(Locale.US)
            if (cleaned.startsWith("sha256:")) {
                cleaned = cleaned.substring(7).trim()
            }
            return if (SHA256_REGEX.matches(cleaned)) cleaned else null
        }

        /**
         * Computes the lowercase 64-char hex SHA-256 digest of [file].
         */
        internal fun computeFileSha256(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { input ->
                val buffer = ByteArray(64 * 1024)
                while (true) {
                    val read = input.read(buffer)
                    if (read < 0) break
                    if (read > 0) digest.update(buffer, 0, read)
                }
            }
            return digest.digest().toHexString()
        }

        /**
         * Verifies [file] against [expectedSha256] using constant-time digest equality.
         */
        internal fun verifyFileSha256(file: File, expectedSha256: String): Boolean {
            if (!file.isFile) return false
            val expected = normalizeSha256(expectedSha256) ?: return false
            val actual = runCatching { computeFileSha256(file) }.getOrNull() ?: return false
            return sha256Equals(actual, expected)
        }

        internal fun sha256Equals(a: String, b: String): Boolean {
            val normA = normalizeSha256(a) ?: return false
            val normB = normalizeSha256(b) ?: return false
            return MessageDigest.isEqual(
                normA.toByteArray(Charsets.US_ASCII),
                normB.toByteArray(Charsets.US_ASCII),
            )
        }

        private fun ByteArray.toHexString(): String {
            val hexChars = "0123456789abcdef"
            val sb = StringBuilder(size * 2)
            for (b in this) {
                val v = b.toInt() and 0xFF
                sb.append(hexChars[v ushr 4])
                sb.append(hexChars[v and 0x0F])
            }
            return sb.toString()
        }
    }
}
