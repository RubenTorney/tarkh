package dev.quanta.quanta_app

import android.content.Context

/**
 * Zero-install Swiss-Monochrome Tarkh Web Chat PWA served directly by [RemoteBridge]
 * on `GET /` (Wi-Fi LAN / Personal Hotspot only; `/v1/` API calls remain strictly
 * protected by `quanta_core` Bearer API-key authentication).
 *
 * Lets any iPad (iPadOS), iPhone (iOS), Android tablet, or laptop open
 * `http://<phone-ip>:<port>/` in Safari/Chrome and use "Add to Home Screen"
 * with zero App Store / Xcode / APK installation required.
 */
internal object TarkhWebApp {
    const val MANIFEST_JSON =
        "{\"name\":\"Tarkh\",\"short_name\":\"Tarkh\",\"start_url\":\"/\"," +
            "\"display\":\"standalone\",\"background_color\":\"#09090b\",\"theme_color\":\"#09090b\"}"

    @Volatile private var cachedHtml: ByteArray? = null

    fun indexHtmlBytes(context: Context): ByteArray {
        cachedHtml?.let { return it }
        val bytes = runCatching {
            context.assets.open("tarkh_web_app.html").use { it.readBytes() }
        }.getOrElse {
            "<!doctype html><html><body>Tarkh Compute Server active on /v1</body></html>".toByteArray(Charsets.UTF_8)
        }
        cachedHtml = bytes
        return bytes
    }
}
