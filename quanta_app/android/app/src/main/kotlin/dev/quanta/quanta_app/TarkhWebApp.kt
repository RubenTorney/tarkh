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
            "\"display\":\"standalone\",\"background_color\":\"#09090b\",\"theme_color\":\"#09090b\"," +
            "\"icons\":[" +
            "{\"src\":\"/favicon.svg?v=132\",\"sizes\":\"any\",\"type\":\"image/svg+xml\",\"purpose\":\"any\"}," +
            "{\"src\":\"/favicon.png?v=132\",\"sizes\":\"64x64\",\"type\":\"image/png\",\"purpose\":\"any maskable\"}" +
            "]}"

    // Official Swiss-Monochrome Tarkh mark (obsidian chamfered-T with subtle architectural grid + corner dot)
    const val FAVICON_SVG =
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 64 64\">" +
            "<defs><clipPath id=\"r\"><rect width=\"64\" height=\"64\" rx=\"14\"/></clipPath></defs>" +
            "<g clip-path=\"url(#r)\">" +
            "<rect width=\"64\" height=\"64\" fill=\"#0E0E11\"/>" +
            "<path d=\"M16 0V64M32 0V64M48 0V64M0 16H64M0 32H64M0 48H64\" stroke=\"#1C1C22\" stroke-width=\"1\"/>" +
            "<polygon points=\"17,16 47,16 48.5,17.5 48.5,22.5 47,24 36.2,24 36.2,47.5 34.7,49 29.3,49 27.8,47.5 27.8,24 17,24 15.5,22.5 15.5,17.5\" fill=\"#FAFAFA\"/>" +
            "<polygon points=\"32,20.5 48.5,19.5 48.5,22.5 47,24 36.2,24 36.2,47.5 34.7,49 32,49\" fill=\"#D8D8E0\"/>" +
            "<circle cx=\"51\" cy=\"51\" r=\"1.7\" fill=\"#808088\"/>" +
            "</g></svg>"

    @Volatile private var cachedHtml: ByteArray? = null
    @Volatile private var cachedFaviconPng: ByteArray? = null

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

    fun faviconSvgBytes(): ByteArray = FAVICON_SVG.toByteArray(Charsets.UTF_8)

    fun faviconPngBytes(context: Context): ByteArray {
        cachedFaviconPng?.let { return it }
        val bytes = runCatching {
            context.assets.open("tarkh_favicon.png").use { it.readBytes() }
        }.getOrElse {
            faviconSvgBytes()
        }
        cachedFaviconPng = bytes
        return bytes
    }
}
