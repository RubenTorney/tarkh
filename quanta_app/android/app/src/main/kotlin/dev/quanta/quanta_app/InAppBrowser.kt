package dev.quanta.quanta_app

import android.annotation.SuppressLint
import android.app.Activity
import android.app.Dialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.Window
import android.view.WindowManager
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast

/**
 * Lightweight, zero-dependency Swiss-monochrome In-App WebView Sheet for Tarkh.
 *
 * - Keeps MainActivity in the foreground (avoids Chrome Custom Tabs backgrounding quanta_core).
 * - Ergonomic top Close button + bottom thumb bar (Back / Forward / Copy / External / Close).
 * - Strict http/https scheme allowlist; tears down WebView cleanly on dismiss to reclaim RAM.
 */
internal class InAppBrowser(
    private val activity: Activity,
    private val strings: NativeStrings,
) {
    private var activeDialog: Dialog? = null
    private var activeWebView: WebView? = null

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            v.toFloat(),
            activity.resources.displayMetrics,
        ).toInt()

    private fun isAllowedWebUrl(raw: String?): Boolean {
        if (raw.isNullOrBlank()) return false
        val uri = runCatching { Uri.parse(raw.trim()) }.getOrNull() ?: return false
        val scheme = uri.scheme?.lowercase() ?: return false
        return (scheme == "http" || scheme == "https") && !uri.host.isNullOrBlank()
    }

    private fun formatHostLabel(url: String): String {
        val uri = runCatching { Uri.parse(url) }.getOrNull() ?: return url
        val host = (uri.host ?: url).removePrefix("www.")
        val prefix = if (uri.scheme.equals("https", ignoreCase = true)) "\uD83D\uDD12 " else ""
        return "$prefix$host"
    }

    private fun roundedBg(fillColor: Int, radiusDp: Int, strokeColor: Int = Color.TRANSPARENT, strokeDp: Int = 0): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            setColor(fillColor)
            cornerRadius = dp(radiusDp).toFloat()
            if (strokeDp > 0) setStroke(dp(strokeDp), strokeColor)
        }

    private fun topRoundedBg(fillColor: Int, radiusDp: Int): GradientDrawable {
        val r = dp(radiusDp).toFloat()
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            setColor(fillColor)
            cornerRadii = floatArrayOf(r, r, r, r, 0f, 0f, 0f, 0f)
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    fun open(url: String, title: String? = null, dark: Boolean = false): Boolean {
        val cleanUrl = url.trim()
        if (!isAllowedWebUrl(cleanUrl)) return false
        if (activity.isFinishing || activity.isDestroyed) return false

        dismiss()

        val surface = if (dark) Color.parseColor("#111214") else Color.parseColor("#FFFFFF")
        val surfaceAlt = if (dark) Color.parseColor("#1B1D21") else Color.parseColor("#F3F4F6")
        val ink = if (dark) Color.parseColor("#F4F5F7") else Color.parseColor("#111214")
        val muted = if (dark) Color.parseColor("#9CA3AF") else Color.parseColor("#525866")
        val border = if (dark) Color.parseColor("#2A2D34") else Color.parseColor("#E4E7EC")
        val accent = if (dark) Color.parseColor("#F4F5F7") else Color.parseColor("#111214")
        val accentInk = if (dark) Color.parseColor("#111214") else Color.parseColor("#FFFFFF")

        var currentUrl = cleanUrl
        var isLoading = true

        val dialog = Dialog(activity, android.R.style.Theme_Translucent_NoTitleBar)
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE)
        dialog.setCancelable(true)
        dialog.setCanceledOnTouchOutside(true)

        val displayHeight = activity.resources.displayMetrics.heightPixels
        val sheetHeight = (displayHeight * 0.93f).toInt().coerceAtLeast(dp(360))

        // Outer dim backdrop: tapping top scrim dismisses ergonomically.
        val backdrop = FrameLayout(activity).apply {
            setBackgroundColor(Color.parseColor("#8C000000"))
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
            setOnClickListener { dialog.dismiss() }
        }

        val sheet = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            background = topRoundedBg(surface, 20)
            clipToOutline = true
            isClickable = true
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                sheetHeight,
                Gravity.BOTTOM,
            )
        }

        // Subtle drag-handle pill (tapping top grabber also dismisses cleanly)
        val handleWrap = FrameLayout(activity).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(18),
            )
            setOnClickListener { dialog.dismiss() }
        }
        val handlePill = View(activity).apply {
            background = roundedBg(border, 99)
            layoutParams = FrameLayout.LayoutParams(dp(40), dp(4), Gravity.CENTER)
        }
        handleWrap.addView(handlePill)

        // Header bar: [Close X] [Title / Host pill] [Reload]
        val header = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), dp(2), dp(8), dp(8))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        fun makeIconButton(symbol: String, desc: String, textSizeSp: Float = 18f, onClick: () -> Unit): TextView =
            TextView(activity).apply {
                text = symbol
                contentDescription = desc
                setTextColor(ink)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, textSizeSp)
                gravity = Gravity.CENTER
                background = roundedBg(surfaceAlt, 12)
                layoutParams = LinearLayout.LayoutParams(dp(40), dp(40))
                setOnClickListener { onClick() }
            }

        val closeTopBtn = makeIconButton("\u2715", strings.text("Close", "Fermer"), 16f) {
            dialog.dismiss()
        }

        val titleCol = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(10), dp(4), dp(10), dp(4))
            background = roundedBg(surfaceAlt, 12)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = dp(8)
                marginEnd = dp(8)
            }
            setOnClickListener {
                copyUrlToClipboard(currentUrl)
            }
        }

        val titleView = TextView(activity).apply {
            text = title?.trim()?.takeIf { it.isNotEmpty() } ?: formatHostLabel(cleanUrl)
            setTextColor(ink)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }

        val hostView = TextView(activity).apply {
            text = formatHostLabel(cleanUrl)
            setTextColor(muted)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }

        titleCol.addView(titleView)
        titleCol.addView(hostView)

        lateinit var webView: WebView
        lateinit var reloadBtn: TextView
        lateinit var backBtn: TextView
        lateinit var forwardBtn: TextView

        fun syncNavState() {
            val canBack = runCatching { webView.canGoBack() }.getOrDefault(false)
            val canFwd = runCatching { webView.canGoForward() }.getOrDefault(false)
            backBtn.alpha = if (canBack) 1.0f else 0.30f
            backBtn.isEnabled = canBack
            forwardBtn.alpha = if (canFwd) 1.0f else 0.30f
            forwardBtn.isEnabled = canFwd
            reloadBtn.text = if (isLoading) "\u2715" else "\u21BB"
        }

        reloadBtn = makeIconButton("\u21BB", strings.text("Reload", "Actualiser"), 18f) {
            if (isLoading) {
                webView.stopLoading()
            } else {
                webView.reload()
            }
        }

        header.addView(closeTopBtn)
        header.addView(titleCol)
        header.addView(reloadBtn)

        val progressBar = ProgressBar(activity, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 15
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(3),
            )
            progressDrawable.setColorFilter(ink, android.graphics.PorterDuff.Mode.SRC_IN)
        }

        val topDivider = View(activity).apply {
            setBackgroundColor(border)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1))
        }

        val webContainer = FrameLayout(activity).apply {
            setBackgroundColor(surface)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f,
            )
        }

        webView = WebView(activity).apply {
            setBackgroundColor(surface)
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
            settings.apply {
                javaScriptEnabled = true
                domStorageEnabled = true
                @Suppress("DEPRECATION")
                databaseEnabled = false
                allowFileAccess = false
                allowContentAccess = false
                @Suppress("DEPRECATION")
                allowFileAccessFromFileURLs = false
                @Suppress("DEPRECATION")
                allowUniversalAccessFromFileURLs = false
                builtInZoomControls = true
                displayZoomControls = false
                loadWithOverviewMode = true
                useWideViewPort = true
                mixedContentMode = WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE
            }
            webViewClient = object : WebViewClient() {
                override fun shouldOverrideUrlLoading(view: WebView?, request: WebResourceRequest?): Boolean {
                    val target = request?.url?.toString() ?: return true
                    // Only allow http/https navigation inside our sandboxed WebView.
                    return !isAllowedWebUrl(target)
                }

                override fun onPageStarted(view: WebView?, url: String?, favicon: android.graphics.Bitmap?) {
                    isLoading = true
                    if (!url.isNullOrBlank()) {
                        currentUrl = url
                        hostView.text = formatHostLabel(url)
                    }
                    progressBar.visibility = View.VISIBLE
                    syncNavState()
                }

                override fun onPageFinished(view: WebView?, url: String?) {
                    isLoading = false
                    if (!url.isNullOrBlank()) {
                        currentUrl = url
                        hostView.text = formatHostLabel(url)
                    }
                    view?.title?.trim()?.takeIf { it.isNotEmpty() }?.let { t ->
                        titleView.text = t
                    }
                    progressBar.visibility = View.INVISIBLE
                    syncNavState()
                }
            }
            webChromeClient = object : WebChromeClient() {
                override fun onProgressChanged(view: WebView?, newProgress: Int) {
                    progressBar.progress = newProgress.coerceIn(5, 100)
                    progressBar.visibility = if (newProgress >= 100) View.INVISIBLE else View.VISIBLE
                    isLoading = newProgress < 100
                    syncNavState()
                }

                override fun onReceivedTitle(view: WebView?, pageTitle: String?) {
                    pageTitle?.trim()?.takeIf { it.isNotEmpty() }?.let { t ->
                        titleView.text = t
                    }
                }
            }
        }
        webContainer.addView(webView)

        val bottomDivider = View(activity).apply {
            setBackgroundColor(border)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1))
        }

        // Ergonomic bottom thumb bar: [ < ] [ > ] [ Copy ] [ External ]   [ Fermer ]
        val bottomBar = LinearLayout(activity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(surface)
            setPadding(dp(12), dp(8), dp(12), dp(14))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        backBtn = makeIconButton("\u2039", strings.text("Back", "Retour"), 24f) {
            if (webView.canGoBack()) webView.goBack()
        }.apply {
            (layoutParams as LinearLayout.LayoutParams).marginEnd = dp(8)
        }

        forwardBtn = makeIconButton("\u203A", strings.text("Forward", "Avancer"), 24f) {
            if (webView.canGoForward()) webView.goForward()
        }.apply {
            (layoutParams as LinearLayout.LayoutParams).marginEnd = dp(8)
        }

        val copyBtn = makeIconButton("\u29C9", strings.text("Copy URL", "Copier le lien"), 16f) {
            copyUrlToClipboard(currentUrl)
        }.apply {
            (layoutParams as LinearLayout.LayoutParams).marginEnd = dp(8)
        }

        val extBtn = makeIconButton("\u2197", strings.text("Open in browser", "Ouvrir dans le navigateur"), 18f) {
            runCatching {
                activity.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(currentUrl)))
            }
        }

        val spacer = View(activity).apply {
            layoutParams = LinearLayout.LayoutParams(0, 1, 1f)
        }

        val closePill = TextView(activity).apply {
            text = strings.text("Close", "Fermer")
            setTextColor(accentInk)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setTypeface(typeface, Typeface.BOLD)
            gravity = Gravity.CENTER
            setPadding(dp(18), dp(9), dp(18), dp(9))
            background = roundedBg(accent, 99)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                dp(40),
            )
            setOnClickListener { dialog.dismiss() }
        }

        bottomBar.addView(backBtn)
        bottomBar.addView(forwardBtn)
        bottomBar.addView(copyBtn)
        bottomBar.addView(extBtn)
        bottomBar.addView(spacer)
        bottomBar.addView(closePill)

        sheet.addView(handleWrap)
        sheet.addView(header)
        sheet.addView(progressBar)
        sheet.addView(topDivider)
        sheet.addView(webContainer)
        sheet.addView(bottomDivider)
        sheet.addView(bottomBar)
        backdrop.addView(sheet)

        dialog.setContentView(backdrop)
        dialog.window?.apply {
            setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.MATCH_PARENT)
            setGravity(Gravity.BOTTOM)
            setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE)
        }

        // System Back gesture navigates WebView history first, then closes sheet cleanly.
        dialog.setOnKeyListener { _, keyCode, event ->
            if (keyCode == KeyEvent.KEYCODE_BACK && event.action == KeyEvent.ACTION_UP) {
                if (webView.canGoBack()) {
                    webView.goBack()
                    syncNavState()
                } else {
                    dialog.dismiss()
                }
                true
            } else {
                false
            }
        }

        dialog.setOnDismissListener {
            if (activeDialog === dialog) {
                activeDialog = null
            }
            if (activeWebView === webView) {
                activeWebView = null
            }
            destroyWebViewQuietly(webView)
        }

        activeDialog = dialog
        activeWebView = webView
        syncNavState()
        webView.loadUrl(cleanUrl)
        dialog.show()
        return true
    }

    private fun copyUrlToClipboard(url: String) {
        runCatching {
            val cm = activity.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
            cm?.setPrimaryClip(ClipData.newPlainText("url", url))
            Toast.makeText(
                activity,
                strings.text("Link copied", "Lien copié"),
                Toast.LENGTH_SHORT,
            ).show()
        }
    }

    private fun destroyWebViewQuietly(wv: WebView?) {
        if (wv == null) return
        runCatching {
            wv.stopLoading()
            wv.loadUrl("about:blank")
            (wv.parent as? ViewGroup)?.removeView(wv)
            wv.removeAllViews()
            wv.destroy()
        }
    }

    fun dismiss() {
        val dlg = activeDialog
        activeDialog = null
        val wv = activeWebView
        activeWebView = null
        runCatching { dlg?.dismiss() }
        destroyWebViewQuietly(wv)
    }
}
