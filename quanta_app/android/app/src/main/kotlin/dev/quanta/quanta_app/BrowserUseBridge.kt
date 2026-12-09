package dev.quanta.quanta_app

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.view.View
import android.view.ViewGroup
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import io.flutter.plugin.common.BinaryMessenger
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.StandardMessageCodec
import io.flutter.plugin.platform.PlatformView
import io.flutter.plugin.platform.PlatformViewFactory
import org.json.JSONObject
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Native Android WebView bridge for Tarkh Browser-Use.
 *
 * Exposes:
 *  - PlatformView `dev.quanta/browser_use_view` for live visual WebView preview (Phone & Tablet)
 *  - MethodChannel `dev.quanta/browser_use` for strict 6-tool compact DOM agent control:
 *    open / click / type / scroll / extract / snapshot / goBack / reload / stop
 *
 * Security (safeagents Layer 1):
 *  - Strict http/https scheme allowlist (blocks file://, javascript:, content://, intent://, data:)
 *  - Blocks cloud metadata & loopback SSRF by default
 *  - File/content access disabled on WebView
 */
internal class BrowserUseBridge(
    private val context: Context,
    messenger: BinaryMessenger,
) : MethodChannel.MethodCallHandler {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val channel = MethodChannel(messenger, CHANNEL_NAME)
    private var webView: WebView? = null
    private var hostContainer: FrameLayout? = null
    private val pageFinishedLatch = AtomicReference<CountDownLatch?>(null)
    private val disposed = AtomicBoolean(false)

    init {
        channel.setMethodCallHandler(this)
    }

    fun platformViewFactory(): PlatformViewFactory = object : PlatformViewFactory(StandardMessageCodec.INSTANCE) {
        override fun create(viewContext: Context, viewId: Int, args: Any?): PlatformView {
            return BrowserPlatformView(viewContext)
        }
    }

    private inner class BrowserPlatformView(viewContext: Context) : PlatformView {
        private val container = FrameLayout(viewContext).apply {
            setBackgroundColor(Color.WHITE)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
        }

        init {
            attachWebViewTo(container)
        }

        override fun getView(): View = container

        override fun dispose() {
            mainHandler.post {
                val wv = webView ?: return@post
                if (wv.parent === container) {
                    container.removeView(wv)
                }
                if (hostContainer === container) {
                    hostContainer = null
                }
            }
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    private fun ensureWebViewOnMain(): WebView {
        webView?.let { return it }
        val wv = WebView(context).apply {
            setBackgroundColor(Color.WHITE)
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
            webChromeClient = object : WebChromeClient() {
                override fun onProgressChanged(view: WebView?, newProgress: Int) {
                    if (!disposed.get()) {
                        channel.invokeMethod(
                            "onProgress",
                            mapOf(
                                "progress" to newProgress,
                                "url" to (view?.url ?: ""),
                                "title" to (view?.title ?: ""),
                            ),
                        )
                    }
                }
            }
            webViewClient = object : WebViewClient() {
                override fun shouldOverrideUrlLoading(
                    view: WebView?,
                    request: WebResourceRequest?,
                ): Boolean {
                    val target = request?.url?.toString() ?: return true
                    val err = validateUrl(target, allowLoopback = false)
                    return err != null
                }

                override fun onPageFinished(view: WebView?, url: String?) {
                    super.onPageFinished(view, url)
                    pageFinishedLatch.getAndSet(null)?.countDown()
                    if (!disposed.get()) {
                        channel.invokeMethod(
                            "onPageFinished",
                            mapOf(
                                "url" to (url ?: ""),
                                "title" to (view?.title ?: ""),
                            ),
                        )
                    }
                }
            }
        }
        webView = wv
        return wv
    }

    private fun attachWebViewTo(container: FrameLayout) {
        val runAttach = {
            val wv = ensureWebViewOnMain()
            (wv.parent as? ViewGroup)?.removeView(wv)
            container.removeAllViews()
            container.addView(
                wv,
                FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                ),
            )
            hostContainer = container
        }
        if (Looper.myLooper() == Looper.getMainLooper()) {
            runAttach()
        } else {
            mainHandler.post(runAttach)
        }
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        if (disposed.get()) {
            result.error("disposed", "BrowserUseBridge disposed", null)
            return
        }
        when (call.method) {
            "open" -> {
                val rawUrl = call.argument<String>("url")?.trim().orEmpty()
                val allowLoopback = call.argument<Boolean>("allowLoopback") ?: false
                val normalized = normalizeUrl(rawUrl)
                val err = validateUrl(normalized, allowLoopback = allowLoopback)
                if (err != null) {
                    result.error("blocked_url", err, null)
                    return
                }
                openAndSnapshot(normalized, result)
            }

            "click" -> {
                val id = call.argument<Int>("id") ?: 0
                if (id <= 0) {
                    result.error("invalid_arg", "Invalid element id", null)
                    return
                }
                runActionAndSnapshot(buildClickJs(id), settleMs = 550L, result = result)
            }

            "type" -> {
                val id = call.argument<Int>("id") ?: 0
                val text = call.argument<String>("text") ?: ""
                val submit = call.argument<Boolean>("submit") ?: false
                if (id <= 0) {
                    result.error("invalid_arg", "Invalid element id", null)
                    return
                }
                runActionAndSnapshot(buildTypeJs(id, text, submit), settleMs = if (submit) 650L else 280L, result = result)
            }

            "scroll" -> {
                val dir = call.argument<String>("direction")?.lowercase() ?: "down"
                val js = if (dir == "up") {
                    "(function(){ window.scrollBy({top: -Math.round(window.innerHeight * 0.78), behavior: 'smooth'}); return JSON.stringify({ok:true, action:'scroll_up'}); })()"
                } else {
                    "(function(){ window.scrollBy({top: Math.round(window.innerHeight * 0.78), behavior: 'smooth'}); return JSON.stringify({ok:true, action:'scroll_down'}); })()"
                }
                runActionAndSnapshot(js, settleMs = 320L, result = result)
            }

            "extract" -> {
                val query = call.argument<String>("query") ?: ""
                evalJsOnMain(buildExtractJs(query)) { raw ->
                    result.success(parseJsJsonResult(raw))
                }
            }

            "snapshot" -> {
                evalJsOnMain(SNAPSHOT_JS) { raw ->
                    result.success(parseJsJsonResult(raw))
                }
            }

            "goBack" -> {
                mainHandler.post {
                    val wv = ensureWebViewOnMain()
                    if (wv.canGoBack()) wv.goBack()
                    mainHandler.postDelayed({
                        evalJsOnMain(SNAPSHOT_JS) { raw -> result.success(parseJsJsonResult(raw)) }
                    }, 450L)
                }
            }

            "reload" -> {
                mainHandler.post {
                    val wv = ensureWebViewOnMain()
                    wv.reload()
                    mainHandler.postDelayed({
                        evalJsOnMain(SNAPSHOT_JS) { raw -> result.success(parseJsJsonResult(raw)) }
                    }, 600L)
                }
            }

            "stop" -> {
                mainHandler.post {
                    webView?.stopLoading()
                    pageFinishedLatch.getAndSet(null)?.countDown()
                    result.success(true)
                }
            }

            else -> result.notImplemented()
        }
    }

    private fun openAndSnapshot(url: String, result: MethodChannel.Result) {
        val latch = CountDownLatch(1)
        pageFinishedLatch.getAndSet(latch)?.countDown()
        mainHandler.post {
            val wv = ensureWebViewOnMain()
            wv.loadUrl(url)
        }
        Thread {
            runCatching { latch.await(10, TimeUnit.SECONDS) }
            // Give SPA hydration a brief window to paint interactive controls.
            runCatching { Thread.sleep(380) }
            evalJsOnMain(SNAPSHOT_JS) { raw ->
                result.success(parseJsJsonResult(raw))
            }
        }.start()
    }

    private fun runActionAndSnapshot(actionJs: String, settleMs: Long, result: MethodChannel.Result) {
        evalJsOnMain(actionJs) { actionRaw ->
            val actionMap = parseJsJsonResult(actionRaw)
            if (actionMap["ok"] == false) {
                result.success(actionMap)
                return@evalJsOnMain
            }
            mainHandler.postDelayed({
                evalJsOnMain(SNAPSHOT_JS) { snapRaw ->
                    val merged = parseJsJsonResult(snapRaw).toMutableMap()
                    merged["actionNote"] = actionMap["note"] ?: actionMap["action"] ?: "ok"
                    result.success(merged)
                }
            }, settleMs)
        }
    }

    private fun evalJsOnMain(js: String, onDone: (String?) -> Unit) {
        mainHandler.post {
            if (disposed.get()) {
                onDone(null)
                return@post
            }
            val wv = ensureWebViewOnMain()
            wv.evaluateJavascript(js) { value -> onDone(value) }
        }
    }

    private fun parseJsJsonResult(raw: String?): Map<String, Any?> {
        if (raw == null || raw == "null") {
            return mapOf("ok" to false, "error" to "Empty JS evaluation result")
        }
        return runCatching {
            // evaluateJavascript wraps string return values in JSON string quotes.
            val unwrapped = if (raw.startsWith("\"") && raw.endsWith("\"")) {
                JSONObject("{\"v\":$raw}").getString("v")
            } else {
                raw
            }
            jsonObjectToMap(JSONObject(unwrapped))
        }.getOrElse {
            mapOf("ok" to false, "error" to "Malformed DOM snapshot: ${it.message}")
        }
    }

    private fun jsonObjectToMap(obj: JSONObject): Map<String, Any?> {
        val map = LinkedHashMap<String, Any?>()
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            val v = obj.opt(k)
            map[k] = when (v) {
                null, JSONObject.NULL -> null
                is JSONObject -> jsonObjectToMap(v)
                is org.json.JSONArray -> (0 until v.length()).map { idx ->
                    val item = v.opt(idx)
                    if (item is JSONObject) jsonObjectToMap(item) else if (item == JSONObject.NULL) null else item
                }
                else -> v
            }
        }
        return map
    }

    fun dispose() {
        disposed.set(true)
        channel.setMethodCallHandler(null)
        mainHandler.post {
            val wv = webView
            webView = null
            hostContainer = null
            if (wv != null) {
                (wv.parent as? ViewGroup)?.removeView(wv)
                runCatching { wv.stopLoading() }
                runCatching { wv.destroy() }
            }
        }
    }

    companion object {
        const val CHANNEL_NAME = "dev.quanta/browser_use"
        const val VIEW_TYPE = "dev.quanta/browser_use_view"

        fun normalizeUrl(raw: String): String {
            val trimmed = raw.trim()
            if (trimmed.isEmpty()) return ""
            return if (!trimmed.contains("://")) "https://$trimmed" else trimmed
        }

        fun validateUrl(url: String, allowLoopback: Boolean): String? {
            if (url.isEmpty()) return "Empty URL"
            val parsed = runCatching { Uri.parse(url) }.getOrNull() ?: return "Invalid URL"
            val scheme = parsed.scheme?.lowercase().orEmpty()
            if (scheme != "http" && scheme != "https") {
                return "Blocked unsafe URL scheme '$scheme' (only http/https allowed)"
            }
            val host = parsed.host?.lowercase().orEmpty()
            if (host.isEmpty()) return "URL missing host"
            if (host == "169.254.169.254" || host == "metadata.google.internal") {
                return "Blocked cloud metadata endpoint"
            }
            if (!allowLoopback && (host == "localhost" || host == "127.0.0.1" || host == "::1" || host == "0.0.0.0")) {
                return "Blocked loopback host '$host'"
            }
            return null
        }

        private fun buildClickJs(id: Int): String = """
            (function() {
              const el = document.querySelector('[data-tarkh-id="$id"]');
              if (!el) return JSON.stringify({ok:false, error:'Element [$id] not found on current page'});
              el.scrollIntoView({behavior:'smooth', block:'center'});
              const prevOutline = el.style.outline;
              const prevOffset = el.style.outlineOffset;
              el.style.outline = '2px solid #2D6A4F';
              el.style.outlineOffset = '2px';
              setTimeout(() => { el.style.outline = prevOutline; el.style.outlineOffset = prevOffset; }, 550);
              if (el.tagName === 'A' && el.getAttribute('target') === '_blank') {
                el.setAttribute('target', '_self');
              }
              el.focus();
              el.click();
              return JSON.stringify({ok:true, action:'click', note:'Clicked [$id] ' + (el.innerText || el.getAttribute('aria-label') || el.tagName).slice(0, 60)});
            })()
        """.trimIndent()

        private fun buildTypeJs(id: Int, text: String, submit: Boolean): String {
            val quoted = JSONObject.quote(text)
            return """
                (function() {
                  const el = document.querySelector('[data-tarkh-id="$id"]');
                  if (!el) return JSON.stringify({ok:false, error:'Input [$id] not found on current page'});
                  el.scrollIntoView({behavior:'smooth', block:'center'});
                  const prevOutline = el.style.outline;
                  el.style.outline = '2px solid #2D6A4F';
                  setTimeout(() => { el.style.outline = prevOutline; }, 550);
                  el.focus();
                  const val = $quoted;
                  const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
                  const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
                  if (setter && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA')) {
                    setter.call(el, val);
                  } else if (el.isContentEditable) {
                    el.innerText = val;
                  } else {
                    el.value = val;
                  }
                  el.dispatchEvent(new Event('input', {bubbles:true}));
                  el.dispatchEvent(new Event('change', {bubbles:true}));
                  if (${if (submit) "true" else "false"}) {
                    el.dispatchEvent(new KeyboardEvent('keydown', {key:'Enter', code:'Enter', keyCode:13, bubbles:true}));
                    el.dispatchEvent(new KeyboardEvent('keyup', {key:'Enter', code:'Enter', keyCode:13, bubbles:true}));
                    if (el.form) {
                      if (el.form.requestSubmit) el.form.requestSubmit(); else el.form.submit();
                    }
                  }
                  return JSON.stringify({ok:true, action:'type', note:'Typed into [$id]'});
                })()
            """.trimIndent()
        }

        private fun buildExtractJs(query: String): String {
            val quoted = JSONObject.quote(query)
            return """
                (function() {
                  const q = ($quoted || '').toLowerCase().trim();
                  const terms = q.split(/\s+/).filter(t => t.length > 2);
                  const blocks = [];
                  const nodes = document.querySelectorAll('h1,h2,h3,p,li,tr,article,td,th,pre');
                  for (const n of nodes) {
                    const style = getComputedStyle(n);
                    if (style.display === 'none' || style.visibility === 'hidden') continue;
                    const txt = (n.innerText || '').replace(/\s+/g, ' ').trim();
                    if (txt.length < 4) continue;
                    const low = txt.toLowerCase();
                    let score = terms.length === 0 ? 1 : 0;
                    for (const t of terms) if (low.includes(t)) score++;
                    if (score > 0) blocks.push({score, txt: txt.slice(0, 260)});
                  }
                  blocks.sort((a, b) => b.score - a.score);
                  const seen = new Set();
                  const out = [];
                  let chars = 0;
                  for (const b of blocks) {
                    if (seen.has(b.txt)) continue;
                    seen.add(b.txt);
                    if (chars + b.txt.length > 1800) break;
                    out.push(b.txt);
                    chars += b.txt.length;
                  }
                  if (!out.length) {
                    out.push((document.body ? document.body.innerText : '').replace(/\s+/g, ' ').trim().slice(0, 1500));
                  }
                  return JSON.stringify({
                    ok: true,
                    url: location.href,
                    title: document.title || '',
                    extracted: out.join('\n')
                  });
                })()
            """.trimIndent()
        }

        // Compact Accessibility / DOM Snapshot (~250-450 tokens vs 2,500 vision tokens!)
        private val SNAPSHOT_JS = """
            (function() {
              document.querySelectorAll('[data-tarkh-id]').forEach(e => e.removeAttribute('data-tarkh-id'));
              const selector = 'a[href],button,input,textarea,select,[role="button"],[role="link"],[role="textbox"],[role="checkbox"],[role="tab"],[contenteditable="true"]';
              const raw = Array.from(document.querySelectorAll(selector));
              const items = [];
              let nextId = 1;
              const vh = window.innerHeight || 800;
              const vw = window.innerWidth || 400;
              for (const el of raw) {
                if (nextId > 75) break;
                const style = getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') continue;
                const rect = el.getBoundingClientRect();
                if (rect.width < 4 || rect.height < 4) continue;
                if (rect.bottom < -120 || rect.top > vh + 240 || rect.right < 0 || rect.left > vw + 60) continue;
                const tag = el.tagName.toLowerCase();
                const type = (el.getAttribute('type') || el.getAttribute('role') || '').toLowerCase();
                if (tag === 'input' && type === 'hidden') continue;
                const label = (
                  el.getAttribute('aria-label') ||
                  el.getAttribute('placeholder') ||
                  el.innerText ||
                  el.getAttribute('title') ||
                  el.getAttribute('name') ||
                  ''
                ).replace(/\s+/g, ' ').trim().slice(0, 72);
                const val = (tag === 'input' || tag === 'textarea' || tag === 'select')
                  ? (type === 'password' ? '***' : String(el.value || '').slice(0, 48))
                  : '';
                const checked = (type === 'checkbox' || type === 'radio') ? !!el.checked : null;
                const id = nextId++;
                el.setAttribute('data-tarkh-id', String(id));
                items.push({
                  id,
                  tag,
                  type,
                  label,
                  value: val,
                  checked,
                  href: tag === 'a' ? (el.getAttribute('href') || '').slice(0, 96) : ''
                });
              }
              const headings = Array.from(document.querySelectorAll('h1,h2,h3'))
                .map(h => (h.innerText || '').replace(/\s+/g, ' ').trim())
                .filter(Boolean)
                .slice(0, 6);
              const bodyText = (document.body ? document.body.innerText : '')
                .replace(/\s+/g, ' ')
                .trim()
                .slice(0, 700);
              return JSON.stringify({
                ok: true,
                url: location.href || '',
                title: document.title || '',
                scrollY: Math.round(window.scrollY || 0),
                scrollMax: Math.max(0, Math.round((document.documentElement.scrollHeight || 0) - vh)),
                elements: items,
                headings,
                textSummary: bodyText
              });
            })()
        """.trimIndent()
    }
}
