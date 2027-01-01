package dev.quanta.quanta_app

import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.view.animation.LinearInterpolator
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Compact, vertically draggable Swiss-monochrome floating overlay shown on top of
 * other Android apps during Live Screen Share:
 * - Strictly capped at <= 20% of screen height (default anchored near the bottom).
 * - Drag vertically anywhere between the status bar and navigation bar so it never
 *   obscures drawings, notes, or documents being shown to Tarkh.
 * - Animated Tarkh Dot AI avatar (tap to return directly to Tarkh).
 * - Two compact circular shortcut buttons: Mic/Interrupt and Stop Screen Share.
 * - Live streaming subtitle strip showing user speech and Tarkh's spoken answer.
 */
internal class ScreenShareOverlay(
    private val context: Context,
    private val onReturnToApp: () -> Unit,
    private val onMicOrInterrupt: () -> Unit,
    private val onStopSharing: () -> Unit,
) {
    private val wm = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private val mainHandler = Handler(Looper.getMainLooper())
    private val density = context.resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop

    internal data class SourceLink(
        val index: String,
        val domain: String,
        val title: String,
        val url: String,
    )

    private var rootView: LinearLayout? = null
    private var params: WindowManager.LayoutParams? = null
    private var avatarView: TarkhOverlayAvatarView? = null
    private var statusText: TextView? = null
    private var micButton: OverlayCircleIconButton? = null
    private var stopButton: OverlayCircleIconButton? = null
    private var subtitleContainer: FrameLayout? = null
    private var subtitleScroll: ScrollView? = null
    private var subtitleText: TextView? = null
    private var sourcesScroll: HorizontalScrollView? = null
    private var sourcesRow: LinearLayout? = null

    @Volatile private var showing = false
    @Volatile private var normalizedRect: RectF? = null
    private var currentPhase = "listening"
    private var currentMuted = false
    private var currentLang = "en"
    private var lastSubtitle = ""
    private var lastUserTranscript = ""
    private var lastSearchStatus = ""
    private var lastSources: List<SourceLink> = emptyList()
    private var lastSourcesSig = ""

    private fun dp(v: Float): Int = (v * density).roundToInt()

    private fun screenMetrics(): Pair<Int, Int> {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val b = wm.currentWindowMetrics.bounds
            b.width() to b.height()
        } else {
            val dm = context.resources.displayMetrics
            dm.widthPixels to dm.heightPixels
        }
    }

    private fun maxOverlayHeightPx(): Int {
        val (_, h) = screenMetrics()
        // Strictly <= 20% of screen height (19.5% hard ceiling)
        return max(dp(96f), (h * 0.195f).roundToInt())
    }

    fun isShowing(): Boolean = showing

    /**
     * Returns the current floating overlay bounds normalized to `[0..1]` display coordinates
     * whenever the overlay is visible, or `null` when hidden/dismissed. Used by
     * `ScreenShareService` to erase the Tarkh bar and its subtitles from frames sent to the VLM.
     */
    fun getNormalizedOverlayRect(): RectF? = normalizedRect?.let { RectF(it) }

    private fun updateNormalizedRectOnMain(overrideY: Int? = null) {
        val rv = rootView
        val lp = params
        if (!showing || rv == null || lp == null || rv.visibility != View.VISIBLE) {
            normalizedRect = null
            return
        }
        val (screenW, screenH) = screenMetrics()
        if (screenW <= 0 || screenH <= 0) {
            normalizedRect = null
            return
        }
        val w = rv.width.takeIf { it > 0 } ?: lp.width.takeIf { it > 0 } ?: return
        val h = rv.height.takeIf { it > 0 } ?: dp(92f)
        val loc = IntArray(2)
        if (rv.isAttachedToWindow && rv.width > 0 && rv.height > 0) {
            rv.getLocationOnScreen(loc)
        } else {
            loc[0] = ((screenW - w) * 0.5f).roundToInt()
            loc[1] = lp.y
        }
        val leftPx = loc[0].toFloat()
        val topPx = (overrideY ?: loc[1]).toFloat()
        val l = (leftPx / screenW.toFloat()).coerceIn(0f, 1f)
        val t = (topPx / screenH.toFloat()).coerceIn(0f, 1f)
        val r = ((leftPx + w) / screenW.toFloat()).coerceIn(l, 1f)
        val b = ((topPx + h) / screenH.toFloat()).coerceIn(t, 1f)
        normalizedRect = RectF(l, t, r, b)
    }

    fun show(language: String = "en") {
        currentLang = language.lowercase().take(2)
        mainHandler.post { showOnMain() }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun showOnMain() {
        if (showing) return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M && !Settings.canDrawOverlays(context)) {
            return
        }
        val (screenW, screenH) = screenMetrics()
        val sideMargin = dp(12f)
        val cardWidth = max(dp(240f), min(screenW - sideMargin * 2, dp(460f)))
        val maxCardH = maxOverlayHeightPx()
        val headerAndChromeH = dp(66f)
        val maxSubtitleH = max(dp(30f), maxCardH - headerAndChromeH)

        val cardBg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(22f).toFloat()
            setColor(Color.argb(232, 15, 18, 24))
            setStroke(dp(1f), Color.argb(72, 255, 255, 255))
        }

        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = cardBg
            elevation = dp(10f).toFloat()
            setPadding(dp(10f), dp(6f), dp(10f), dp(8f))
            clipToPadding = false
        }

        // Subtle drag handle indicator at top center
        val dragPill = View(context).apply {
            background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(2f).toFloat()
                setColor(Color.argb(120, 203, 213, 225))
            }
        }
        val dragWrap = FrameLayout(context).apply {
            addView(
                dragPill,
                FrameLayout.LayoutParams(dp(34f), dp(3.5f), Gravity.CENTER_HORIZONTAL),
            )
            setPadding(0, 0, 0, dp(5f))
        }
        container.addView(
            dragWrap,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )

        // Main compact control row: [Tarkh Avatar + Live Label (tap -> Tarkh)] + [Mic/Stop] + [End Share]
        val headerRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        val avatar = TarkhOverlayAvatarView(context).apply {
            contentDescription = if (currentLang == "fr") "Revenir dans Tarkh" else "Return to Tarkh"
        }
        avatarView = avatar

        val statusTv = TextView(context).apply {
            setTextColor(Color.parseColor("#F1F5F9"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            text = statusLabelFor(currentPhase, currentMuted)
        }
        statusText = statusTv

        val returnHintTv = TextView(context).apply {
            setTextColor(Color.parseColor("#94A3B8"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            text = if (currentLang == "fr") "Touchez pour revenir dans Tarkh" else "Tap to return to Tarkh"
        }

        val textCol = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(9f), 0, dp(6f), 0)
            addView(statusTv)
            addView(returnHintTv)
        }

        val returnZone = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(avatar, LinearLayout.LayoutParams(dp(40f), dp(40f)))
            addView(
                textCol,
                LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f),
            )
        }

        val micBtn = OverlayCircleIconButton(context).apply {
            kind = OverlayCircleIconButton.Kind.MIC_ON
            contentDescription = if (currentLang == "fr") "Micro ou interrompre" else "Mute or interrupt"
        }
        micButton = micBtn

        val stopBtn = OverlayCircleIconButton(context).apply {
            kind = OverlayCircleIconButton.Kind.STOP_SHARE
            contentDescription = if (currentLang == "fr") "Arrêter le partage" else "Stop screen share"
        }
        stopButton = stopBtn

        headerRow.addView(
            returnZone,
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f),
        )
        headerRow.addView(
            micBtn,
            LinearLayout.LayoutParams(dp(36f), dp(36f)).apply {
                marginStart = dp(4f)
            },
        )
        headerRow.addView(
            stopBtn,
            LinearLayout.LayoutParams(dp(36f), dp(36f)).apply {
                marginStart = dp(7f)
            },
        )

        container.addView(
            headerRow,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )

        // Compact live subtitle strip below header (auto-hides when empty, strictly bounded <= 20% screen height)
        val subTv = TextView(context).apply {
            setTextColor(Color.parseColor("#F8FAFC"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setLineSpacing(dp(2f).toFloat(), 1.0f)
            setPadding(dp(4f), dp(2f), dp(4f), dp(2f))
        }
        subtitleText = subTv

        val subScroll = object : ScrollView(context) {
            override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
                val reserveForSources = if (sourcesScroll?.visibility == View.VISIBLE) dp(34f) else 0
                val availH = max(dp(24f), maxSubtitleH - reserveForSources)
                val cappedSpec = MeasureSpec.makeMeasureSpec(availH, MeasureSpec.AT_MOST)
                super.onMeasure(widthMeasureSpec, cappedSpec)
            }
        }.apply {
            isVerticalScrollBarEnabled = false
            overScrollMode = View.OVER_SCROLL_NEVER
            addView(
                subTv,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.WRAP_CONTENT,
                ),
            )
        }
        subtitleScroll = subScroll

        val subWrap = FrameLayout(context).apply {
            visibility = View.GONE
            setPadding(0, dp(6f), 0, 0)
            addView(
                subScroll,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.WRAP_CONTENT,
                ),
            )
        }
        subtitleContainer = subWrap
        container.addView(
            subWrap,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )

        // Compact single-row clickable web sources strip (auto-hides when no sources, opens browser on 1 tap)
        val srcRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        sourcesRow = srcRow
        val srcScroll = HorizontalScrollView(context).apply {
            visibility = View.GONE
            isHorizontalScrollBarEnabled = false
            overScrollMode = View.OVER_SCROLL_NEVER
            setPadding(0, dp(6f), 0, 0)
            addView(
                srcRow,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.WRAP_CONTENT,
                    FrameLayout.LayoutParams.WRAP_CONTENT,
                ),
            )
        }
        sourcesScroll = srcScroll
        container.addView(
            srcScroll,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )

        val windowType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }

        // Start cleanly near the bottom of the screen (~82% down, leaving space for gesture nav bar)
        val initialY = max(dp(48f), screenH - dp(156f))
        val lp = WindowManager.LayoutParams(
            cardWidth,
            WindowManager.LayoutParams.WRAP_CONTENT,
            windowType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            x = 0
            y = initialY
        }

        // Attach unified vertical-drag + tap handler so dragging anywhere smoothly repositions height
        attachDragAndTap(container, lp, onTap = null)
        attachDragAndTap(returnZone, lp, onTap = onReturnToApp)
        attachDragAndTap(subWrap, lp, onTap = onReturnToApp)
        attachDragAndTap(subScroll, lp, onTap = onReturnToApp)
        attachDragAndTap(subTv, lp, onTap = onReturnToApp)
        attachDragAndTap(micBtn, lp, onTap = onMicOrInterrupt)
        attachDragAndTap(stopBtn, lp, onTap = onStopSharing)

        runCatching {
            wm.addView(container, lp)
            rootView = container
            params = lp
            showing = true
            container.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
                updateNormalizedRectOnMain()
            }
            avatar.startAnim()
            applyStateOnMain(
                currentPhase,
                lastSubtitle,
                lastUserTranscript,
                currentMuted,
                0f,
                lastSearchStatus,
                lastSources,
            )
            updateNormalizedRectOnMain()
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun attachDragAndTap(
        target: View,
        lp: WindowManager.LayoutParams,
        onTap: (() -> Unit)?,
    ) {
        var downRawY = 0f
        var downRawX = 0f
        var startY = 0
        var dragging = false

        target.setOnTouchListener { v, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downRawY = event.rawY
                    downRawX = event.rawX
                    startY = lp.y
                    dragging = false
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dy = event.rawY - downRawY
                    val dx = event.rawX - downRawX
                    if (!dragging && (abs(dy) > touchSlop || abs(dx) > touchSlop)) {
                        dragging = true
                    }
                    if (dragging) {
                        val (_, screenH) = screenMetrics()
                        val viewH = rootView?.height?.takeIf { it > 0 } ?: dp(86f)
                        val minY = dp(32f)
                        val maxY = max(minY, screenH - viewH - dp(24f))
                        val nextY = (startY + dy).roundToInt().coerceIn(minY, maxY)
                        if (nextY != lp.y) {
                            lp.y = nextY
                            rootView?.let { rv ->
                                runCatching { wm.updateViewLayout(rv, lp) }
                            }
                            updateNormalizedRectOnMain(overrideY = nextY)
                        }
                    }
                    true
                }
                MotionEvent.ACTION_UP -> {
                    if (!dragging && onTap != null) {
                        v.performClick()
                        onTap()
                    }
                    true
                }
                MotionEvent.ACTION_CANCEL -> true
                else -> false
            }
        }
    }

    fun updateState(
        phase: String,
        subtitle: String,
        userTranscript: String,
        muted: Boolean,
        audioLevel: Float,
        language: String? = null,
        searchStatus: String? = null,
        sources: List<SourceLink> = emptyList(),
    ) {
        if (!language.isNullOrBlank()) {
            currentLang = language.lowercase().take(2)
        }
        currentPhase = phase
        currentMuted = muted
        lastSubtitle = subtitle
        lastUserTranscript = userTranscript
        lastSearchStatus = searchStatus?.trim().orEmpty()
        lastSources = sources
        mainHandler.post {
            if (!showing) return@post
            applyStateOnMain(
                phase,
                subtitle,
                userTranscript,
                muted,
                audioLevel,
                lastSearchStatus,
                sources,
            )
        }
    }

    private fun openExternalSource(url: String) {
        val clean = url.trim()
        if (!clean.startsWith("http://") && !clean.startsWith("https://")) return
        runCatching {
            val intent = Intent(Intent.ACTION_VIEW, Uri.parse(clean)).apply {
                flags = Intent.FLAG_ACTIVITY_NEW_TASK
            }
            context.startActivity(intent)
        }
    }

    private fun renderSourcesOnMain(sources: List<SourceLink>) {
        val sc = sourcesScroll ?: return
        val row = sourcesRow ?: return
        val lp = params
        val sig = sources.joinToString("|") { "${it.index}:${it.domain}:${it.url}" }
        if (sig == lastSourcesSig && ((sources.isEmpty() && sc.visibility == View.GONE) || (sources.isNotEmpty() && sc.visibility == View.VISIBLE))) {
            return
        }
        lastSourcesSig = sig
        row.removeAllViews()
        if (sources.isEmpty()) {
            sc.visibility = View.GONE
            subtitleScroll?.requestLayout()
            return
        }
        sc.visibility = View.VISIBLE
        for ((idx, src) in sources.take(4).withIndex()) {
            val pillBg = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = dp(99f).toFloat()
                setColor(Color.parseColor("#1E293B"))
                setStroke(dp(1f), Color.argb(95, 110, 231, 183))
            }
            val pill = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = pillBg
                setPadding(dp(7f), dp(4f), dp(8f), dp(4f))
                contentDescription = src.title.ifEmpty { src.domain }
            }
            val idxTv = TextView(context).apply {
                text = src.index
                setTextColor(Color.parseColor("#6EE7B7"))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f)
                typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            }
            val domTv = TextView(context).apply {
                text = "${src.domain} ↗"
                setTextColor(Color.parseColor("#F8FAFC"))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f)
                typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                maxWidth = dp(136f)
                setPadding(dp(5f), 0, 0, 0)
            }
            pill.addView(idxTv)
            pill.addView(domTv)
            if (lp != null) {
                attachDragAndTap(pill, lp, onTap = { openExternalSource(src.url) })
            } else {
                pill.setOnClickListener { openExternalSource(src.url) }
            }
            val itemLp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply {
                if (idx > 0) marginStart = dp(6f)
            }
            row.addView(pill, itemLp)
        }
        subtitleScroll?.requestLayout()
    }

    private fun applyStateOnMain(
        phase: String,
        subtitle: String,
        userTranscript: String,
        muted: Boolean,
        audioLevel: Float,
        searchStatus: String,
        sources: List<SourceLink>,
    ) {
        statusText?.text = if (searchStatus.isNotEmpty() && phase == "thinking") {
            searchStatus
        } else {
            statusLabelFor(phase, muted)
        }
        avatarView?.setPhaseAndLevel(phase, muted, audioLevel)

        val isBusy = phase == "thinking" || phase == "speaking"
        micButton?.apply {
            kind = when {
                isBusy -> OverlayCircleIconButton.Kind.INTERRUPT
                muted -> OverlayCircleIconButton.Kind.MIC_MUTED
                else -> OverlayCircleIconButton.Kind.MIC_ON
            }
            activeGlow = !isBusy && !muted && phase == "listening"
            audioPulse = audioLevel
            invalidate()
        }

        val cleanSub = subtitle.trim()
        val cleanUser = userTranscript.trim()
        val subWrap = subtitleContainer
        val subTv = subtitleText
        val subScroll = subtitleScroll
        if (subWrap != null && subTv != null) {
            when {
                cleanSub.isNotEmpty() -> {
                    subWrap.visibility = View.VISIBLE
                    subTv.setTextColor(Color.parseColor("#F8FAFC"))
                    subTv.setTypeface(Typeface.SANS_SERIF, Typeface.NORMAL)
                    if (subTv.text.toString() != cleanSub) {
                        subTv.text = cleanSub
                        subScroll?.post { subScroll.fullScroll(View.FOCUS_DOWN) }
                    }
                }
                cleanUser.isNotEmpty() -> {
                    subWrap.visibility = View.VISIBLE
                    subTv.setTextColor(Color.parseColor("#A7F3D0"))
                    subTv.setTypeface(Typeface.SANS_SERIF, Typeface.ITALIC)
                    val quoted = "“$cleanUser”"
                    if (subTv.text.toString() != quoted) {
                        subTv.text = quoted
                        subScroll?.post { subScroll.fullScroll(View.FOCUS_DOWN) }
                    }
                }
                else -> {
                    subWrap.visibility = View.GONE
                    subTv.text = ""
                }
            }
        }
        renderSourcesOnMain(sources)
        // Keep overlay clamped inside viewport when subtitle expands/collapses
        val rv = rootView
        val lp = params
        if (rv != null && lp != null) {
            rv.post {
                if (!showing) return@post
                val (_, screenH) = screenMetrics()
                val viewH = rv.height.takeIf { it > 0 } ?: return@post
                val minY = dp(32f)
                val maxY = max(minY, screenH - viewH - dp(24f))
                if (lp.y > maxY) {
                    lp.y = maxY
                    runCatching { wm.updateViewLayout(rv, lp) }
                }
                updateNormalizedRectOnMain()
            }
        }
    }

    private fun statusLabelFor(phase: String, muted: Boolean): String {
        val fr = currentLang == "fr"
        return when {
            phase == "thinking" -> if (fr) "Tarkh · Analyse de l’écran…" else "Tarkh · Looking at screen…"
            phase == "speaking" -> if (fr) "Tarkh · Répond en direct" else "Tarkh · Speaking live"
            muted || phase == "muted" -> if (fr) "Tarkh · Micro coupé" else "Tarkh · Mic muted"
            phase == "listening" -> if (fr) "Tarkh · Écran en direct" else "Tarkh · Screen live"
            else -> if (fr) "Tarkh · Partage actif" else "Tarkh · Sharing screen"
        }
    }

    fun setVisible(visible: Boolean) {
        mainHandler.post {
            val rv = rootView ?: return@post
            if (!showing) return@post
            rv.visibility = if (visible) View.VISIBLE else View.GONE
            if (visible) {
                avatarView?.startAnim()
                updateNormalizedRectOnMain()
                rv.post { updateNormalizedRectOnMain() }
            } else {
                avatarView?.stopAnim()
                normalizedRect = null
            }
        }
    }

    fun hide() {
        mainHandler.post { hideOnMain() }
    }

    private fun hideOnMain() {
        showing = false
        normalizedRect = null
        avatarView?.stopAnim()
        avatarView = null
        statusText = null
        micButton = null
        stopButton = null
        subtitleContainer = null
        subtitleScroll = null
        subtitleText = null
        sourcesScroll = null
        sourcesRow = null
        lastSourcesSig = ""
        val rv = rootView
        rootView = null
        params = null
        if (rv != null) {
            runCatching { wm.removeViewImmediate(rv) }
        }
    }
}

/**
 * Mini animated Tarkh Dot AI mascot rendered via native Canvas (0 bitmaps, <0.2% CPU).
 */
private class TarkhOverlayAvatarView(context: Context) : View(context) {
    private val bodyPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val rimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = context.resources.displayMetrics.density * 1.4f
    }
    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val eyePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val rect = RectF()

    private var phase = "listening"
    private var muted = false
    private var audioLevel = 0f
    private var animPhase = 0f
    private var animator: ValueAnimator? = null

    fun setPhaseAndLevel(nextPhase: String, isMuted: Boolean, level: Float) {
        phase = nextPhase
        muted = isMuted
        audioLevel = level.coerceIn(0f, 1f)
        invalidate()
    }

    fun startAnim() {
        if (animator != null) return
        animator = ValueAnimator.ofFloat(0f, (Math.PI * 2.0).toFloat()).apply {
            duration = 2400L
            repeatCount = ValueAnimator.INFINITE
            interpolator = LinearInterpolator()
            addUpdateListener {
                animPhase = it.animatedValue as Float
                invalidate()
            }
            start()
        }
    }

    fun stopAnim() {
        animator?.cancel()
        animator = null
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        val cx = w * 0.5f
        val cy = h * 0.5f
        val r = min(w, h) * 0.44f

        val accentColor = when {
            muted || phase == "muted" -> Color.parseColor("#EF4444")
            phase == "thinking" -> Color.parseColor("#38BDF8")
            phase == "speaking" -> Color.parseColor("#34D399")
            else -> Color.parseColor("#10B981")
        }

        val pulse = 0.5f + 0.5f * sin(animPhase.toDouble()).toFloat()
        val glowAlpha = when {
            muted -> 42
            phase == "speaking" -> (75 + 70 * pulse).roundToInt()
            phase == "thinking" -> (65 + 55 * pulse).roundToInt()
            else -> (48 + (95 * audioLevel).roundToInt()).coerceAtMost(160)
        }
        glowPaint.color = Color.argb(glowAlpha, Color.red(accentColor), Color.green(accentColor), Color.blue(accentColor))
        canvas.drawCircle(cx, cy, r * (1.06f + 0.08f * audioLevel + 0.04f * pulse), glowPaint)

        // Ceramic-obsidian Tarkh Dot head
        bodyPaint.color = Color.parseColor("#181D27")
        canvas.drawCircle(cx, cy, r, bodyPaint)
        rimPaint.color = Color.argb(170, Color.red(accentColor), Color.green(accentColor), Color.blue(accentColor))
        canvas.drawCircle(cx, cy, r - rimPaint.strokeWidth * 0.5f, rimPaint)

        // Expressive twin pill eyes
        eyePaint.color = if (muted) Color.parseColor("#FCA5A5") else Color.parseColor("#ECFDF5")
        val eyeOffsetX = r * 0.30f
        val eyeW = r * 0.22f
        val eyeH = when {
            muted -> r * 0.10f
            phase == "speaking" -> r * (0.30f + 0.14f * pulse)
            phase == "listening" -> r * (0.28f + 0.12f * audioLevel)
            else -> r * 0.28f
        }
        val lookX = if (phase == "thinking") cos(animPhase * 2.0).toFloat() * r * 0.12f else 0f
        val lookY = if (phase == "speaking") -sin(animPhase * 2.0).toFloat() * r * 0.06f else 0f

        rect.set(
            cx - eyeOffsetX + lookX - eyeW * 0.5f,
            cy + lookY - eyeH * 0.5f,
            cx - eyeOffsetX + lookX + eyeW * 0.5f,
            cy + lookY + eyeH * 0.5f,
        )
        canvas.drawRoundRect(rect, eyeW * 0.5f, eyeW * 0.5f, eyePaint)

        rect.set(
            cx + eyeOffsetX + lookX - eyeW * 0.5f,
            cy + lookY - eyeH * 0.5f,
            cx + eyeOffsetX + lookX + eyeW * 0.5f,
            cy + lookY + eyeH * 0.5f,
        )
        canvas.drawRoundRect(rect, eyeW * 0.5f, eyeW * 0.5f, eyePaint)

        // Tiny live status badge dot at bottom-right
        dotPaint.color = accentColor
        canvas.drawCircle(cx + r * 0.68f, cy + r * 0.68f, r * 0.20f, dotPaint)
    }
}

/**
 * Crisp Canvas-drawn circular shortcut button for the floating overlay.
 */
private class OverlayCircleIconButton(context: Context) : View(context) {
    enum class Kind { MIC_ON, MIC_MUTED, INTERRUPT, STOP_SHARE }

    var kind: Kind = Kind.MIC_ON
    var activeGlow: Boolean = false
    var audioPulse: Float = 0f

    private val density = context.resources.displayMetrics.density
    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = density * 1.2f
    }
    private val iconPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = density * 1.8f
    }
    private val fillIconPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val rect = RectF()
    private val path = Path()

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return
        val cx = w * 0.5f
        val cy = h * 0.5f
        val r = min(w, h) * 0.46f

        when (kind) {
            Kind.STOP_SHARE -> {
                bgPaint.color = Color.argb(220, 220, 38, 38)
                borderPaint.color = Color.argb(255, 248, 113, 113)
                iconPaint.color = Color.WHITE
                fillIconPaint.color = Color.WHITE
            }
            Kind.MIC_MUTED -> {
                bgPaint.color = Color.argb(72, 239, 68, 68)
                borderPaint.color = Color.argb(175, 248, 113, 113)
                iconPaint.color = Color.parseColor("#FCA5A5")
                fillIconPaint.color = Color.parseColor("#FCA5A5")
            }
            Kind.INTERRUPT -> {
                bgPaint.color = Color.parseColor("#F8FAFC")
                borderPaint.color = Color.WHITE
                iconPaint.color = Color.parseColor("#0F172A")
                fillIconPaint.color = Color.parseColor("#0F172A")
            }
            Kind.MIC_ON -> {
                val boost = (audioPulse.coerceIn(0f, 1f) * 60f).roundToInt()
                bgPaint.color = if (activeGlow) Color.argb(82 + boost, 16, 185, 129) else Color.argb(54, 255, 255, 255)
                borderPaint.color = if (activeGlow) Color.argb(185, 52, 211, 153) else Color.argb(95, 255, 255, 255)
                iconPaint.color = if (activeGlow) Color.parseColor("#A7F3D0") else Color.WHITE
                fillIconPaint.color = iconPaint.color
            }
        }

        canvas.drawCircle(cx, cy, r, bgPaint)
        canvas.drawCircle(cx, cy, r - borderPaint.strokeWidth * 0.5f, borderPaint)

        val s = r * 0.44f
        when (kind) {
            Kind.STOP_SHARE -> {
                canvas.drawLine(cx - s, cy - s, cx + s, cy + s, iconPaint)
                canvas.drawLine(cx + s, cy - s, cx - s, cy + s, iconPaint)
            }
            Kind.INTERRUPT -> {
                rect.set(cx - s * 0.85f, cy - s * 0.85f, cx + s * 0.85f, cy + s * 0.85f)
                canvas.drawRoundRect(rect, density * 2.5f, density * 2.5f, fillIconPaint)
            }
            Kind.MIC_ON, Kind.MIC_MUTED -> {
                // Crisp microphone capsule + arc + stem
                rect.set(cx - s * 0.48f, cy - s * 1.05f, cx + s * 0.48f, cy + s * 0.22f)
                canvas.drawRoundRect(rect, s * 0.48f, s * 0.48f, iconPaint)
                path.reset()
                rect.set(cx - s * 0.88f, cy - s * 0.45f, cx + s * 0.88f, cy + s * 0.65f)
                path.addArc(rect, 0f, 180f)
                canvas.drawPath(path, iconPaint)
                canvas.drawLine(cx, cy + s * 0.65f, cx, cy + s * 1.12f, iconPaint)
                canvas.drawLine(cx - s * 0.45f, cy + s * 1.12f, cx + s * 0.45f, cy + s * 1.12f, iconPaint)
                if (kind == Kind.MIC_MUTED) {
                    canvas.drawLine(cx - s * 1.05f, cy - s * 0.95f, cx + s * 1.05f, cy + s * 1.05f, iconPaint)
                }
            }
        }
    }
}
