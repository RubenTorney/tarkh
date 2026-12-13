import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../core/quanta_motion.dart';
import '../core/quanta_theme.dart';

/// Top clearance below the status bar (`SafeArea` top) so the toast sits
/// cleanly beneath the top app bar / header buttons without touching the
/// bottom chat composer, sheet actions, or message text.
const double kTarkhToastTopOffset = 56.0;

/// Default auto-dismiss duration for neutral feedback (e.g. "Cache cleared").
const Duration kTarkhToastDefaultDuration = Duration(milliseconds: 2200);

/// Default auto-dismiss duration for error toasts or toasts with an action.
const Duration kTarkhToastActionDuration = Duration(milliseconds: 3500);

class _ActiveTarkhToast {
  _ActiveTarkhToast(this.id, this.entry);

  final int id;
  final OverlayEntry entry;
}

_ActiveTarkhToast? _activeToast;
int _nextToastId = 0;

void _removeActiveToast(_ActiveTarkhToast target) {
  if (_activeToast?.id == target.id) {
    _activeToast = null;
  }
  if (target.entry.mounted) {
    target.entry.remove();
  }
}

/// Immediately dismisses any currently visible Tarkh toast overlay.
void dismissTarkhToast() {
  final current = _activeToast;
  if (current != null) {
    _removeActiveToast(current);
  }
}

/// Displays a compact, Swiss-monochrome, non-blocking toast anchored near the
/// top of the screen (`SafeArea` top + 56px).
///
/// - Never covers the bottom chat composer, send button, sheet action buttons,
///   or bottom message bubbles.
/// - Touches outside the pill pass directly through to the UI underneath.
/// - Tapping or swiping up on the pill dismisses it immediately.
/// - Replaces any active toast immediately (zero queuing pile-ups).
void showTarkhToast(
  BuildContext context,
  String message, {
  String? actionLabel,
  VoidCallback? onAction,
  bool isError = false,
  Duration? duration,
}) {
  final trimmed = message.trim();
  if (trimmed.isEmpty || !context.mounted) return;

  final overlay = Overlay.maybeOf(context, rootOverlay: true);
  if (overlay == null) return;

  final hasAction =
      actionLabel != null && actionLabel.trim().isNotEmpty && onAction != null;
  final effectiveDuration =
      duration ??
      (isError || hasAction
          ? kTarkhToastActionDuration
          : kTarkhToastDefaultDuration);
  final capturedTheme = Theme.of(context);
  final capturedDirection = Directionality.of(context);

  // Immediately replace any existing toast so notifications never stack/queue.
  dismissTarkhToast();

  final id = ++_nextToastId;
  late final _ActiveTarkhToast handle;
  final entry = OverlayEntry(
    builder: (overlayContext) => _TarkhToastOverlay(
      key: ValueKey<int>(id),
      id: id,
      message: trimmed,
      actionLabel: hasAction ? actionLabel.trim() : null,
      onAction: hasAction ? onAction : null,
      isError: isError,
      duration: effectiveDuration,
      theme: capturedTheme,
      textDirection: capturedDirection,
      onRemoved: () => _removeActiveToast(handle),
      onDisposed: () {
        if (_activeToast?.id == id) {
          _activeToast = null;
        }
      },
    ),
  );

  handle = _ActiveTarkhToast(id, entry);
  _activeToast = handle;
  overlay.insert(entry);
}

class _TarkhToastOverlay extends StatefulWidget {
  const _TarkhToastOverlay({
    super.key,
    required this.id,
    required this.message,
    required this.isError,
    required this.duration,
    required this.theme,
    required this.textDirection,
    required this.onRemoved,
    required this.onDisposed,
    this.actionLabel,
    this.onAction,
  });

  final int id;
  final String message;
  final String? actionLabel;
  final VoidCallback? onAction;
  final bool isError;
  final Duration duration;
  final ThemeData theme;
  final TextDirection textDirection;
  final VoidCallback onRemoved;
  final VoidCallback onDisposed;

  @override
  State<_TarkhToastOverlay> createState() => _TarkhToastOverlayState();
}

class _TarkhToastOverlayState extends State<_TarkhToastOverlay>
    with SingleTickerProviderStateMixin {
  late final AnimationController _animCtrl;
  late final Animation<double> _opacity;
  late final Animation<double> _slideY;
  Timer? _autoDismissTimer;
  bool _dismissing = false;
  double _dragOffsetY = 0.0;

  @override
  void initState() {
    super.initState();
    _animCtrl = AnimationController(
      vsync: this,
      duration: QuantaMotion.fast,
      reverseDuration: QuantaMotion.micro,
    );
    final curved = CurvedAnimation(
      parent: _animCtrl,
      curve: QuantaMotion.spring,
      reverseCurve: Curves.easeInCubic,
    );
    _opacity = Tween<double>(begin: 0.0, end: 1.0).animate(
      CurvedAnimation(
        parent: _animCtrl,
        curve: const Interval(0.0, 0.85, curve: Curves.easeOut),
        reverseCurve: Curves.easeIn,
      ),
    );
    _slideY = Tween<double>(begin: -14.0, end: 0.0).animate(curved);
    _animCtrl.forward();
    _autoDismissTimer = Timer(widget.duration, _dismiss);
  }

  @override
  void dispose() {
    _autoDismissTimer?.cancel();
    _autoDismissTimer = null;
    _animCtrl.dispose();
    widget.onDisposed();
    super.dispose();
  }

  void _dismiss({bool immediate = false}) {
    if (_dismissing) return;
    _dismissing = true;
    _autoDismissTimer?.cancel();
    _autoDismissTimer = null;
    if (!mounted) {
      widget.onRemoved();
      return;
    }
    final reduceMotion = MediaQuery.maybeDisableAnimationsOf(context) ?? false;
    if (immediate || reduceMotion) {
      widget.onRemoved();
      return;
    }
    _animCtrl.reverse().whenComplete(() {
      widget.onRemoved();
    });
  }

  void _handleActionTap() {
    HapticFeedback.selectionClick();
    final action = widget.onAction;
    _dismiss();
    action?.call();
  }

  void _onVerticalDragUpdate(DragUpdateDetails details) {
    if (_dismissing) return;
    setState(() {
      _dragOffsetY = (_dragOffsetY + details.delta.dy).clamp(-72.0, 6.0);
    });
  }

  void _onVerticalDragEnd(DragEndDetails details) {
    if (_dismissing) return;
    final velocity = details.primaryVelocity ?? 0.0;
    if (_dragOffsetY <= -16.0 || velocity < -220.0) {
      _dismiss();
    } else if (_dragOffsetY != 0.0) {
      setState(() => _dragOffsetY = 0.0);
    }
  }

  void _onVerticalDragCancel() {
    if (!_dismissing && _dragOffsetY != 0.0) {
      setState(() => _dragOffsetY = 0.0);
    }
  }

  @override
  Widget build(BuildContext context) {
    final safeTop = MediaQuery.paddingOf(context).top;
    final reduceMotion = MediaQuery.maybeDisableAnimationsOf(context) ?? false;
    final theme = widget.theme;
    final isDark = theme.brightness == Brightness.dark;
    final qc = theme.extension<QuantaColors>();

    // Strict Swiss-monochrome toast surface: crisp obsidian pill on light
    // paper and lifted graphite pill on obsidian dark mode, with surgical
    // muted-green / high-contrast error accents.
    final bgColor = isDark
        ? const Color(0xFF202025)
        : const Color(0xFF141417);
    const fgColor = Color(0xFFFAFAFA);
    final errAccent = isDark
        ? (qc?.err ?? const Color(0xFFEF4444))
        : const Color(0xFFF87171);
    final borderColor = widget.isError
        ? errAccent.withValues(alpha: isDark ? 0.65 : 0.58)
        : (isDark ? const Color(0xFF3F3F46) : const Color(0xFF2E2E34));
    const neutralDotColor = Color(0xFF74C69D);

    final pill = Semantics(
      liveRegion: true,
      container: true,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: _dismiss,
        onVerticalDragUpdate: _onVerticalDragUpdate,
        onVerticalDragEnd: _onVerticalDragEnd,
        onVerticalDragCancel: _onVerticalDragCancel,
        child: Material(
          key: const Key('tarkh_toast_pill'),
          color: Colors.transparent,
          child: Container(
            padding: EdgeInsetsDirectional.fromSTEB(
              13,
              9,
              widget.actionLabel != null ? 8 : 13,
              9,
            ),
            decoration: BoxDecoration(
              color: bgColor,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: borderColor, width: isDark ? 1.0 : 0.9),
              boxShadow: [
                BoxShadow(
                  color: Colors.black.withValues(alpha: isDark ? 0.44 : 0.16),
                  blurRadius: isDark ? 20 : 16,
                  spreadRadius: -2,
                  offset: const Offset(0, 6),
                ),
              ],
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                if (widget.isError)
                  Icon(
                    Icons.error_outline_rounded,
                    size: 15,
                    color: errAccent,
                  )
                else
                  Container(
                    width: 6,
                    height: 6,
                    decoration: const BoxDecoration(
                      color: neutralDotColor,
                      shape: BoxShape.circle,
                    ),
                  ),
                const SizedBox(width: 9),
                Flexible(
                  child: Text(
                    widget.message,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                      color: fgColor,
                      fontSize: 13,
                      fontWeight: FontWeight.w500,
                      height: 1.32,
                      letterSpacing: -0.1,
                      decoration: TextDecoration.none,
                    ),
                  ),
                ),
                if (widget.actionLabel != null && widget.onAction != null) ...[
                  const SizedBox(width: 8),
                  Semantics(
                    button: true,
                    label: widget.actionLabel,
                    child: Material(
                      color: Colors.white.withValues(alpha: 0.14),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(8),
                        side: BorderSide(
                          color: Colors.white.withValues(alpha: 0.22),
                          width: 0.8,
                        ),
                      ),
                      clipBehavior: Clip.antiAlias,
                      child: InkWell(
                        key: const Key('tarkh_toast_action_btn'),
                        onTap: _handleActionTap,
                        child: ConstrainedBox(
                          constraints: const BoxConstraints(
                            minHeight: 30,
                            maxWidth: 128,
                          ),
                          child: Padding(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 10,
                              vertical: 5,
                            ),
                            child: Center(
                              widthFactor: 1,
                              child: Text(
                                widget.actionLabel!,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: const TextStyle(
                                  color: fgColor,
                                  fontSize: 12.5,
                                  fontWeight: FontWeight.w700,
                                  letterSpacing: -0.1,
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    );

    final animatedPill = reduceMotion
        ? Transform.translate(offset: Offset(0, _dragOffsetY), child: pill)
        : AnimatedBuilder(
            animation: _animCtrl,
            child: pill,
            builder: (context, child) => Opacity(
              opacity: _opacity.value.clamp(0.0, 1.0),
              child: Transform.translate(
                offset: Offset(0, _slideY.value + _dragOffsetY),
                child: child,
              ),
            ),
          );

    // Outer Stack + Positioned + Align have HitTestBehavior.deferToChild by
    // default, so ONLY the compact centered pill absorbs touches; the entire
    // surrounding screen (top bar, messages, bottom composer, sheet buttons)
    // remains 100% interactive while the toast is displayed.
    return Directionality(
      textDirection: widget.textDirection,
      child: Theme(
        data: theme,
        child: Stack(
          children: [
            Positioned(
              top: safeTop + kTarkhToastTopOffset,
              left: 16,
              right: 16,
              child: Align(
                alignment: Alignment.topCenter,
                child: ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 340),
                  child: animatedPill,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
