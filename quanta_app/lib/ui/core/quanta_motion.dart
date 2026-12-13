import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../domain/models/app_language.dart';
import 'quanta_theme.dart';

/// Apple-calibrated motion primitives designed for 120Hz zero-jank rendering.
/// Every animation uses strictly GPU-composited Transform / Opacity layers.
class QuantaMotion {
  static const Curve spring = Cubic(0.22, 1.0, 0.36, 1.0);
  static const Curve snappy = Cubic(0.2, 0.0, 0.0, 1.0);
  static const Duration micro = Duration(milliseconds: 140);
  static const Duration fast = Duration(milliseconds: 200);
  static const Duration medium = Duration(milliseconds: 280);
  static const Duration sheetIn = Duration(milliseconds: 340);
  static const Duration sheetOut = Duration(milliseconds: 240);

  static const AnimationStyle sheetStyle = AnimationStyle(
    duration: sheetIn,
    reverseDuration: sheetOut,
    curve: spring,
    reverseCurve: Curves.easeInCubic,
  );
}

/// Unified Apple-grade modal bottom sheet with spring curve, crisp hairline
/// border, refined drag pill, and live theme reactivity (Light / Dark / System).
Future<T?> showQuantaModalSheet<T>({
  required BuildContext context,
  required WidgetBuilder builder,
  bool isScrollControlled = true,
  bool showDragHandle = true,
  Color? backgroundColor,
}) {
  return showModalBottomSheet<T>(
    context: context,
    isScrollControlled: isScrollControlled,
    showDragHandle: false,
    useSafeArea: true,
    backgroundColor: backgroundColor,
    elevation: 0,
    barrierColor: Colors.black.withValues(alpha: 0.48),
    sheetAnimationStyle: QuantaMotion.sheetStyle,
    clipBehavior: Clip.antiAlias,
    builder: (ctx) {
      final theme = Theme.of(ctx);
      final qc = theme.extension<QuantaColors>();
      final bg =
          backgroundColor ??
          theme.bottomSheetTheme.modalBackgroundColor ??
          theme.bottomSheetTheme.backgroundColor ??
          theme.colorScheme.surfaceContainerLow;
      final borderColor = (qc?.border ?? theme.dividerColor).withValues(
        alpha: 0.85,
      );
      final pillColor = (qc?.mutedText ?? theme.colorScheme.onSurfaceVariant)
          .withValues(alpha: 0.36);

      return Material(
        color: bg,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: const BorderRadius.vertical(top: Radius.circular(28)),
          side: BorderSide(color: borderColor, width: 0.8),
        ),
        clipBehavior: Clip.antiAlias,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (showDragHandle)
              Padding(
                padding: const EdgeInsets.only(top: 10, bottom: 6),
                child: Container(
                  width: 38,
                  height: 4.5,
                  decoration: BoxDecoration(
                    color: pillColor,
                    borderRadius: BorderRadius.circular(99),
                  ),
                ),
              ),
            Flexible(child: builder(ctx)),
          ],
        ),
      );
    },
  );
}

/// Tactile Apple-style press-down spring micro-interaction with built-in button semantics.
class QuantaPressScale extends StatefulWidget {
  const QuantaPressScale({
    super.key,
    required this.child,
    this.onTap,
    this.onLongPress,
    this.scale = 0.968,
    this.haptic = false,
    this.semanticLabel,
    this.semanticSelected,
    this.semanticToggled,
    this.excludeSemantics = false,
  });

  final Widget child;
  final VoidCallback? onTap;
  final VoidCallback? onLongPress;
  final double scale;
  final bool haptic;
  final String? semanticLabel;
  final bool? semanticSelected;
  final bool? semanticToggled;
  final bool excludeSemantics;

  @override
  State<QuantaPressScale> createState() => _QuantaPressScaleState();
}

class _QuantaPressScaleState extends State<QuantaPressScale> {
  bool _pressed = false;

  void _setPressed(bool value) {
    if (_pressed == value) return;
    setState(() => _pressed = value);
  }

  @override
  Widget build(BuildContext context) {
    final enabled = widget.onTap != null || widget.onLongPress != null;
    return Semantics(
      button: true,
      enabled: enabled,
      selected: widget.semanticSelected,
      toggled: widget.semanticToggled,
      label: widget.semanticLabel,
      excludeSemantics: widget.excludeSemantics,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTapDown: enabled ? (_) => _setPressed(true) : null,
        onTapUp: enabled ? (_) => _setPressed(false) : null,
        onTapCancel: enabled ? () => _setPressed(false) : null,
        onTap: widget.onTap == null
            ? null
            : () {
                if (widget.haptic) HapticFeedback.selectionClick();
                widget.onTap!();
              },
        onLongPress: widget.onLongPress,
        child: AnimatedScale(
          scale: _pressed ? widget.scale : 1.0,
          duration: _pressed
              ? const Duration(milliseconds: 90)
              : QuantaMotion.fast,
          curve: _pressed ? Curves.easeOutCubic : QuantaMotion.spring,
          child: widget.child,
        ),
      ),
    );
  }
}

/// GPU-composited staggered entrance (subtle translateY + fade).
/// Automatically respects OS reduced-motion preferences.
class QuantaEntrance extends StatefulWidget {
  const QuantaEntrance({
    super.key,
    required this.child,
    this.delay = Duration.zero,
    this.duration = QuantaMotion.medium,
    this.offsetY = 10,
    this.animate = true,
  });

  final Widget child;
  final Duration delay;
  final Duration duration;
  final double offsetY;
  final bool animate;

  @override
  State<QuantaEntrance> createState() => _QuantaEntranceState();
}

class _QuantaEntranceState extends State<QuantaEntrance>
    with SingleTickerProviderStateMixin {
  late final AnimationController _ctrl;
  late final Animation<double> _opacity;
  late final Animation<double> _dy;
  Timer? _timer;

  @override
  void initState() {
    super.initState();
    _ctrl = AnimationController(vsync: this, duration: widget.duration);
    final curved = CurvedAnimation(parent: _ctrl, curve: QuantaMotion.spring);
    _opacity = Tween<double>(begin: 0, end: 1).animate(
      CurvedAnimation(
        parent: _ctrl,
        curve: const Interval(0, 0.78, curve: Curves.easeOut),
      ),
    );
    _dy = Tween<double>(begin: widget.offsetY, end: 0).animate(curved);
    if (!widget.animate) {
      _ctrl.value = 1;
    } else if (widget.delay == Duration.zero) {
      _ctrl.forward();
    } else {
      _timer = Timer(widget.delay, () {
        if (mounted) _ctrl.forward();
      });
    }
  }

  @override
  void dispose() {
    _timer?.cancel();
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!widget.animate || MediaQuery.disableAnimationsOf(context)) {
      return widget.child;
    }
    return AnimatedBuilder(
      animation: _ctrl,
      child: widget.child,
      builder: (context, child) => Opacity(
        opacity: _opacity.value,
        child: Transform.translate(
          offset: Offset(0, _dy.value),
          child: child,
        ),
      ),
    );
  }
}

/// Subtle breathing monochrome cursor dot shown during live token streaming.
class QuantaStreamingCursor extends StatefulWidget {
  const QuantaStreamingCursor({super.key, this.color, this.size = 7});

  final Color? color;
  final double size;

  @override
  State<QuantaStreamingCursor> createState() => _QuantaStreamingCursorState();
}

class _QuantaStreamingCursorState extends State<QuantaStreamingCursor>
    with SingleTickerProviderStateMixin {
  late final AnimationController _ctrl;

  @override
  void initState() {
    super.initState();
    _ctrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 950),
    )..repeat(reverse: true);
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final c = widget.color ?? Theme.of(context).colorScheme.primary;
    return AnimatedBuilder(
      animation: _ctrl,
      builder: (context, _) {
        final t = Curves.easeInOut.transform(_ctrl.value);
        return Transform.scale(
          scale: 0.78 + 0.28 * t,
          child: Opacity(
            opacity: 0.35 + 0.65 * t,
            child: Container(
              width: widget.size,
              height: widget.size,
              decoration: BoxDecoration(
                color: c,
                shape: BoxShape.circle,
              ),
            ),
          ),
        );
      },
    );
  }
}

/// Crisp Apple-style rounded sheet header with bold tight title and subtle close pill.
class QuantaSheetHeader extends StatelessWidget {
  const QuantaSheetHeader({
    super.key,
    required this.title,
    this.subtitle,
    this.trailing,
    this.closeTooltip = 'Close',
  });

  final String title;
  final String? subtitle;
  final Widget? trailing;
  final String closeTooltip;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final mutedText = qc?.mutedText ?? theme.colorScheme.onSurfaceVariant;
    final surfaceMuted = qc?.surfaceMuted ?? theme.colorScheme.surfaceContainer;
    final border = qc?.border ?? theme.dividerColor;
    return Row(
      children: [
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                title,
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 20,
                  fontWeight: FontWeight.w700,
                  letterSpacing: -0.45,
                  color: theme.colorScheme.onSurface,
                ),
              ),
              if (subtitle != null) ...[
                const SizedBox(height: 2),
                Text(
                  subtitle!,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(fontSize: 12.5, color: mutedText),
                ),
              ],
            ],
          ),
        ),
        if (trailing != null) ...[trailing!, const SizedBox(width: 6)],
        QuantaPressScale(
          haptic: true,
          semanticLabel: closeTooltip,
          onTap: () => Navigator.pop(context),
          child: Tooltip(
            message: closeTooltip,
            child: SizedBox(
              width: 44,
              height: 44,
              child: Center(
                child: Container(
                  width: 32,
                  height: 32,
                  decoration: BoxDecoration(
                    color: surfaceMuted,
                    shape: BoxShape.circle,
                    border: Border.all(color: border.withValues(alpha: 0.7)),
                  ),
                  child: Icon(
                    Icons.close_rounded,
                    size: 17,
                    color: mutedText,
                  ),
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

/// Full-screen Apple Photos-style pinch-to-zoom lightbox for attached / sent photos.
Future<void> showQuantaPhotoLightbox({
  required BuildContext context,
  required Uint8List bytes,
  required String title,
  required String subtitle,
  String? heroTag,
}) {
  return Navigator.of(context).push<void>(
    PageRouteBuilder<void>(
      opaque: false,
      barrierDismissible: true,
      barrierColor: Colors.black.withValues(alpha: 0.92),
      transitionDuration: QuantaMotion.medium,
      reverseTransitionDuration: QuantaMotion.fast,
      pageBuilder: (ctx, anim, _) => FadeTransition(
        opacity: CurvedAnimation(parent: anim, curve: Curves.easeOut),
        child: Scaffold(
          backgroundColor: Colors.transparent,
          body: SafeArea(
            child: Stack(
              children: [
                Center(
                  child: InteractiveViewer(
                    minScale: 0.85,
                    maxScale: 4.5,
                    child: heroTag != null
                        ? Hero(
                            tag: heroTag,
                            child: ClipRRect(
                              borderRadius: BorderRadius.circular(14),
                              child: Image.memory(bytes, fit: BoxFit.contain),
                            ),
                          )
                        : ClipRRect(
                            borderRadius: BorderRadius.circular(14),
                            child: Image.memory(bytes, fit: BoxFit.contain),
                          ),
                  ),
                ),
                Positioned(
                  top: 12,
                  left: 16,
                  right: 16,
                  child: Row(
                    children: [
                      Expanded(
                        child: Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 12,
                            vertical: 7,
                          ),
                          decoration: BoxDecoration(
                            color: const Color(0xFF18181B).withValues(alpha: 0.86),
                            borderRadius: BorderRadius.circular(99),
                            border: Border.all(
                              color: Colors.white.withValues(alpha: 0.14),
                            ),
                          ),
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              const Icon(
                                Icons.image_outlined,
                                size: 15,
                                color: Color(0xFFFAFAFA),
                              ),
                              const SizedBox(width: 8),
                              Flexible(
                                child: Text(
                                  title,
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: const TextStyle(
                                    color: Color(0xFFFAFAFA),
                                    fontSize: 12.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                              ),
                              if (subtitle.isNotEmpty) ...[
                                const SizedBox(width: 8),
                                Text(
                                  subtitle,
                                  style: TextStyle(
                                    fontFamily: 'monospace',
                                    fontSize: 12,
                                    color: Colors.white.withValues(alpha: 0.65),
                                  ),
                                ),
                              ],
                            ],
                          ),
                        ),
                      ),
                      const SizedBox(width: 10),
                      QuantaPressScale(
                        haptic: true,
                        semanticLabel: 'Close',
                        excludeSemantics: true,
                        onTap: () => Navigator.pop(ctx),
                        child: Container(
                          width: 38,
                          height: 38,
                          decoration: BoxDecoration(
                            color: const Color(0xFF18181B).withValues(alpha: 0.88),
                            shape: BoxShape.circle,
                            border: Border.all(
                              color: Colors.white.withValues(alpha: 0.16),
                            ),
                          ),
                          child: const Icon(
                            Icons.close_rounded,
                            size: 20,
                            color: Color(0xFFFAFAFA),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    ),
  );
}

String formatCompactBytes(int bytes) {
  if (bytes < 1024) return '$bytes B';
  if (bytes < 1024 * 1024) return '${(bytes / 1024).round()} KB';
  if (bytes < 1024 * 1024 * 1024) {
    return '${(bytes / (1024 * 1024)).toStringAsFixed(1)} MB';
  }
  return '${(bytes / (1024 * 1024 * 1024)).toStringAsFixed(2)} GB';
}

String formatStorageFreeGb(int availableBytes, AppLanguage lang) {
  final gb = availableBytes / 1073741824.0;
  final numStr = gb >= 100 ? gb.toStringAsFixed(0) : gb.toStringAsFixed(1);
  return lang.text(
    '$numStr GB free',
    '${numStr.replaceAll('.', ',')} Go libres',
  );
}

String formatTransferSpeed(double bytesPerSecond, AppLanguage lang) {
  final mbps = bytesPerSecond / (1024.0 * 1024.0);
  if (mbps < 1.0) {
    final kbps = (bytesPerSecond / 1024.0).round();
    return lang.text('$kbps KB/s', '$kbps Ko/s');
  }
  final numStr = mbps >= 100
      ? mbps.toStringAsFixed(0)
      : mbps.toStringAsFixed(1);
  return lang.text(
    '$numStr MB/s',
    '${numStr.replaceAll('.', ',')} Mo/s',
  );
}

String formatEtaDuration(int seconds, AppLanguage lang) {
  if (seconds < 0) return '';
  if (seconds < 60) {
    return lang.text('${seconds}s left', '${seconds}s');
  }
  final mins = seconds ~/ 60;
  final secs = seconds % 60;
  if (mins < 60) {
    return secs > 0
        ? lang.text('${mins}m ${secs}s left', '${mins}m ${secs}s')
        : lang.text('${mins}m left', '${mins}m');
  }
  final hrs = mins ~/ 60;
  final remMins = mins % 60;
  return lang.text('${hrs}h ${remMins}m left', '${hrs}h ${remMins}m');
}
