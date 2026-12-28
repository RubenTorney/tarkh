import 'dart:async';

import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../domain/models/app_language.dart';
import 'quanta_motion.dart';
import 'quanta_theme.dart';

typedef CitationSourceRef = ({String title, String domain, String url});

class QuantaMarkdownView extends StatefulWidget {
  const QuantaMarkdownView({
    super.key,
    required this.text,
    this.isStreaming = false,
    this.onExportCode,
    this.onOpenUrl,
    this.citationSources = const {},
  });

  final String text;
  final bool isStreaming;
  final void Function(String language, String code)? onExportCode;
  final void Function(String url, {String? title})? onOpenUrl;
  final Map<int, CitationSourceRef> citationSources;

  @override
  State<QuantaMarkdownView> createState() => _QuantaMarkdownViewState();
}

class _QuantaMarkdownViewState extends State<QuantaMarkdownView> {
  final List<TapGestureRecognizer> _tapRecognizers = [];
  String? _cachedText;
  List<_Block> _cachedBlocks = const [];

  void _clearRecognizers() {
    for (final r in _tapRecognizers) {
      r.dispose();
    }
    _tapRecognizers.clear();
  }

  TapGestureRecognizer _registerTap(VoidCallback onTap) {
    final rec = TapGestureRecognizer()..onTap = onTap;
    _tapRecognizers.add(rec);
    return rec;
  }

  @override
  void dispose() {
    _clearRecognizers();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    _clearRecognizers();
    if (_cachedText != widget.text) {
      _cachedText = widget.text;
      _cachedBlocks = _parseBlocks(widget.text);
    }
    final blocks = _cachedBlocks;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        for (var i = 0; i < blocks.length; i++) ...[
          if (i > 0)
            SizedBox(
              height: blocks[i] is _HeadingBlock
                  ? 14
                  : blocks[i] is _CodeBlock || blocks[i] is _TableBlock
                      ? 12
                      : 9,
            ),
          _StreamingBlockShell(
            key: ValueKey('blk_${i}_${blocks[i].runtimeType}'),
            animate: widget.isStreaming,
            child: _buildBlock(
              context,
              blocks[i],
              isTail: widget.isStreaming && i == blocks.length - 1,
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildBlock(BuildContext context, _Block block, {required bool isTail}) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final baseStyle = Theme.of(context).textTheme.bodyMedium?.copyWith(
          height: 1.58,
          fontSize: 15.5,
          letterSpacing: -0.05,
          color: scheme.onSurface,
        );

    return switch (block) {
      _CodeBlock(:final language, :final code) => _CodeCard(
          language: language,
          code: code,
          isStreaming: isTail,
          onExportCode: widget.onExportCode,
        ),
      _RuleBlock() => Padding(
          padding: const EdgeInsets.symmetric(vertical: 4),
          child: Container(
            height: 0.8,
            color: qc.border.withValues(alpha: 0.8),
          ),
        ),
      _TableBlock(:final headers, :final rows) => SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: Container(
            decoration: BoxDecoration(
              color: qc.surfaceElevated,
              border: Border.all(color: qc.border),
              borderRadius: BorderRadius.circular(12),
            ),
            clipBehavior: Clip.antiAlias,
            child: Table(
              defaultColumnWidth: const IntrinsicColumnWidth(),
              border: TableBorder.symmetric(
                inside: BorderSide(color: qc.border.withValues(alpha: 0.75), width: 0.7),
              ),
              children: [
                TableRow(
                  decoration: BoxDecoration(color: qc.surfaceMuted),
                  children: [
                    for (final cell in headers)
                      Padding(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 12,
                          vertical: 8,
                        ),
                        child: Text.rich(
                          _parseInline(cell, context),
                          style: baseStyle?.copyWith(
                            fontWeight: FontWeight.w700,
                            fontSize: 13,
                            height: 1.35,
                          ),
                        ),
                      ),
                  ],
                ),
                for (var r = 0; r < rows.length; r++)
                  TableRow(
                    decoration: r.isOdd
                        ? BoxDecoration(color: qc.surfaceMuted.withValues(alpha: 0.36))
                        : null,
                    children: [
                      for (var c = 0; c < headers.length; c++)
                        Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 12,
                            vertical: 7,
                          ),
                          child: Text.rich(
                            _parseInline(
                              c < rows[r].length ? rows[r][c] : '',
                              context,
                            ),
                            style: baseStyle?.copyWith(
                              fontSize: 13.5,
                              height: 1.4,
                            ),
                          ),
                        ),
                    ],
                  ),
              ],
            ),
          ),
        ),
      _HeadingBlock(:final level, :final text) => Text.rich(
          TextSpan(
            children: [
              _parseInline(text, context),
              if (isTail) _cursorSpan(context),
            ],
          ),
          style: baseStyle?.copyWith(
            fontWeight: FontWeight.w700,
            height: 1.28,
            letterSpacing: level == 1
                ? -0.55
                : level == 2
                    ? -0.35
                    : -0.2,
            fontSize: level == 1
                ? 20.5
                : level == 2
                    ? 17.5
                    : level == 3
                        ? 16
                        : 15,
          ),
        ),
      _QuoteBlock(:final text) => Container(
          width: double.infinity,
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
          decoration: BoxDecoration(
            color: qc.surfaceMuted.withValues(alpha: 0.72),
            borderRadius: const BorderRadius.only(
              topRight: Radius.circular(12),
              bottomRight: Radius.circular(12),
            ),
            border: Border(
              left: BorderSide(
                color: scheme.primary.withValues(alpha: 0.78),
                width: 3,
              ),
            ),
          ),
          child: Text.rich(
            TextSpan(
              children: [
                _parseInline(text, context),
                if (isTail) _cursorSpan(context),
              ],
            ),
            style: baseStyle?.copyWith(
              color: scheme.onSurface.withValues(alpha: 0.88),
            ),
          ),
        ),
      _ListBlock(:final items, :final ordered, :final startNumber) => Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            for (var idx = 0; idx < items.length; idx++)
              Padding(
                padding: EdgeInsets.only(bottom: idx + 1 < items.length ? 6 : 0),
                child: _buildListItem(
                  context,
                  items[idx],
                  number: startNumber + idx,
                  ordered: ordered,
                  baseStyle: baseStyle,
                  isTail: isTail && idx == items.length - 1,
                ),
              ),
          ],
        ),
      _ParagraphBlock(:final text) => isTail
          ? _StreamingParagraph(
              text: text,
              baseStyle: baseStyle,
              inlineBuilder: (s) => _parseInline(s, context),
              cursorSpan: _cursorSpan(context),
            )
          : SelectableText.rich(
              _parseInline(text, context),
              style: baseStyle,
            ),
    };
  }

  Widget _buildListItem(
    BuildContext context,
    String item, {
    required int number,
    required bool ordered,
    required TextStyle? baseStyle,
    required bool isTail,
  }) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final checked = item.startsWith('[x] ') || item.startsWith('[X] ');
    final unchecked = item.startsWith('[ ] ');
    final body = (checked || unchecked) ? item.substring(4) : item;
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        ConstrainedBox(
          constraints: const BoxConstraints(minWidth: 26),
          child: Padding(
            padding: const EdgeInsets.only(right: 4),
            child: checked || unchecked
                ? Padding(
                    padding: const EdgeInsets.only(top: 3),
                    child: Icon(
                      checked
                          ? Icons.check_box_rounded
                          : Icons.check_box_outline_blank_rounded,
                      size: 16,
                      color: checked ? qc.ok : qc.mutedText,
                    ),
                  )
                : Text(
                    ordered ? '$number.' : '•',
                    style: baseStyle?.copyWith(
                      color: qc.mutedText,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
          ),
        ),
        Expanded(
          child: Text.rich(
            TextSpan(
              children: [
                _parseInline(body, context),
                if (isTail) _cursorSpan(context),
              ],
            ),
            style: baseStyle,
          ),
        ),
      ],
    );
  }

  WidgetSpan _cursorSpan(BuildContext context) => WidgetSpan(
        alignment: PlaceholderAlignment.middle,
        child: Padding(
          padding: const EdgeInsets.only(left: 5),
          child: QuantaStreamingCursor(
            color: Theme.of(context).colorScheme.primary,
            size: 7.5,
          ),
        ),
      );

  static final RegExp _inlinePattern = RegExp(
    r'(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\(https?://[^\s)]+\)|https?://[^\s<>\[\]()]+|\[\d{1,2}\])',
  );

  static String _trimUrlTrail(String raw) {
    var end = raw.length;
    while (end > 0) {
      final ch = raw[end - 1];
      if (ch == '.' || ch == ',' || ch == ';' || ch == ':' || ch == '!' || ch == '?' || ch == ')' || ch == ']') {
        end--;
      } else {
        break;
      }
    }
    return raw.substring(0, end);
  }

  TextSpan _parseInline(String line, BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final primary = Theme.of(context).colorScheme.primary;
    final spans = <InlineSpan>[];
    var cursor = 0;

    for (final match in _inlinePattern.allMatches(line)) {
      if (match.start > cursor) {
        spans.add(TextSpan(text: line.substring(cursor, match.start)));
      }
      final token = match.group(0)!;
      if (token.startsWith('**') && token.endsWith('**')) {
        spans.add(
          TextSpan(
            text: token.substring(2, token.length - 2),
            style: const TextStyle(fontWeight: FontWeight.w700),
          ),
        );
      } else if (token.startsWith('*') && token.endsWith('*')) {
        spans.add(
          TextSpan(
            text: token.substring(1, token.length - 1),
            style: const TextStyle(fontStyle: FontStyle.italic),
          ),
        );
      } else if (token.startsWith('`') && token.endsWith('`')) {
        final code = token.substring(1, token.length - 1);
        spans.add(
          WidgetSpan(
            alignment: PlaceholderAlignment.baseline,
            baseline: TextBaseline.alphabetic,
            child: Container(
              margin: const EdgeInsets.symmetric(horizontal: 1.5),
              padding: const EdgeInsets.symmetric(horizontal: 5.5, vertical: 1),
              decoration: BoxDecoration(
                color: qc.surfaceMuted,
                borderRadius: BorderRadius.circular(6),
                border: Border.all(
                  color: qc.border.withValues(alpha: 0.75),
                  width: 0.7,
                ),
              ),
              child: Text(
                code,
                style: TextStyle(
                  fontFamily: 'monospace',
                  fontSize: 13,
                  height: 1.3,
                  color: Theme.of(context).colorScheme.onSurface,
                ),
              ),
            ),
          ),
        );
      } else if (token.startsWith('[') && token.contains('](')) {
        final closeBracket = token.indexOf('](');
        final label = token.substring(1, closeBracket);
        final url = token.substring(closeBracket + 2, token.length - 1).trim();
        final openCb = widget.onOpenUrl;
        spans.add(
          TextSpan(
            text: label,
            style: TextStyle(
              color: primary,
              decoration: TextDecoration.underline,
              decorationColor: primary.withValues(alpha: 0.55),
              fontWeight: FontWeight.w600,
            ),
            recognizer: openCb == null
                ? null
                : _registerTap(() {
                    HapticFeedback.selectionClick();
                    openCb(url, title: label);
                  }),
          ),
        );
      } else if (token.startsWith('http://') || token.startsWith('https://')) {
        final cleanUrl = _trimUrlTrail(token);
        final trailing = token.substring(cleanUrl.length);
        final openCb = widget.onOpenUrl;
        spans.add(
          TextSpan(
            text: cleanUrl,
            style: TextStyle(
              color: primary,
              decoration: TextDecoration.underline,
              decorationColor: primary.withValues(alpha: 0.55),
              fontWeight: FontWeight.w500,
            ),
            recognizer: openCb == null
                ? null
                : _registerTap(() {
                    HapticFeedback.selectionClick();
                    openCb(cleanUrl);
                  }),
          ),
        );
        if (trailing.isNotEmpty) {
          spans.add(TextSpan(text: trailing));
        }
      } else if (token.startsWith('[') && token.endsWith(']')) {
        final num = int.tryParse(token.substring(1, token.length - 1));
        final src = num != null ? widget.citationSources[num] : null;
        final openCb = widget.onOpenUrl;
        if (src != null && openCb != null) {
          spans.add(
            WidgetSpan(
              alignment: PlaceholderAlignment.middle,
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 2),
                child: InkWell(
                  borderRadius: BorderRadius.circular(6),
                  onTap: () {
                    HapticFeedback.selectionClick();
                    openCb(src.url, title: src.title);
                  },
                  child: Container(
                    padding: const EdgeInsets.symmetric(horizontal: 5.5, vertical: 1),
                    decoration: BoxDecoration(
                      color: primary.withValues(alpha: 0.13),
                      borderRadius: BorderRadius.circular(6),
                      border: Border.all(
                        color: primary.withValues(alpha: 0.35),
                        width: 0.7,
                      ),
                    ),
                    child: Text(
                      '$num',
                      style: TextStyle(
                        fontSize: 11.5,
                        height: 1.25,
                        fontWeight: FontWeight.w700,
                        color: primary,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          );
        } else {
          spans.add(TextSpan(text: token));
        }
      }
      cursor = match.end;
    }
    if (cursor < line.length) {
      spans.add(TextSpan(text: line.substring(cursor)));
    }
    return TextSpan(children: spans);
  }
}

/// Subtle one-shot block entrance during live streaming so newly formed
/// paragraphs, headings, and code blocks glide smoothly into place.
class _StreamingBlockShell extends StatefulWidget {
  const _StreamingBlockShell({
    super.key,
    required this.animate,
    required this.child,
  });

  final bool animate;
  final Widget child;

  @override
  State<_StreamingBlockShell> createState() => _StreamingBlockShellState();
}

class _StreamingBlockShellState extends State<_StreamingBlockShell>
    with SingleTickerProviderStateMixin {
  late final AnimationController _ctrl;

  @override
  void initState() {
    super.initState();
    _ctrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 220),
    );
    if (widget.animate) {
      _ctrl.forward();
    } else {
      _ctrl.value = 1.0;
    }
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!widget.animate || _ctrl.value == 1.0 || MediaQuery.disableAnimationsOf(context)) {
      return widget.child;
    }
    final curved = CurvedAnimation(parent: _ctrl, curve: QuantaMotion.spring);
    return AnimatedBuilder(
      animation: curved,
      child: widget.child,
      builder: (context, child) => Opacity(
        opacity: curved.value,
        child: Transform.translate(
          offset: Offset(0, 5 * (1 - curved.value)),
          child: child,
        ),
      ),
    );
  }
}

/// Silky trailing-chunk fade reveal during token streaming:
/// already-committed characters stay rock-solid at 100% opacity while each
/// newly arrived token span smoothly blooms from 0.25 -> 1.0 opacity.
class _StreamingParagraph extends StatefulWidget {
  const _StreamingParagraph({
    required this.text,
    required this.baseStyle,
    required this.inlineBuilder,
    required this.cursorSpan,
  });

  final String text;
  final TextStyle? baseStyle;
  final TextSpan Function(String) inlineBuilder;
  final WidgetSpan cursorSpan;

  @override
  State<_StreamingParagraph> createState() => _StreamingParagraphState();
}

class _StreamingParagraphState extends State<_StreamingParagraph>
    with SingleTickerProviderStateMixin {
  late final AnimationController _ctrl;
  int _stableLen = 0;

  @override
  void initState() {
    super.initState();
    _ctrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 170),
    )..value = 1.0;
    _stableLen = widget.text.length;
  }

  @override
  void didUpdateWidget(covariant _StreamingParagraph oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.text.length > oldWidget.text.length &&
        widget.text.startsWith(oldWidget.text)) {
      _stableLen = oldWidget.text.length;
      _ctrl.forward(from: 0.0);
    } else if (widget.text != oldWidget.text) {
      _stableLen = widget.text.length;
      _ctrl.value = 1.0;
    }
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final full = widget.text;
    final splitAt = _stableLen.clamp(0, full.length);
    final hasFreshTail = splitAt < full.length &&
        !MediaQuery.disableAnimationsOf(context);

    if (!hasFreshTail) {
      return Text.rich(
        TextSpan(
          children: [widget.inlineBuilder(full), widget.cursorSpan],
        ),
        style: widget.baseStyle,
      );
    }

    final prefix = full.substring(0, splitAt);
    final tail = full.substring(splitAt);
    final baseColor = widget.baseStyle?.color ??
        Theme.of(context).colorScheme.onSurface;
    // Build prefix inline spans ONCE per chunk (not on every 120 Hz animation tick!).
    final prefixSpan = prefix.isNotEmpty ? widget.inlineBuilder(prefix) : null;

    return AnimatedBuilder(
      animation: _ctrl,
      builder: (context, _) {
        final alpha = 0.28 + 0.72 * Curves.easeOutCubic.transform(_ctrl.value);
        return Text.rich(
          TextSpan(
            children: [
              ?prefixSpan,
              TextSpan(
                text: tail,
                style: TextStyle(color: baseColor.withValues(alpha: alpha)),
              ),
              widget.cursorSpan,
            ],
          ),
          style: widget.baseStyle,
        );
      },
    );
  }
}

class _CodeCard extends StatefulWidget {
  const _CodeCard({
    required this.language,
    required this.code,
    this.isStreaming = false,
    this.onExportCode,
  });

  final String language;
  final String code;
  final bool isStreaming;
  final void Function(String language, String code)? onExportCode;

  @override
  State<_CodeCard> createState() => _CodeCardState();
}

class _CodeCardState extends State<_CodeCard> {
  bool _copied = false;
  Timer? _resetTimer;

  @override
  void dispose() {
    _resetTimer?.cancel();
    super.dispose();
  }

  void _copyCode() {
    Clipboard.setData(ClipboardData(text: widget.code));
    HapticFeedback.lightImpact();
    _resetTimer?.cancel();
    setState(() => _copied = true);
    _resetTimer = Timer(const Duration(milliseconds: 1800), () {
      if (mounted) setState(() => _copied = false);
    });
  }

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final lineCount = widget.code.isEmpty ? 0 : widget.code.split('\n').length;
    return RepaintBoundary(
      child: Container(
        width: double.infinity,
        decoration: BoxDecoration(
          color: qc.codeBg,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: qc.border.withValues(alpha: 0.85)),
        ),
        clipBehavior: Clip.antiAlias,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              decoration: BoxDecoration(
                color: qc.codeHeaderBg,
                border: Border(
                  bottom: BorderSide(
                    color: Colors.white.withValues(alpha: 0.07),
                    width: 0.8,
                  ),
                ),
              ),
              child: Row(
                children: [
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 7,
                      vertical: 2,
                    ),
                    decoration: BoxDecoration(
                      color: Colors.white.withValues(alpha: 0.08),
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: Text(
                      widget.language.toLowerCase(),
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 12,
                        fontWeight: FontWeight.w600,
                        color: qc.codeText.withValues(alpha: 0.88),
                      ),
                    ),
                  ),
                  if (lineCount > 0) ...[
                    const SizedBox(width: 8),
                    Text(
                      '$lineCount L',
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 12,
                        color: qc.codeText.withValues(alpha: 0.45),
                      ),
                    ),
                  ],
                  const Spacer(),
                  if (widget.onExportCode != null) ...[
                    QuantaPressScale(
                      haptic: true,
                      semanticLabel: context.tr('Export code', 'Exporter le code'),
                      onTap: () =>
                          widget.onExportCode!(widget.language, widget.code),
                      child: Padding(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 8,
                          vertical: 3,
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(
                              Icons.ios_share_rounded,
                              size: 13,
                              color: qc.codeText.withValues(alpha: 0.8),
                            ),
                            const SizedBox(width: 4),
                            Text(
                              context.tr('Export', 'Exporter'),
                              style: TextStyle(
                                fontSize: 12,
                                fontWeight: FontWeight.w600,
                                color: qc.codeText.withValues(alpha: 0.86),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(width: 4),
                  ],
                  QuantaPressScale(
                    semanticLabel: _copied
                        ? context.tr('Copied', 'Copié')
                        : context.tr('Copy code', 'Copier le code'),
                    onTap: _copyCode,
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 3,
                      ),
                      decoration: BoxDecoration(
                        color: _copied
                            ? qc.ok.withValues(alpha: 0.22)
                            : Colors.white.withValues(alpha: 0.07),
                        borderRadius: BorderRadius.circular(7),
                      ),
                      child: AnimatedSwitcher(
                        duration: QuantaMotion.micro,
                        child: _copied
                            ? Row(
                                key: const ValueKey('copied'),
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Icon(
                                    Icons.check_rounded,
                                    size: 13,
                                    color: qc.ok,
                                  ),
                                  const SizedBox(width: 4),
                                  Text(
                                    context.tr('Copied', 'Copié'),
                                    style: TextStyle(
                                      fontSize: 12,
                                      fontWeight: FontWeight.w600,
                                      color: qc.ok,
                                    ),
                                  ),
                                ],
                              )
                            : Row(
                                key: const ValueKey('copy'),
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Icon(
                                    Icons.copy_rounded,
                                    size: 12.5,
                                    color: qc.codeText.withValues(alpha: 0.85),
                                  ),
                                  const SizedBox(width: 4),
                                  Text(
                                    context.tr('Copy', 'Copier'),
                                    style: TextStyle(
                                      fontSize: 12,
                                      fontWeight: FontWeight.w600,
                                      color: qc.codeText,
                                    ),
                                  ),
                                ],
                              ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
            Directionality(
              textDirection: TextDirection.ltr,
              child: SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                padding: const EdgeInsets.all(14),
                child: widget.isStreaming
                    ? Text(
                        widget.code,
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 12.7,
                          height: 1.5,
                          color: qc.codeText,
                        ),
                      )
                    : SelectableText(
                        widget.code,
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 12.7,
                          height: 1.5,
                          color: qc.codeText,
                        ),
                      ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

sealed class _Block {}

class _CodeBlock extends _Block {
  _CodeBlock(this.language, this.code);
  final String language;
  final String code;
}

class _HeadingBlock extends _Block {
  _HeadingBlock(this.level, this.text);
  final int level;
  final String text;
}

class _RuleBlock extends _Block {
  _RuleBlock();
}

class _QuoteBlock extends _Block {
  _QuoteBlock(this.text);
  final String text;
}

class _ListBlock extends _Block {
  _ListBlock(this.items, {required this.ordered, this.startNumber = 1});
  final List<String> items;
  final bool ordered;
  final int startNumber;
}

class _TableBlock extends _Block {
  _TableBlock(this.headers, this.rows);
  final List<String> headers;
  final List<List<String>> rows;
}

class _ParagraphBlock extends _Block {
  _ParagraphBlock(this.text);
  final String text;
}

final RegExp _mdRuleRe = RegExp(r'^\s*([-*_])\1{2,}\s*$');
final RegExp _mdHeadingRe = RegExp(r'^(#{1,4})\s+(.+)$');
final RegExp _mdUlRe = RegExp(r'^\s*[-*•]\s+');
final RegExp _mdOlRe = RegExp(r'^\s*(\d+)[.)]\s+');
final RegExp _mdTableSepRe = RegExp(r'^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$');

List<_Block> _parseBlocks(String markdown) {
  final lines = markdown.replaceAll('\r\n', '\n').split('\n');
  final blocks = <_Block>[];
  var i = 0;

  while (i < lines.length) {
    final line = lines[i];

    if (line.trimLeft().startsWith('```')) {
      final lang = line.trimLeft().substring(3).trim();
      final codeLines = <String>[];
      i++;
      while (i < lines.length && !lines[i].trimLeft().startsWith('```')) {
        codeLines.add(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      blocks.add(
        _CodeBlock(lang.isEmpty ? 'code' : lang, codeLines.join('\n')),
      );
      continue;
    }

    if (_mdRuleRe.hasMatch(line)) {
      blocks.add(_RuleBlock());
      i++;
      continue;
    }

    final headingMatch = _mdHeadingRe.firstMatch(line);
    if (headingMatch != null) {
      blocks.add(
        _HeadingBlock(headingMatch.group(1)!.length, headingMatch.group(2)!),
      );
      i++;
      continue;
    }

    if (line.startsWith('> ')) {
      final quote = <String>[];
      while (i < lines.length && lines[i].startsWith('> ')) {
        quote.add(lines[i].substring(2));
        i++;
      }
      blocks.add(_QuoteBlock(quote.join('\n')));
      continue;
    }

    if (_mdUlRe.hasMatch(line)) {
      final items = <String>[];
      while (i < lines.length) {
        if (_mdUlRe.hasMatch(lines[i])) {
          items.add(lines[i].replaceFirst(_mdUlRe, ''));
          i++;
          continue;
        }
        if (lines[i].trim().isEmpty) {
          var look = i + 1;
          while (look < lines.length && lines[look].trim().isEmpty) {
            look++;
          }
          if (look < lines.length && _mdUlRe.hasMatch(lines[look])) {
            i = look;
            continue;
          }
        }
        break;
      }
      blocks.add(_ListBlock(items, ordered: false));
      continue;
    }

    final olFirstMatch = _mdOlRe.firstMatch(line);
    if (olFirstMatch != null) {
      final startNum = int.tryParse(olFirstMatch.group(1)!) ?? 1;
      final items = <String>[];
      while (i < lines.length) {
        final om = _mdOlRe.firstMatch(lines[i]);
        if (om != null) {
          final buf = StringBuffer(lines[i].substring(om.end));
          i++;
          // Attach indented plain-text continuation lines belonging to this list item.
          while (i < lines.length &&
              lines[i].trim().isNotEmpty &&
              (lines[i].startsWith('  ') || lines[i].startsWith('\t')) &&
              !lines[i].trimLeft().startsWith('```') &&
              !_mdHeadingRe.hasMatch(lines[i]) &&
              !_mdRuleRe.hasMatch(lines[i]) &&
              !_mdUlRe.hasMatch(lines[i]) &&
              !_mdOlRe.hasMatch(lines[i])) {
            buf.write('\n${lines[i].trimLeft()}');
            i++;
          }
          items.add(buf.toString());
          continue;
        }
        if (lines[i].trim().isEmpty) {
          var look = i + 1;
          while (look < lines.length && lines[look].trim().isEmpty) {
            look++;
          }
          if (look < lines.length && _mdOlRe.hasMatch(lines[look])) {
            i = look;
            continue;
          }
        }
        break;
      }
      blocks.add(_ListBlock(items, ordered: true, startNumber: startNum));
      continue;
    }

    if (line.contains('|') &&
        i + 1 < lines.length &&
        _mdTableSepRe.hasMatch(lines[i + 1])) {
      final headers = _splitTableRow(line);
      i += 2;
      final rows = <List<String>>[];
      while (i < lines.length &&
          lines[i].contains('|') &&
          lines[i].trim().isNotEmpty) {
        rows.add(_splitTableRow(lines[i]));
        i++;
      }
      blocks.add(_TableBlock(headers, rows));
      continue;
    }

    if (line.trim().isEmpty) {
      i++;
      continue;
    }

    final paragraph = <String>[line];
    i++;
    while (i < lines.length &&
        lines[i].trim().isNotEmpty &&
        !lines[i].trimLeft().startsWith('```') &&
        !_mdHeadingRe.hasMatch(lines[i]) &&
        !_mdRuleRe.hasMatch(lines[i]) &&
        !lines[i].startsWith('> ') &&
        !_mdUlRe.hasMatch(lines[i]) &&
        !_mdOlRe.hasMatch(lines[i])) {
      paragraph.add(lines[i]);
      i++;
    }
    blocks.add(_ParagraphBlock(paragraph.join('\n')));
  }

  return blocks;
}

List<String> _splitTableRow(String line) {
  var trimmed = line.trim();
  if (trimmed.startsWith('|')) trimmed = trimmed.substring(1);
  if (trimmed.endsWith('|')) trimmed = trimmed.substring(0, trimmed.length - 1);
  return trimmed.split('|').map((c) => c.trim()).toList();
}
