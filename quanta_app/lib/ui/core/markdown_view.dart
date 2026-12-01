import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import '../../domain/models/app_language.dart';
import 'quanta_theme.dart';

class QuantaMarkdownView extends StatelessWidget {
  const QuantaMarkdownView({
    super.key,
    required this.text,
    this.onExportCode,
  });

  final String text;
  final void Function(String language, String code)? onExportCode;

  @override
  Widget build(BuildContext context) {
    final blocks = _parseBlocks(text);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        for (var i = 0; i < blocks.length; i++) ...[
          if (i > 0) const SizedBox(height: 8),
          _buildBlock(context, blocks[i]),
        ],
      ],
    );
  }

  Widget _buildBlock(BuildContext context, _Block block) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final baseStyle = Theme.of(context).textTheme.bodyMedium
        ?.copyWith(height: 1.54, fontSize: 15.5);

    return switch (block) {
      _CodeBlock(:final language, :final code) => _CodeCard(
        language: language,
        code: code,
        onExportCode: onExportCode,
      ),
      _TableBlock(:final headers, :final rows) => SingleChildScrollView(
        scrollDirection: Axis.horizontal,
        child: Container(
          decoration: BoxDecoration(
            border: Border.all(color: qc.border),
            borderRadius: BorderRadius.circular(10),
          ),
          clipBehavior: Clip.antiAlias,
          child: Table(
            defaultColumnWidth: const IntrinsicColumnWidth(),
            border: TableBorder.symmetric(
              inside: BorderSide(color: qc.border, width: 0.8),
            ),
            children: [
              TableRow(
                decoration: BoxDecoration(color: qc.surfaceMuted),
                children: [
                  for (final cell in headers)
                    Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10,
                        vertical: 7,
                      ),
                      child: Text.rich(
                        _parseInline(cell, context),
                        style: baseStyle?.copyWith(
                          fontWeight: FontWeight.w700,
                          fontSize: 13.5,
                        ),
                      ),
                    ),
                ],
              ),
              for (final row in rows)
                TableRow(
                  children: [
                    for (var c = 0; c < headers.length; c++)
                      Padding(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10,
                          vertical: 6,
                        ),
                        child: Text.rich(
                          _parseInline(c < row.length ? row[c] : '', context),
                          style: baseStyle?.copyWith(fontSize: 13.5),
                        ),
                      ),
                  ],
                ),
            ],
          ),
        ),
      ),
      _HeadingBlock(:final level, :final text) => Text.rich(
        _parseInline(text, context),
        style: baseStyle?.copyWith(
          fontWeight: FontWeight.w700,
          fontSize: level == 1
              ? 19
              : level == 2
              ? 17
              : 15.5,
        ),
      ),
      _QuoteBlock(:final text) => Container(
        width: double.infinity,
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
        decoration: BoxDecoration(
          color: qc.surfaceMuted,
          borderRadius: const BorderRadius.only(
            topRight: Radius.circular(10),
            bottomRight: Radius.circular(10),
          ),
          border: Border(
            left: BorderSide(
              color: Theme.of(context).colorScheme.primary,
              width: 3,
            ),
          ),
        ),
        child: Text.rich(_parseInline(text, context), style: baseStyle),
      ),
      _ListBlock(:final items, :final ordered) => Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          for (var idx = 0; idx < items.length; idx++)
            Padding(
              padding: const EdgeInsets.only(bottom: 4),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  SizedBox(
                    width: 22,
                    child: Text(
                      ordered ? '${idx + 1}.' : '•',
                      style: baseStyle?.copyWith(
                        color: qc.mutedText,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  Expanded(
                    child: Text.rich(
                      _parseInline(items[idx], context),
                      style: baseStyle,
                    ),
                  ),
                ],
              ),
            ),
        ],
      ),
      _ParagraphBlock(:final text) => SelectableText.rich(
        _parseInline(text, context),
        style: baseStyle,
      ),
    };
  }

  TextSpan _parseInline(String line, BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final spans = <InlineSpan>[];
    final pattern = RegExp(r'(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)');
    var cursor = 0;

    for (final match in pattern.allMatches(line)) {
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
        spans.add(
          TextSpan(
            text: ' ${token.substring(1, token.length - 1)} ',
            style: TextStyle(
              fontFamily: 'monospace',
              fontSize: 13,
              backgroundColor: qc.surfaceMuted,
            ),
          ),
        );
      }
      cursor = match.end;
    }
    if (cursor < line.length) {
      spans.add(TextSpan(text: line.substring(cursor)));
    }
    return TextSpan(children: spans);
  }
}

class _CodeCard extends StatelessWidget {
  const _CodeCard({
    required this.language,
    required this.code,
    this.onExportCode,
  });

  final String language;
  final String code;
  final void Function(String language, String code)? onExportCode;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    return Container(
      width: double.infinity,
      decoration: BoxDecoration(
        color: qc.codeBg,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: qc.border),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
            color: qc.codeHeaderBg,
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Text(
                  language,
                  style: TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 11.5,
                    color: qc.codeText.withValues(alpha: 0.78),
                  ),
                ),
                Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    if (onExportCode != null) ...[
                      InkWell(
                        onTap: () => onExportCode!(language, code),
                        borderRadius: BorderRadius.circular(6),
                        child: Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 8,
                            vertical: 2,
                          ),
                          child: Text(
                            context.tr('Export', 'Exporter'),
                            style: TextStyle(
                              fontSize: 11.5,
                              fontWeight: FontWeight.w600,
                              color: qc.codeText,
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(width: 4),
                    ],
                    InkWell(
                      onTap: () {
                        Clipboard.setData(ClipboardData(text: code));
                        ScaffoldMessenger.of(context).showSnackBar(
                          SnackBar(
                            content: Text(
                              context.tr('Code copied', 'Code copié'),
                            ),
                            duration: const Duration(seconds: 2),
                          ),
                        );
                      },
                      borderRadius: BorderRadius.circular(6),
                      child: Padding(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 8,
                          vertical: 2,
                        ),
                        child: Text(
                          context.tr('Copy', 'Copier'),
                          style: TextStyle(
                            fontSize: 11.5,
                            fontWeight: FontWeight.w600,
                            color: qc.codeText,
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            padding: const EdgeInsets.all(12),
            child: SelectableText(
              code,
              style: TextStyle(
                fontFamily: 'monospace',
                fontSize: 12.5,
                height: 1.45,
                color: qc.codeText,
              ),
            ),
          ),
        ],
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

class _QuoteBlock extends _Block {
  _QuoteBlock(this.text);
  final String text;
}

class _ListBlock extends _Block {
  _ListBlock(this.items, {required this.ordered});
  final List<String> items;
  final bool ordered;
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

    final headingMatch = RegExp(r'^(#{1,3})\s+(.+)$').firstMatch(line);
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

    if (RegExp(r'^\s*[-*]\s+').hasMatch(line)) {
      final items = <String>[];
      while (i < lines.length && RegExp(r'^\s*[-*]\s+').hasMatch(lines[i])) {
        items.add(lines[i].replaceFirst(RegExp(r'^\s*[-*]\s+'), ''));
        i++;
      }
      blocks.add(_ListBlock(items, ordered: false));
      continue;
    }

    if (RegExp(r'^\s*\d+\.\s+').hasMatch(line)) {
      final items = <String>[];
      while (i < lines.length && RegExp(r'^\s*\d+\.\s+').hasMatch(lines[i])) {
        items.add(lines[i].replaceFirst(RegExp(r'^\s*\d+\.\s+'), ''));
        i++;
      }
      blocks.add(_ListBlock(items, ordered: true));
      continue;
    }

    if (line.trim().startsWith('|') &&
        i + 1 < lines.length &&
        RegExp(r'^\s*\|?[\s:-]+\|[\s|:-]*$').hasMatch(lines[i + 1])) {
      List<String> splitRow(String r) {
        var s = r.trim();
        if (s.startsWith('|')) s = s.substring(1);
        if (s.endsWith('|')) s = s.substring(0, s.length - 1);
        return s.split('|').map((c) => c.trim()).toList();
      }

      final headers = splitRow(line);
      i += 2;
      final rows = <List<String>>[];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        rows.add(splitRow(lines[i]));
        i++;
      }
      if (headers.isNotEmpty) {
        blocks.add(_TableBlock(headers, rows));
        continue;
      }
    }

    if (line.trim().isEmpty) {
      i++;
      continue;
    }

    final para = <String>[];
    while (i < lines.length &&
        lines[i].trim().isNotEmpty &&
        !lines[i].trimLeft().startsWith('```') &&
        !RegExp(r'^(#{1,3})\s+').hasMatch(lines[i]) &&
        !lines[i].startsWith('> ') &&
        !RegExp(r'^\s*[-*]\s+').hasMatch(lines[i]) &&
        !RegExp(r'^\s*\d+\.\s+').hasMatch(lines[i])) {
      para.add(lines[i]);
      i++;
    }
    blocks.add(_ParagraphBlock(para.join('\n')));
  }

  return blocks;
}
