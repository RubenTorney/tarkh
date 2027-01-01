/// Zero-false-positive anti-loop guard for live LLM streaming and hands-free
/// voice conversations.
///
/// Layer 1 ([inspectGeneration]): catches verbatim repeating character cycles
/// and repeated normalized lines/sentences during streaming, returning a clean
/// trimmed prefix so broken loops stop immediately without poisoning history.
///
/// Layer 2 ([isLikelySpeakerEcho]): prevents hands-free voice calls from
/// re-transcribing the phone speaker's own TTS tail into an infinite loop.
class LoopGuardResult {
  const LoopGuardResult({
    required this.loopDetected,
    required this.trimmedText,
    this.reason = '',
  });

  final bool loopDetected;
  final String trimmedText;
  final String reason;
}

class LoopGuard {
  const LoopGuard._();

  static final RegExp _symbolOnlyRe = RegExp(
    r'^[\s\p{P}\p{S}0-9]+$',
    unicode: true,
  );
  static final RegExp _listPrefixRe = RegExp(
    r'^\s*(?:[-*•]+|\d+[.)]|[a-zA-Z][.)])\s+',
  );
  static final RegExp _wordTokenRe = RegExp(
    r'[\p{L}\p{N}]+',
    unicode: true,
  );

  /// Inspects accumulated streamed output (content or reasoning) for degenerate
  /// repetition loops. Returns `loopDetected == false` on normal prose, tables,
  /// JSON, and code.
  static LoopGuardResult inspectGeneration(String text) {
    if (text.length < 72) {
      return LoopGuardResult(loopDetected: false, trimmedText: text);
    }

    final inOpenCodeFence = _hasUnclosedCodeFence(text);

    // 1. Exact tail-cycle detection (O(L_max) checks over the trailing window)
    final tail = _detectTailCycle(text, inOpenCodeFence: inOpenCodeFence);
    if (tail != null) return tail;

    // 2. Repeated normalized line / sentence stagnation (even with list numbering)
    final lines = _detectRepeatedLines(text, inOpenCodeFence: inOpenCodeFence);
    if (lines != null) return lines;

    return LoopGuardResult(loopDetected: false, trimmedText: text);
  }

  static const Set<String> _echoStopWords = {
    'the', 'is', 'are', 'was', 'were', 'be', 'been', 'to', 'of', 'in', 'on',
    'at', 'for', 'it', 'its', 'this', 'that', 'these', 'those', 'and', 'or',
    'an', 'as', 'by', 'with', 'from',
    'le', 'la', 'les', 'un', 'une', 'des', 'du', 'de', 'est', 'sont', 'et',
    'ou', 'en', 'dans', 'sur', 'au', 'aux', 'ce', 'ca', 'cette', 'ces', 'que',
    'qui', 'il', 'elle', 'je', 'tu', 'nous', 'vous', 'par', 'pour',
    'avec', 'sans', 'pas', 'ne',
  };

  static final RegExp _questionOpenerRe = RegExp(
    r'^(?:what|which|where|who|why|how|can\s+you|could\s+you|do\s+you|did\s+you|'
    r'tell\s+me|give\s+me|show\s+me|read|explain|describe|search|find|check|no|nope|'
    r'qu[\x27’]est[\s-]ce|quel|quelle|quels|quelles|comment|pourquoi|o[uù]\s+est|qui\s+est|'
    r'est[\s-]ce|peux[\s-]tu|pouvez[\s-]vous|dis[\s-]moi|donne[\s-]moi|montre|lis|explique|'
    r'd[eé]cris|cherche|recherche|fais[\s-]moi|non)\b',
    caseSensitive: false,
  );

  /// Returns true when a captured hands-free voice transcript is very likely
  /// the microphone re-hearing the assistant's own spoken reply through the
  /// device speaker (never blocks genuine user questions like "What is the logo?").
  static bool isLikelySpeakerEcho(
    String capturedTranscript,
    String lastAssistantReply,
  ) {
    final capWords = _normalizeWords(capturedTranscript);
    final astWords = _normalizeWords(lastAssistantReply);
    if (capWords.isEmpty || astWords.isEmpty) return false;

    final capJoined = capWords.join(' ');
    final astJoined = astWords.join(' ');

    // Exact phrase contained inside the assistant's own reply
    if (capWords.length >= 2 && astJoined.contains(capJoined)) {
      return true;
    }

    // Genuine user question ("What is the logo?", "Qu'est-ce qui est écrit en bleu ?")
    // that was NOT spoken verbatim by the assistant must NEVER be blocked as echo!
    final trimmedCap = capturedTranscript.trim();
    if (trimmedCap.endsWith('?') || _questionOpenerRe.hasMatch(trimmedCap)) {
      return false;
    }

    // Token + bigram overlap against the trailing 40 words of the assistant's reply
    final tailStart = astWords.length > 40 ? astWords.length - 40 : 0;
    final tailSet = astWords.sublist(tailStart).toSet();
    final fullSet = astWords.toSet();
    final astBigrams = <String>{
      for (var i = 0; i < astWords.length - 1; i++)
        '${astWords[i]} ${astWords[i + 1]}',
    };

    var tailHits = 0;
    var fullHits = 0;
    var bigramHits = 0;
    for (var i = 0; i < capWords.length; i++) {
      final w = capWords[i];
      if (tailSet.contains(w)) tailHits += 1;
      if (fullSet.contains(w)) fullHits += 1;
      if (i + 1 < capWords.length &&
          astBigrams.contains('$w ${capWords[i + 1]}')) {
        bigramHits += 1;
      }
    }

    final nonStopCap = capWords.where((w) => !_echoStopWords.contains(w)).toList();
    final nonStopFullHits = nonStopCap.where(fullSet.contains).length;
    final nonStopRatio =
        nonStopCap.isEmpty ? 0.0 : nonStopFullHits / nonStopCap.length;

    final tailRatio = tailHits / capWords.length;
    final fullRatio = fullHits / capWords.length;
    if (capWords.length >= 3 &&
        (bigramHits >= 1 || (nonStopCap.length >= 2 && nonStopRatio >= 0.70)) &&
        (tailRatio >= 0.68 || fullRatio >= 0.78)) {
      return true;
    }
    return false;
  }

  static List<String> _normalizeWords(String input) {
    final lower = input.toLowerCase();
    return _wordTokenRe
        .allMatches(lower)
        .map((m) => m.group(0)!)
        .where((w) => w.length >= 2)
        .toList(growable: false);
  }

  static bool _hasUnclosedCodeFence(String text) {
    var count = 0;
    var pos = 0;
    while (true) {
      final next = text.indexOf('```', pos);
      if (next < 0) break;
      count += 1;
      pos = next + 3;
    }
    return count.isOdd;
  }

  static LoopGuardResult? _detectTailCycle(
    String text, {
    required bool inOpenCodeFence,
  }) {
    if (text.length < 72) return null;

    // Scan raw text first (preserves trailing space/newline delimiters between
    // repeated phrases) and also check with a virtual trailing space/newline so
    // a loop is caught on the very last character before the delimiter arrives.
    final candidates = <String>[
      text,
      if (!text.endsWith(' ')) '$text ',
      if (!text.endsWith('\n')) '$text\n',
    ];

    for (final sample in candidates) {
      final n = sample.length;
      final windowStart = n > 1600 ? n - 1600 : 0;
      final window = sample.substring(windowStart);
      final wn = window.length;
      final maxPeriod = wn ~/ 3 < 360 ? wn ~/ 3 : 360;

      for (var p = 6; p <= maxPeriod; p++) {
        final int reqRepeats;
        if (p >= 40) {
          reqRepeats = inOpenCodeFence ? 4 : 3;
        } else if (p >= 16) {
          reqRepeats = inOpenCodeFence ? 6 : 4;
        } else {
          reqRepeats = inOpenCodeFence ? 8 : 6;
        }
        if (p * reqRepeats > wn) continue;

        final unitStart = wn - p;
        final lastCh = window.codeUnitAt(wn - 1);
        final midCh = window.codeUnitAt(unitStart + (p >> 1));
        var quickOk = true;
        for (var r = 1; r < reqRepeats; r++) {
          final s = wn - p * (r + 1);
          if (window.codeUnitAt(s + p - 1) != lastCh ||
              window.codeUnitAt(s + (p >> 1)) != midCh) {
            quickOk = false;
            break;
          }
        }
        if (!quickOk) continue;

        final unit = window.substring(unitStart, wn);
        if (unit.trim().isEmpty) continue;

        if (_symbolOnlyRe.hasMatch(unit) && p * reqRepeats < 140) {
          continue;
        }

        var repeats = 1;
        while (p * (repeats + 1) <= wn) {
          final s = wn - p * (repeats + 1);
          if (window.substring(s, s + p) == unit) {
            repeats += 1;
          } else {
            break;
          }
        }
        if (repeats >= reqRepeats) {
          final cutInWindow = wn - p * (repeats - 1);
          final cutAbs = (windowStart + cutInWindow).clamp(0, text.length);
          final cleaned = text.substring(0, cutAbs).trimRight();
          return LoopGuardResult(
            loopDetected: true,
            trimmedText: cleaned,
            reason: 'tail_cycle(${p}c x$repeats)',
          );
        }
      }
    }
    return null;
  }

  static LoopGuardResult? _detectRepeatedLines(
    String text, {
    required bool inOpenCodeFence,
  }) {
    final rawLines = text.split('\n');
    if (rawLines.length < 5) return null;

    final reqCount = inOpenCodeFence ? 5 : 4;
    final lookbackStart = rawLines.length > 14 ? rawLines.length - 14 : 0;

    final counts = <String, int>{};
    final firstLineIdx = <String, int>{};

    for (var i = lookbackStart; i < rawLines.length; i++) {
      final raw = rawLines[i];
      final stripped = raw
          .replaceFirst(_listPrefixRe, '')
          .replaceAll(RegExp(r'\s+'), ' ')
          .trim()
          .toLowerCase();
      if (stripped.length < 22) continue;
      if (_symbolOnlyRe.hasMatch(stripped)) continue;

      firstLineIdx.putIfAbsent(stripped, () => i);
      final c = (counts[stripped] ?? 0) + 1;
      counts[stripped] = c;
      if (c >= reqCount) {
        final keepUntil = firstLineIdx[stripped]! + 1;
        final cleaned = rawLines.sublist(0, keepUntil).join('\n').trimRight();
        return LoopGuardResult(
          loopDetected: true,
          trimmedText: cleaned,
          reason: 'repeated_line(x$c)',
        );
      }
    }
    return null;
  }
}
