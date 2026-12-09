import 'dart:async';
import 'dart:convert';

import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;

import '../../domain/models/exposure_policy.dart';

/// Compact interactive DOM node emitted by Tarkh's Accessibility/DOM extractor.
class DomElementNode {
  const DomElementNode({
    required this.id,
    required this.tag,
    this.type = '',
    this.label = '',
    this.value = '',
    this.checked,
    this.href = '',
  });

  factory DomElementNode.fromMap(Map<Object?, Object?> map) => DomElementNode(
    id: (map['id'] as num?)?.toInt() ?? 0,
    tag: (map['tag'] as String?) ?? '',
    type: (map['type'] as String?) ?? '',
    label: (map['label'] as String?) ?? '',
    value: (map['value'] as String?) ?? '',
    checked: map['checked'] as bool?,
    href: (map['href'] as String?) ?? '',
  );

  final int id;
  final String tag;
  final String type;
  final String label;
  final String value;
  final bool? checked;
  final String href;

  String toCompactLine() {
    final kind = type.isNotEmpty ? '$tag[$type]' : tag;
    final parts = <String>['[$id] $kind'];
    if (label.isNotEmpty) parts.add('"$label"');
    if (value.isNotEmpty) parts.add('value="$value"');
    if (checked != null) parts.add('checked=$checked');
    if (href.isNotEmpty && tag == 'a' && label.isEmpty) parts.add('href="$href"');
    return parts.join(' ');
  }
}

/// Compact structured page representation (~250-450 tokens vs ~2,500 vision tokens).
class BrowserSnapshot {
  const BrowserSnapshot({
    this.ok = true,
    this.url = '',
    this.title = '',
    this.scrollY = 0,
    this.scrollMax = 0,
    this.elements = const [],
    this.headings = const [],
    this.textSummary = '',
    this.extracted = '',
    this.actionNote = '',
    this.error,
  });

  factory BrowserSnapshot.fromMap(Map<Object?, Object?> map) {
    final rawEls = map['elements'];
    final elements = rawEls is List
        ? rawEls
              .whereType<Map<Object?, Object?>>()
              .map(DomElementNode.fromMap)
              .where((e) => e.id > 0)
              .toList(growable: false)
        : const <DomElementNode>[];
    final rawHeads = map['headings'];
    final headings = rawHeads is List
        ? rawHeads.map((e) => e.toString()).where((s) => s.isNotEmpty).toList(growable: false)
        : const <String>[];
    return BrowserSnapshot(
      ok: map['ok'] != false,
      url: (map['url'] as String?) ?? '',
      title: (map['title'] as String?) ?? '',
      scrollY: (map['scrollY'] as num?)?.toInt() ?? 0,
      scrollMax: (map['scrollMax'] as num?)?.toInt() ?? 0,
      elements: elements,
      headings: headings,
      textSummary: (map['textSummary'] as String?) ?? '',
      extracted: (map['extracted'] as String?) ?? '',
      actionNote: (map['actionNote'] as String?) ?? '',
      error: map['error'] as String?,
    );
  }

  final bool ok;
  final String url;
  final String title;
  final int scrollY;
  final int scrollMax;
  final List<DomElementNode> elements;
  final List<String> headings;
  final String textSummary;
  final String extracted;
  final String actionNote;
  final String? error;

  /// Formats the snapshot into Tarkh's ultra-compact Accessibility Tree text
  /// for fast local prefill (< 100 ms with LCP HitCache on Snapdragon 8 Gen 3).
  String toCompactPromptText({int maxElements = 55}) {
    if (!ok && error != null && error!.isNotEmpty) {
      return 'ERROR: $error';
    }
    if (extracted.isNotEmpty) {
      return 'URL: $url | TITLE: $title\nEXTRACTED:\n$extracted';
    }
    final buf = StringBuffer();
    buf.writeln('URL: ${url.isEmpty ? "about:blank" : url} | TITLE: $title | SCROLL: $scrollY/${scrollMax}px');
    if (actionNote.isNotEmpty) {
      buf.writeln('ACTION: $actionNote');
    }
    if (headings.isNotEmpty) {
      buf.writeln('HEADINGS: ${headings.join(" | ")}');
    }
    if (elements.isNotEmpty) {
      buf.writeln('INTERACTIVE ELEMENTS:');
      for (final el in elements.take(maxElements)) {
        buf.writeln(el.toCompactLine());
      }
    } else {
      buf.writeln('INTERACTIVE ELEMENTS: (none visible)');
    }
    if (textSummary.isNotEmpty) {
      buf.writeln('PAGE EXCERPT: $textSummary');
    }
    return buf.toString().trim();
  }
}

class BrowserToolCall {
  const BrowserToolCall({
    required this.name,
    required this.arguments,
    this.thought = '',
    this.id = 'call_1',
  });

  final String name;
  final Map<String, dynamic> arguments;
  final String thought;
  final String id;

  String get canonicalSignature {
    final sortedKeys = arguments.keys.toList()..sort();
    final canonical = {for (final k in sortedKeys) k: arguments[k]};
    return '$name:${jsonEncode(canonical)}';
  }
}

class BrowserStepLog {
  const BrowserStepLog({
    required this.step,
    required this.toolName,
    required this.arguments,
    required this.observation,
    this.thought = '',
    this.elapsedMs = 0,
    this.promptTokens = 0,
    this.cachedTokens = 0,
    this.completionTokens = 0,
    this.blocked = false,
  });

  final int step;
  final String toolName;
  final Map<String, dynamic> arguments;
  final String observation;
  final String thought;
  final int elapsedMs;
  final int promptTokens;
  final int cachedTokens;
  final int completionTokens;
  final bool blocked;

  Map<String, dynamic> toJson() => {
    'step': step,
    'tool': toolName,
    'arguments': arguments,
    'thought': thought,
    'observation': observation,
    'elapsed_ms': elapsedMs,
    'prompt_tokens': promptTokens,
    'cached_tokens': cachedTokens,
    'completion_tokens': completionTokens,
    'blocked': blocked,
  };
}

class BrowserRunResult {
  const BrowserRunResult({
    required this.goal,
    required this.model,
    required this.success,
    required this.finalAnswer,
    required this.stopReason,
    required this.steps,
    required this.totalPromptTokens,
    required this.totalCachedTokens,
    required this.totalCompletionTokens,
    required this.totalElapsedMs,
  });

  final String goal;
  final String model;
  final bool success;
  final String finalAnswer;
  final String stopReason; // 'done' | 'max_steps' | 'cancelled' | 'loop_guard' | 'error'
  final List<BrowserStepLog> steps;
  final int totalPromptTokens;
  final int totalCachedTokens;
  final int totalCompletionTokens;
  final int totalElapsedMs;

  /// Exports a single AsyncGRPO / Harbor / safeagents-compatible JSONL trajectory
  /// ready for Track 1-3 RL post-training on Inkling-2-Mini / MiniCPM5 / Qwen4.
  String toGrpoTrajectoryJsonl() => jsonEncode({
    'harness': 'tarkh-browser-use-v1',
    'model': model,
    'goal': goal,
    'success': success,
    'stop_reason': stopReason,
    'final_answer': finalAnswer,
    'metrics': {
      'steps': steps.length,
      'prompt_tokens': totalPromptTokens,
      'cached_tokens': totalCachedTokens,
      'completion_tokens': totalCompletionTokens,
      'total_tokens': totalPromptTokens + totalCompletionTokens,
      'elapsed_ms': totalElapsedMs,
    },
    'trajectory': steps.map((s) => s.toJson()).toList(growable: false),
  });
}

/// Abstract browser control backend (Android native WebView vs offline test/preview driver).
abstract class BrowserDriver {
  bool get hasLiveView;

  Future<BrowserSnapshot> open(String url, {bool allowLoopback = false});
  Future<BrowserSnapshot> click(int id);
  Future<BrowserSnapshot> type(int id, String text, {bool submit = false});
  Future<BrowserSnapshot> scroll(String direction);
  Future<BrowserSnapshot> extract(String query);
  Future<BrowserSnapshot> snapshot();
  Future<BrowserSnapshot> goBack();
  Future<BrowserSnapshot> reload();
  Future<void> stop();
}

/// Native Android WebView driver over MethodChannel `dev.quanta/browser_use`.
class AndroidBrowserDriver implements BrowserDriver {
  AndroidBrowserDriver({MethodChannel? channel})
    : _channel = channel ?? const MethodChannel('dev.quanta/browser_use');

  final MethodChannel _channel;

  @override
  bool get hasLiveView => true;

  Future<BrowserSnapshot> _invoke(String method, [Map<String, Object?>? args]) async {
    try {
      final res = await _channel.invokeMapMethod<Object?, Object?>(method, args);
      if (res == null) {
        return const BrowserSnapshot(ok: false, error: 'No response from WebView');
      }
      return BrowserSnapshot.fromMap(res);
    } on PlatformException catch (e) {
      return BrowserSnapshot(ok: false, error: e.message ?? e.code);
    } on MissingPluginException {
      return const BrowserSnapshot(
        ok: false,
        error: 'Native WebView bridge is only available on Android.',
      );
    }
  }

  @override
  Future<BrowserSnapshot> open(String url, {bool allowLoopback = false}) =>
      _invoke('open', {'url': url, 'allowLoopback': allowLoopback});

  @override
  Future<BrowserSnapshot> click(int id) => _invoke('click', {'id': id});

  @override
  Future<BrowserSnapshot> type(int id, String text, {bool submit = false}) =>
      _invoke('type', {'id': id, 'text': text, 'submit': submit});

  @override
  Future<BrowserSnapshot> scroll(String direction) =>
      _invoke('scroll', {'direction': direction});

  @override
  Future<BrowserSnapshot> extract(String query) =>
      _invoke('extract', {'query': query});

  @override
  Future<BrowserSnapshot> snapshot() => _invoke('snapshot');

  @override
  Future<BrowserSnapshot> goBack() => _invoke('goBack');

  @override
  Future<BrowserSnapshot> reload() => _invoke('reload');

  @override
  Future<void> stop() async {
    try {
      await _channel.invokeMethod<void>('stop');
    } catch (_) {}
  }
}

/// Safeagents URL validation, strict 6-tool schema, and dual tool-call parser
/// (works with OpenAI `tool_calls` AND `<tool_call>` / JSON inline output from small mobile LLMs).
class BrowserUseGuardrails {
  static const allowedTools = <String>{
    'browser_open',
    'browser_click',
    'browser_type',
    'browser_scroll',
    'browser_extract',
    'browser_done',
  };

  static String normalizeUrl(String raw) {
    final trimmed = raw.trim();
    if (trimmed.isEmpty) return '';
    return trimmed.contains('://') ? trimmed : 'https://$trimmed';
  }

  /// Validates URL safety (safeagents Layer 1). Returns null when valid, else error message.
  static String? validateUrl(String rawUrl, {bool allowLoopback = false}) {
    final normalized = normalizeUrl(rawUrl);
    if (normalized.isEmpty) return 'Empty URL.';
    final uri = Uri.tryParse(normalized);
    if (uri == null || !uri.hasScheme || uri.host.isEmpty) {
      return 'Invalid URL: $rawUrl';
    }
    final scheme = uri.scheme.toLowerCase();
    if (scheme != 'http' && scheme != 'https') {
      return 'Blocked unsafe scheme "$scheme" (only http/https allowed).';
    }
    final host = uri.host.toLowerCase();
    if (host == '169.254.169.254' || host == 'metadata.google.internal') {
      return 'Blocked cloud metadata host.';
    }
    if (!allowLoopback &&
        (host == 'localhost' || host == '127.0.0.1' || host == '::1' || host == '0.0.0.0')) {
      return 'Blocked loopback host "$host".';
    }
    return null;
  }

  static const List<Map<String, dynamic>> openAiToolsSchema = [
    {
      'type': 'function',
      'function': {
        'name': 'browser_open',
        'description': 'Navigate the browser to an http/https URL and return the compact numbered DOM snapshot.',
        'parameters': {
          'type': 'object',
          'properties': {
            'url': {'type': 'string', 'description': 'Full URL (e.g. https://en.wikipedia.org)'},
          },
          'required': ['url'],
        },
      },
    },
    {
      'type': 'function',
      'function': {
        'name': 'browser_click',
        'description': 'Click an interactive element by its integer [id] from the latest DOM snapshot.',
        'parameters': {
          'type': 'object',
          'properties': {
            'id': {'type': 'integer', 'description': 'Visible element [id]'},
          },
          'required': ['id'],
        },
      },
    },
    {
      'type': 'function',
      'function': {
        'name': 'browser_type',
        'description': 'Type text into an input/textarea by its integer [id]. Set submit=true to press Enter/submit.',
        'parameters': {
          'type': 'object',
          'properties': {
            'id': {'type': 'integer'},
            'text': {'type': 'string'},
            'submit': {'type': 'boolean'},
          },
          'required': ['id', 'text'],
        },
      },
    },
    {
      'type': 'function',
      'function': {
        'name': 'browser_scroll',
        'description': 'Scroll the page down or up to reveal more interactive elements.',
        'parameters': {
          'type': 'object',
          'properties': {
            'direction': {
              'type': 'string',
              'enum': ['down', 'up'],
            },
          },
          'required': ['direction'],
        },
      },
    },
    {
      'type': 'function',
      'function': {
        'name': 'browser_extract',
        'description': 'Extract key text paragraphs, headings, or table rows matching a keyword query from the active page.',
        'parameters': {
          'type': 'object',
          'properties': {
            'query': {'type': 'string'},
          },
          'required': ['query'],
        },
      },
    },
    {
      'type': 'function',
      'function': {
        'name': 'browser_done',
        'description': 'Finish the task and return the concise verified answer to the user.',
        'parameters': {
          'type': 'object',
          'properties': {
            'answer': {'type': 'string'},
          },
          'required': ['answer'],
        },
      },
    },
  ];

  static const String systemPrompt = '''
You are Tarkh Browser-Use, a fast, minimal local mobile web agent.
Work in as few steps as possible — never repeat an identical tool call and avoid redundant re-checks.
ALWAYS pass the integer [id] number (e.g. "id": 2 for [2]) to browser_click and browser_type, NEVER the label text.
You MUST respond with ONE tool call per turn using ONLY these 6 tools:
- browser_open(url)
- browser_click(id)
- browser_type(id, text, submit)
- browser_scroll(direction: "down" | "up")
- browser_extract(query)
- browser_done(answer)

If your engine does not support native tool_calls, output strictly:
<tool_call>{"name": "browser_type", "arguments": {"id": 2, "text": "Tokyo", "submit": false}}</tool_call>
Always call browser_done(answer) as soon as you have verified the answer from the page.
''';

  /// Parses an assistant message from OpenAI `/v1/chat/completions` into a structured [BrowserToolCall].
  static BrowserToolCall? parseAssistantMessage(
    Map<String, dynamic> message, {
    bool allowPlainAnswerDone = false,
  }) {
    final reasoning = (message['reasoning_content'] ?? '').toString().trim();
    final rawContent = (message['content'] ?? '').toString();
    final strippedThink = _stripThink(rawContent);
    final thought = reasoning.isNotEmpty ? reasoning : strippedThink.thought;
    final cleanContent = strippedThink.content.trim();

    // 1. Native OpenAI tool_calls (preferred — emitted by quanta_core, llama.cpp, vLLM)
    final toolCalls = message['tool_calls'];
    if (toolCalls is List && toolCalls.isNotEmpty) {
      final first = toolCalls.first;
      if (first is Map) {
        final fn = first['function'];
        if (fn is Map) {
          final name = (fn['name'] ?? '').toString().trim();
          final rawArgs = fn['arguments'];
          final args = _decodeArgs(rawArgs);
          if (allowedTools.contains(name)) {
            return BrowserToolCall(
              id: (first['id'] ?? 'call_1').toString(),
              name: name,
              arguments: args,
              thought: thought,
            );
          }
        }
      }
    }

    // 2. Fallback: <tool_call>...</tool_call> (Qwen4 / Hermes / MiniCPM5 / Inkling-2-Mini)
    final tagMatch = RegExp(
      r'<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>',
      caseSensitive: false,
    ).firstMatch(cleanContent);
    if (tagMatch != null) {
      final parsed = _parseToolJson(tagMatch.group(1)!, thought);
      if (parsed != null) return parsed;
    }

    // 3. Fallback: fenced ```json {...} ``` or balanced JSON object with "name"
    final fenceMatch = RegExp(
      r'```(?:json)?\s*([\s\S]*?)\s*```',
      caseSensitive: false,
    ).firstMatch(cleanContent);
    if (fenceMatch != null) {
      final candidate = _extractBalancedJsonObject(fenceMatch.group(1)!);
      if (candidate != null) {
        final parsed = _parseToolJson(candidate, thought);
        if (parsed != null) return parsed;
      }
    }
    final balanced = _extractBalancedJsonObject(cleanContent);
    if (balanced != null) {
      final parsed = _parseToolJson(balanced, thought);
      if (parsed != null) return parsed;
    }

    // 4. Plain-text answer fallback once at least one browser step has completed
    if (allowPlainAnswerDone && cleanContent.isNotEmpty) {
      return BrowserToolCall(
        name: 'browser_done',
        arguments: {'answer': cleanContent},
        thought: thought,
      );
    }
    return null;
  }

  static String? _extractBalancedJsonObject(String raw) {
    final start = raw.indexOf('{');
    if (start < 0) return null;
    var depth = 0;
    var inStr = false;
    var escaped = false;
    for (var i = start; i < raw.length; i++) {
      final code = raw.codeUnitAt(i);
      if (inStr) {
        if (escaped) {
          escaped = false;
        } else if (code == 0x5C) {
          escaped = true;
        } else if (code == 0x22) {
          inStr = false;
        }
      } else {
        if (code == 0x22) {
          inStr = true;
        } else if (code == 0x7B) {
          depth++;
        } else if (code == 0x7D) {
          depth--;
          if (depth == 0) {
            return raw.substring(start, i + 1);
          }
        }
      }
    }
    return null;
  }

  /// Resolves an element ID emitted by a model: supports integer `2`, bracketed `"[2]"`,
  /// or rescues small-model label slips (e.g. `"Destination"`) against the latest DOM snapshot.
  static int resolveElementId(Object? rawId, BrowserSnapshot? snapshot) {
    if (rawId is num) return rawId.toInt();
    final cleaned = (rawId ?? '').toString().trim().replaceAll(RegExp(r'^\[|\]$'), '').trim();
    final parsed = int.tryParse(cleaned);
    if (parsed != null && parsed > 0) return parsed;
    if (cleaned.isNotEmpty && snapshot != null) {
      final low = cleaned.toLowerCase();
      for (final el in snapshot.elements) {
        if (el.label.toLowerCase() == low) return el.id;
      }
      for (final el in snapshot.elements) {
        if (el.label.toLowerCase().contains(low)) return el.id;
      }
    }
    return 0;
  }

  static BrowserToolCall? _parseToolJson(String rawJson, String thought) {
    try {
      final obj = jsonDecode(rawJson);
      if (obj is! Map) return null;
      final name = (obj['name'] ?? obj['tool'] ?? '').toString().trim();
      if (!allowedTools.contains(name)) return null;
      final args = _decodeArgs(obj['arguments'] ?? obj['args'] ?? const {});
      return BrowserToolCall(name: name, arguments: args, thought: thought);
    } catch (_) {
      return null;
    }
  }

  static Map<String, dynamic> _decodeArgs(Object? raw) {
    if (raw is Map<String, dynamic>) return raw;
    if (raw is Map) {
      return raw.map((k, v) => MapEntry(k.toString(), v));
    }
    if (raw is String && raw.trim().isNotEmpty) {
      try {
        final decoded = jsonDecode(raw);
        if (decoded is Map) {
          return decoded.map((k, v) => MapEntry(k.toString(), v));
        }
      } catch (_) {}
    }
    return const {};
  }

  static ({String thought, String content}) _stripThink(String raw) {
    final thoughts = <String>[];
    final cleaned = raw.replaceAllMapped(
      RegExp(r'<think>([\s\S]*?)</think>', caseSensitive: false),
      (m) {
        final t = (m.group(1) ?? '').trim();
        if (t.isNotEmpty) thoughts.add(t);
        return '';
      },
    );
    return (thought: thoughts.join('\n'), content: cleaned);
  }
}

/// Autonomous mobile Browser-Use agent driving any [BrowserDriver] against any
/// OpenAI-compatible Tarkh endpoint (Local Phone `quanta_core`, Continuity Host, or Peer GPU).
class BrowserUseAgent {
  BrowserUseAgent({
    required this.driver,
    this.httpClient,
  });

  final BrowserDriver driver;
  final http.Client? httpClient;
  bool _cancelled = false;
  http.Client? _activeClient;

  void cancel() {
    _cancelled = true;
    _activeClient?.close();
    unawaited(driver.stop());
  }

  Future<BrowserRunResult> run({
    required String goal,
    required ExposurePolicy policy,
    required String apiKey,
    required String model,
    String? startUrl,
    int maxSteps = 8,
    bool allowLoopback = false,
    bool confirmMutatingActions = false,
    Future<bool> Function(BrowserToolCall call)? onConfirmAction,
    void Function(BrowserStepLog step)? onStep,
    void Function(BrowserSnapshot snapshot)? onSnapshot,
  }) async {
    _cancelled = false;
    final runSw = Stopwatch()..start();
    final steps = <BrowserStepLog>[];
    final recentSignatures = <String>[];
    var totalPrompt = 0;
    var totalCached = 0;
    var totalCompletion = 0;

    final messages = <Map<String, dynamic>>[
      {'role': 'system', 'content': BrowserUseGuardrails.systemPrompt},
    ];
    BrowserSnapshot? lastSnapshot;

    if (startUrl != null && startUrl.trim().isNotEmpty) {
      final err = BrowserUseGuardrails.validateUrl(startUrl, allowLoopback: allowLoopback);
      if (err == null) {
        final snap = await driver.open(
          BrowserUseGuardrails.normalizeUrl(startUrl),
          allowLoopback: allowLoopback,
        );
        lastSnapshot = snap;
        onSnapshot?.call(snap);
        messages.add({
          'role': 'user',
          'content': 'GOAL: $goal\n\nCURRENT PAGE:\n${snap.toCompactPromptText()}',
        });
      } else {
        messages.add({'role': 'user', 'content': 'GOAL: $goal'});
      }
    } else {
      messages.add({'role': 'user', 'content': 'GOAL: $goal'});
    }

    final ownsClient = httpClient == null;
    final client = httpClient ?? http.Client();
    _activeClient = client;

    try {
      for (var stepIdx = 1; stepIdx <= maxSteps; stepIdx++) {
        if (_cancelled) {
          return _finish(
            goal: goal,
            model: model,
            success: false,
            answer: 'Arrêté par l’utilisateur.',
            reason: 'cancelled',
            steps: steps,
            pTok: totalPrompt,
            cTok: totalCached,
            oTok: totalCompletion,
            elapsedMs: runSw.elapsedMilliseconds,
          );
        }

        final stepSw = Stopwatch()..start();
        final llmResp = await _callLlm(
          client: client,
          policy: policy,
          apiKey: apiKey,
          model: model,
          messages: messages,
        );

        totalPrompt += llmResp.promptTokens;
        totalCached += llmResp.cachedTokens;
        totalCompletion += llmResp.completionTokens;

        if (_cancelled) {
          return _finish(
            goal: goal,
            model: model,
            success: false,
            answer: 'Arrêté par l’utilisateur.',
            reason: 'cancelled',
            steps: steps,
            pTok: totalPrompt,
            cTok: totalCached,
            oTok: totalCompletion,
            elapsedMs: runSw.elapsedMilliseconds,
          );
        }

        final call = BrowserUseGuardrails.parseAssistantMessage(
          llmResp.message,
          allowPlainAnswerDone: steps.isNotEmpty,
        );

        if (call == null) {
          final log = BrowserStepLog(
            step: stepIdx,
            toolName: 'invalid_schema',
            arguments: const {},
            observation: 'Model returned malformed tool syntax; requesting strict JSON retry.',
            elapsedMs: stepSw.elapsedMilliseconds,
            promptTokens: llmResp.promptTokens,
            cachedTokens: llmResp.cachedTokens,
            completionTokens: llmResp.completionTokens,
            blocked: true,
          );
          steps.add(log);
          onStep?.call(log);
          messages.add({
            'role': 'assistant',
            'content': (llmResp.message['content'] ?? '').toString(),
          });
          messages.add({
            'role': 'user',
            'content': 'Invalid tool format. Emit strictly one <tool_call>{"name":"...","arguments":{...}}</tool_call>.',
          });
          continue;
        }

        // Safeagents loop detector: stop if the exact same call repeats 3 times
        final sig = call.canonicalSignature;
        recentSignatures.add(sig);
        final repeatCount = recentSignatures.where((s) => s == sig).length;
        if (repeatCount >= 3) {
          final log = BrowserStepLog(
            step: stepIdx,
            toolName: call.name,
            arguments: call.arguments,
            thought: call.thought,
            observation: 'safeagents: loop detected (same action repeated 3×), halting.',
            elapsedMs: stepSw.elapsedMilliseconds,
            promptTokens: llmResp.promptTokens,
            cachedTokens: llmResp.cachedTokens,
            completionTokens: llmResp.completionTokens,
            blocked: true,
          );
          steps.add(log);
          onStep?.call(log);
          return _finish(
            goal: goal,
            model: model,
            success: false,
            answer: 'Boucle répétitive bloquée par safeagents (${call.name}).',
            reason: 'loop_guard',
            steps: steps,
            pTok: totalPrompt,
            cTok: totalCached,
            oTok: totalCompletion,
            elapsedMs: runSw.elapsedMilliseconds,
          );
        }

        // Terminal tool: browser_done
        if (call.name == 'browser_done') {
          final answer = (call.arguments['answer'] ?? '').toString().trim();
          final log = BrowserStepLog(
            step: stepIdx,
            toolName: call.name,
            arguments: call.arguments,
            thought: call.thought,
            observation: answer.isEmpty ? 'Done.' : answer,
            elapsedMs: stepSw.elapsedMilliseconds,
            promptTokens: llmResp.promptTokens,
            cachedTokens: llmResp.cachedTokens,
            completionTokens: llmResp.completionTokens,
          );
          steps.add(log);
          onStep?.call(log);
          return _finish(
            goal: goal,
            model: model,
            success: true,
            answer: answer.isEmpty ? 'Tâche terminée.' : answer,
            reason: 'done',
            steps: steps,
            pTok: totalPrompt,
            cTok: totalCached,
            oTok: totalCompletion,
            elapsedMs: runSw.elapsedMilliseconds,
          );
        }

        // Optional human-in-the-loop safety confirmation before click/type
        if (confirmMutatingActions &&
            onConfirmAction != null &&
            (call.name == 'browser_click' || call.name == 'browser_type')) {
          final ok = await onConfirmAction(call);
          if (!ok) {
            final log = BrowserStepLog(
              step: stepIdx,
              toolName: call.name,
              arguments: call.arguments,
              thought: call.thought,
              observation: 'Action denied by user.',
              elapsedMs: stepSw.elapsedMilliseconds,
              promptTokens: llmResp.promptTokens,
              cachedTokens: llmResp.cachedTokens,
              completionTokens: llmResp.completionTokens,
              blocked: true,
            );
            steps.add(log);
            onStep?.call(log);
            messages.add({
              'role': 'assistant',
              'content': '<tool_call>${jsonEncode({'name': call.name, 'arguments': call.arguments})}</tool_call>',
            });
            messages.add({
              'role': 'user',
              'content': 'TOOL RESULT: Action denied by user. Choose a safer alternative or call browser_done.',
            });
            continue;
          }
        }

        // Execute browser tool with safeagents URL guardrail
        final execResult = await _executeTool(
          call,
          allowLoopback: allowLoopback,
          lastSnapshot: lastSnapshot,
        );
        if (execResult.snapshot != null) {
          lastSnapshot = execResult.snapshot;
          onSnapshot?.call(execResult.snapshot!);
        }

        final log = BrowserStepLog(
          step: stepIdx,
          toolName: call.name,
          arguments: call.arguments,
          thought: call.thought,
          observation: execResult.observation,
          elapsedMs: stepSw.elapsedMilliseconds,
          promptTokens: llmResp.promptTokens,
          cachedTokens: llmResp.cachedTokens,
          completionTokens: llmResp.completionTokens,
          blocked: execResult.blocked,
        );
        steps.add(log);
        onStep?.call(log);

        // Append compact assistant call + tool observation to preserve LCP KV HitCache!
        messages.add({
          'role': 'assistant',
          'content': '<tool_call>${jsonEncode({'name': call.name, 'arguments': call.arguments})}</tool_call>',
        });
        messages.add({
          'role': 'user',
          'content': 'TOOL RESULT (${call.name}):\n${execResult.observation}',
        });
      }

      return _finish(
        goal: goal,
        model: model,
        success: false,
        answer: 'Budget de $maxSteps étapes atteint avant browser_done.',
        reason: 'max_steps',
        steps: steps,
        pTok: totalPrompt,
        cTok: totalCached,
        oTok: totalCompletion,
        elapsedMs: runSw.elapsedMilliseconds,
      );
    } catch (e) {
      return _finish(
        goal: goal,
        model: model,
        success: false,
        answer: _cancelled ? 'Arrêté par l’utilisateur.' : 'Erreur agent : $e',
        reason: _cancelled ? 'cancelled' : 'error',
        steps: steps,
        pTok: totalPrompt,
        cTok: totalCached,
        oTok: totalCompletion,
        elapsedMs: runSw.elapsedMilliseconds,
      );
    } finally {
      if (_activeClient == client) _activeClient = null;
      if (ownsClient) client.close();
    }
  }

  Future<({String observation, BrowserSnapshot? snapshot, bool blocked})> _executeTool(
    BrowserToolCall call, {
    required bool allowLoopback,
    BrowserSnapshot? lastSnapshot,
  }) async {
    switch (call.name) {
      case 'browser_open':
        final rawUrl = (call.arguments['url'] ?? '').toString().trim();
        final err = BrowserUseGuardrails.validateUrl(rawUrl, allowLoopback: allowLoopback);
        if (err != null) {
          return (observation: 'BLOCKED BY SAFEAGENTS: $err', snapshot: null, blocked: true);
        }
        final snap = await driver.open(
          BrowserUseGuardrails.normalizeUrl(rawUrl),
          allowLoopback: allowLoopback,
        );
        return (observation: snap.toCompactPromptText(), snapshot: snap, blocked: !snap.ok);

      case 'browser_click':
        final id = BrowserUseGuardrails.resolveElementId(call.arguments['id'], lastSnapshot);
        if (id <= 0) {
          return (observation: 'ERROR: browser_click requires integer id > 0.', snapshot: null, blocked: true);
        }
        final snap = await driver.click(id);
        return (observation: snap.toCompactPromptText(), snapshot: snap, blocked: !snap.ok);

      case 'browser_type':
        final id = BrowserUseGuardrails.resolveElementId(call.arguments['id'], lastSnapshot);
        final text = (call.arguments['text'] ?? '').toString();
        final submit = call.arguments['submit'] == true;
        if (id <= 0) {
          return (observation: 'ERROR: browser_type requires integer id > 0.', snapshot: null, blocked: true);
        }
        final snap = await driver.type(id, text, submit: submit);
        return (observation: snap.toCompactPromptText(), snapshot: snap, blocked: !snap.ok);

      case 'browser_scroll':
        final dir = (call.arguments['direction'] ?? 'down').toString().toLowerCase();
        final snap = await driver.scroll(dir == 'up' ? 'up' : 'down');
        return (observation: snap.toCompactPromptText(), snapshot: snap, blocked: !snap.ok);

      case 'browser_extract':
        final query = (call.arguments['query'] ?? '').toString();
        final snap = await driver.extract(query);
        return (observation: snap.toCompactPromptText(), snapshot: snap, blocked: !snap.ok);

      default:
        return (observation: 'ERROR: Unknown tool ${call.name}', snapshot: null, blocked: true);
    }
  }

  Future<({
    Map<String, dynamic> message,
    int promptTokens,
    int cachedTokens,
    int completionTokens,
  })> _callLlm({
    required http.Client client,
    required ExposurePolicy policy,
    required String apiKey,
    required String model,
    required List<Map<String, dynamic>> messages,
  }) async {
    final uri = Uri.parse('${policy.openaiBaseUrl}/chat/completions');
    final payload = <String, dynamic>{
      'model': model.trim().isEmpty ? 'quanta-local' : model.trim(),
      'messages': messages,
      'tools': BrowserUseGuardrails.openAiToolsSchema,
      'tool_choice': 'auto',
      'temperature': 0.15,
      'max_tokens': 512,
      'stream': false,
      // Empirically 7.6x faster & higher pass rate on Qwen3/3.5/4 mobile models
      // during structured DOM tool loops (no verbose <think> loops).
      'reasoning_effort': 'none',
      'chat_template_kwargs': const {'enable_thinking': false},
    };
    final headers = <String, String>{
      'Content-Type': 'application/json',
      if (apiKey.trim().isNotEmpty) 'Authorization': 'Bearer ${apiKey.trim()}',
    };
    final resp = await client
        .post(uri, headers: headers, body: jsonEncode(payload))
        .timeout(const Duration(seconds: 90));
    if (resp.statusCode < 200 || resp.statusCode >= 300) {
      throw Exception('HTTP ${resp.statusCode}: ${resp.body.length > 160 ? resp.body.substring(0, 160) : resp.body}');
    }
    final body = jsonDecode(utf8.decode(resp.bodyBytes)) as Map<String, dynamic>;
    final choices = body['choices'];
    final first = choices is List && choices.isNotEmpty && choices.first is Map
        ? choices.first as Map
        : const {};
    final msg = first['message'] is Map
        ? (first['message'] as Map).map((k, v) => MapEntry(k.toString(), v))
        : <String, dynamic>{'role': 'assistant', 'content': ''};

    final usage = body['usage'] is Map ? body['usage'] as Map : const {};
    final timings = body['timings'] is Map ? body['timings'] as Map : const {};
    final promptTokens = (usage['prompt_tokens'] as num?)?.toInt() ??
        (((timings['prompt_n'] as num?)?.toInt() ?? 0) +
            ((timings['cache_n'] as num?)?.toInt() ?? 0));
    final cachedTokens = (timings['cache_n'] as num?)?.toInt() ??
        ((usage['prompt_tokens_details'] is Map)
            ? ((usage['prompt_tokens_details'] as Map)['cached_tokens'] as num?)?.toInt() ?? 0
            : 0);
    final completionTokens = (usage['completion_tokens'] as num?)?.toInt() ??
        (timings['predicted_n'] as num?)?.toInt() ??
        0;

    return (
      message: msg,
      promptTokens: promptTokens,
      cachedTokens: cachedTokens,
      completionTokens: completionTokens,
    );
  }

  BrowserRunResult _finish({
    required String goal,
    required String model,
    required bool success,
    required String answer,
    required String reason,
    required List<BrowserStepLog> steps,
    required int pTok,
    required int cTok,
    required int oTok,
    required int elapsedMs,
  }) => BrowserRunResult(
    goal: goal,
    model: model,
    success: success,
    finalAnswer: answer,
    stopReason: reason,
    steps: List.unmodifiable(steps),
    totalPromptTokens: pTok,
    totalCachedTokens: cTok,
    totalCompletionTokens: oTok,
    totalElapsedMs: elapsedMs,
  );
}

/// Deterministic offline sandbox driver for widget tests, desktop preview,
/// and unit verification of multi-turn Browser-Use flows.
class SimulatedBrowserDriver implements BrowserDriver {
  SimulatedBrowserDriver({Map<String, BrowserSnapshot>? pages})
    : _pages = pages ?? _defaultDemoPages();

  final Map<String, BrowserSnapshot> _pages;
  final List<String> _history = [];
  String _currentUrl = '';
  final Map<int, String> _typedValues = {};
  int _scrollY = 0;

  static Map<String, BrowserSnapshot> _defaultDemoPages() => {
    'https://tarkh.local/demo': const BrowserSnapshot(
      url: 'https://tarkh.local/demo',
      title: 'Tarkh Sandbox — Recherche Vols',
      scrollY: 0,
      scrollMax: 600,
      headings: ['Vols Paris → Tokyo'],
      elements: [
        DomElementNode(id: 1, tag: 'input', type: 'text', label: 'Départ', value: 'Paris (CDG)'),
        DomElementNode(id: 2, tag: 'input', type: 'text', label: 'Destination', value: ''),
        DomElementNode(id: 3, tag: 'input', type: 'checkbox', label: 'Vols directs uniquement', checked: false),
        DomElementNode(id: 4, tag: 'button', label: 'Rechercher'),
      ],
      textSummary: 'Comparez les vols directs vers Tokyo et Genève.',
    ),
    'https://tarkh.local/results': const BrowserSnapshot(
      url: 'https://tarkh.local/results',
      title: 'Résultats — Paris → Tokyo',
      scrollY: 0,
      scrollMax: 400,
      headings: ['2 vols directs trouvés'],
      elements: [
        DomElementNode(id: 1, tag: 'button', label: 'AF274 · 13h20 → 09h15 · 890 €'),
        DomElementNode(id: 2, tag: 'button', label: 'JL046 · 19h00 → 14h55 · 940 €'),
      ],
      textSummary: 'Meilleur vol direct : AF274 Paris CDG → Tokyo HND à 890 € (11h55).',
      extracted: 'AF274 Paris CDG -> Tokyo HND | Direct | 890 € | 11h55\nJL046 Paris CDG -> Tokyo HND | Direct | 940 € | 11h55',
    ),
  };

  @override
  bool get hasLiveView => false;

  BrowserSnapshot _currentPage({String note = ''}) {
    final base = _pages[_currentUrl] ??
        BrowserSnapshot(
          url: _currentUrl,
          title: 'Page',
          textSummary: 'Simulated page $_currentUrl',
        );
    final updatedEls = base.elements
        .map(
          (e) => _typedValues.containsKey(e.id)
              ? DomElementNode(
                  id: e.id,
                  tag: e.tag,
                  type: e.type,
                  label: e.label,
                  value: _typedValues[e.id]!,
                  checked: e.checked,
                  href: e.href,
                )
              : e,
        )
        .toList(growable: false);
    return BrowserSnapshot(
      ok: true,
      url: base.url,
      title: base.title,
      scrollY: _scrollY,
      scrollMax: base.scrollMax,
      elements: updatedEls,
      headings: base.headings,
      textSummary: base.textSummary,
      actionNote: note,
    );
  }

  @override
  Future<BrowserSnapshot> open(String url, {bool allowLoopback = false}) async {
    _currentUrl = url;
    _history.add(url);
    _typedValues.clear();
    _scrollY = 0;
    return _currentPage(note: 'Opened $url');
  }

  @override
  Future<BrowserSnapshot> click(int id) async {
    final cur = _currentPage();
    final target = cur.elements.where((e) => e.id == id).firstOrNull;
    if (target == null) {
      return BrowserSnapshot(ok: false, error: 'Element [$id] not found');
    }
    if (target.label.toLowerCase().contains('rechercher') && _pages.containsKey('https://tarkh.local/results')) {
      _currentUrl = 'https://tarkh.local/results';
      _history.add(_currentUrl);
      _typedValues.clear();
      return _currentPage(note: 'Clicked [$id] ${target.label} -> navigated');
    }
    return _currentPage(note: 'Clicked [$id] ${target.label}');
  }

  @override
  Future<BrowserSnapshot> type(int id, String text, {bool submit = false}) async {
    final cur = _currentPage();
    final target = cur.elements.where((e) => e.id == id).firstOrNull;
    if (target == null) {
      return BrowserSnapshot(ok: false, error: 'Input [$id] not found');
    }
    _typedValues[id] = text;
    if (submit && _pages.containsKey('https://tarkh.local/results')) {
      _currentUrl = 'https://tarkh.local/results';
      _history.add(_currentUrl);
      return _currentPage(note: 'Typed "$text" & submitted -> navigated');
    }
    return _currentPage(note: 'Typed "$text" into [$id]');
  }

  @override
  Future<BrowserSnapshot> scroll(String direction) async {
    _scrollY = direction == 'up' ? (_scrollY - 300).clamp(0, 600) : (_scrollY + 300).clamp(0, 600);
    return _currentPage(note: 'Scrolled $direction');
  }

  @override
  Future<BrowserSnapshot> extract(String query) async {
    final base = _pages[_currentUrl];
    return BrowserSnapshot(
      ok: true,
      url: _currentUrl,
      title: base?.title ?? '',
      extracted: base?.extracted.isNotEmpty == true ? base!.extracted : (base?.textSummary ?? ''),
    );
  }

  @override
  Future<BrowserSnapshot> snapshot() async => _currentPage();

  @override
  Future<BrowserSnapshot> goBack() async {
    if (_history.length > 1) {
      _history.removeLast();
      _currentUrl = _history.last;
    }
    return _currentPage(note: 'Back');
  }

  @override
  Future<BrowserSnapshot> reload() async => _currentPage(note: 'Reloaded');

  @override
  Future<void> stop() async {}
}
