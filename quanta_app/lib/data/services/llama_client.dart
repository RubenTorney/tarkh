import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

import '../../domain/models/app_language.dart';
import '../../domain/models/attachment.dart';
import '../../domain/models/chat_settings.dart';
import '../../domain/models/exposure_policy.dart';

class LlamaException implements Exception {
  const LlamaException(this.message, [this.french]);
  final String message;
  final String? french;

  String localized(AppLanguage language) =>
      language.text(message, french ?? message);

  @override
  String toString() => message;
}

class ChatStreamEvent {
  const ChatStreamEvent({
    this.contentDelta = '',
    this.reasoningDelta = '',
    this.tokensPerSecond,
    this.tokens,
    this.prefillMilliseconds,
    this.cachedPromptTokens,
    this.promptTokens,
    this.prefillProgress,
  });

  final String contentDelta;
  final String reasoningDelta;
  final double? tokensPerSecond;
  final int? tokens;
  final double? prefillMilliseconds;
  final int? cachedPromptTokens;
  final int? promptTokens;
  final ({int processed, int total})? prefillProgress;
}

class ServedModel {
  const ServedModel({required this.id, this.vision, this.isLlamaCpp = false});

  final String id;
  final bool? vision;
  final bool isLlamaCpp;
}

class LlamaCapabilities {
  const LlamaCapabilities({
    this.vision,
    this.efforts,
    this.needsExplicitZeroEffort = false,
    this.thinkingToken,
    this.prefillsTextChannel = false,
  });

  final bool? vision;
  final List<String>? efforts;
  final bool needsExplicitZeroEffort;
  final int? thinkingToken;
  final bool prefillsTextChannel;
}

class BenchResult {
  const BenchResult({
    required this.tokensPerSecond,
    this.tokens,
    required this.elapsedSeconds,
  });

  final double tokensPerSecond;
  final int? tokens;
  final double elapsedSeconds;
}

Map<String, dynamic> buildChatRequest({
  required ChatSettings settings,
  required String text,
  List<QuantaAttachment> attachments = const [],
  List<Map<String, dynamic>> history = const [],
  bool stream = false,
  LlamaCapabilities? capabilities,
}) {
  if (!settings.temperature.isFinite ||
      settings.temperature < 0 ||
      settings.temperature > 2) {
    throw FormatException(
      settings.language.text('Invalid temperature', 'Température invalide'),
    );
  }
  if (settings.maxTokens < 1 || settings.maxTokens > 131072) {
    throw FormatException(
      settings.language.text(
        'Invalid response length',
        'Taille de réponse invalide',
      ),
    );
  }
  if (!effortLevels.contains(settings.effort)) {
    throw FormatException(
      settings.language.text(
        "Unknown reasoning effort",
        "Niveau d’effort inconnu",
      ),
    );
  }

  final images = <Map<String, dynamic>>[];
  final content = <Map<String, dynamic>>[];
  if (text.isNotEmpty) {
    content.add({'type': 'text', 'text': text});
  }

  for (final file in attachments) {
    if (file.size > maxUploadBytes) {
      throw FormatException(
        settings.language.text(
          '${file.name} exceeds 8 MiB.',
          '${file.name} dépasse 8 Mio.',
        ),
      );
    }
    if (file.isImage) {
      final url = file.dataUrl;
      if (url == null || !url.startsWith('data:image/')) {
        throw FormatException(
          settings.language.text(
            'Image data is missing',
            'Données de l’image absentes',
          ),
        );
      }
      images.add({
        'type': 'image_url',
        'image_url': {'url': url},
      });
    } else {
      content.add({
        'type': 'text',
        'text': settings.language.text(
          '[Attachment: ${file.name}]\n${file.text ?? ''}\n[End of attachment]',
          '[Pièce jointe : ${file.name}]\n${file.text ?? ''}\n[Fin de la pièce jointe]',
        ),
      });
    }
  }

  if (content.isEmpty && images.isEmpty) {
    throw FormatException(
      settings.language.text('Empty message', 'Message vide'),
    );
  }

  final reasoning = settings.think ? settings.effort : 'none';
  final model = settings.model.trim().isEmpty ? 'local' : settings.model.trim();

  final protocol = settings.reasoningProtocol;
  final hasTemplateArgs =
      protocol == ReasoningProtocol.llamaCpp ||
      protocol == ReasoningProtocol.automatic;
  // llama.cpp removes the template effort when top-level reasoning_effort is
  // "none". Inkling's template then falls back to 0.9 unless it receives zero.
  final zeroEffortInTemplate =
      hasTemplateArgs &&
      capabilities?.needsExplicitZeroEffort == true &&
      reasoning == 'none';
  final thinkingToken = zeroEffortInTemplate
      ? capabilities?.thinkingToken
      : null;
  return {
    'model': model,
    'temperature': settings.temperature,
    'top_p': settings.topP,
    'max_tokens': settings.maxTokens,
    'stream': stream,
    'messages': [
      if (settings.systemPrompt.trim().isNotEmpty)
        {'role': 'system', 'content': settings.systemPrompt.trim()},
      ...history,
      {
        'role': 'user',
        'content': images.isEmpty
            ? content.map((part) => part['text']).join('\n\n')
            // Some vision models need the image in context before the question.
            : [...images, ...content],
      },
    ],
    if (protocol != ReasoningProtocol.standard && !zeroEffortInTemplate)
      'reasoning_effort': reasoning,
    // Suppress the Inkling thought channel before generation. A zero budget
    // alone can keep closing and reopening the same channel.
    if (thinkingToken != null)
      'logit_bias': {'$thinkingToken': -100}
    else if (zeroEffortInTemplate)
      'reasoning_budget_tokens': 0,
    if (hasTemplateArgs)
      'chat_template_kwargs': {
        'reasoning_effort': reasoning,
        'think': settings.think,
        'enable_thinking': settings.think && reasoning != 'none',
        'effort': settings.effort,
      },
  };
}

// Prepare the wire request separately so the archive and KV restore logic retain
// the actual user and assistant turns even when a repeated answer needs recovery.
Map<String, dynamic> prepareInklingTextChat(
  Map<String, dynamic> request,
  LlamaCapabilities? capabilities,
) {
  if (capabilities?.prefillsTextChannel != true ||
      request['chat_template_kwargs']?['reasoning_effort'] != 'none') {
    return request;
  }
  final messages = (request['messages'] as List).cast<Map<String, dynamic>>();
  if (messages.any((turn) => turn['content'] is! String)) return request;
  final system = messages.where((turn) => turn['role'] == 'system');
  final history = messages
      .take(messages.length - 1)
      .where((turn) => turn['role'] != 'system')
      .toList();
  final answers = history
      .where((turn) => turn['role'] == 'assistant')
      .map((turn) => (turn['content'] as String).trim())
      .toList();
  if (answers.length >= 2) {
    final previous = answers[answers.length - 2];
    final last = answers.last;
    if (last.isNotEmpty &&
        (last == previous.split('\n').first.trim() ||
            previous == last.split('\n').first.trim())) {
      final quoted = jsonEncode(history).replaceAll('<', r'\u003c');
      return {
        ...request,
        'messages': [
          ...system,
          {
            'role': 'user',
            'content':
                'Previous conversation for reference: $quoted\n\n'
                'Current user message: ${messages.last['content']}',
          },
        ],
      };
    }
  }
  if (system.isNotEmpty) return request;
  return {
    ...request,
    'messages': [
      {
        'role': 'system',
        'content':
            'Respond to the latest user message in its language. '
            'Use earlier messages only as context. Give the answer directly.',
      },
      ...messages,
    ],
  };
}

({String content, String reasoning}) splitThinkTags(
  String rawContent,
  String rawReasoning,
) {
  var content = rawContent;
  var reasoning = rawReasoning;
  final closedTag = RegExp(r'<think>([\s\S]*?)</think>');
  content = content.replaceAllMapped(closedTag, (match) {
    final inner = (match.group(1) ?? '').trim();
    if (inner.isNotEmpty) {
      reasoning = reasoning.isEmpty ? inner : '$reasoning\n$inner';
    }
    return '';
  });
  final openIdx = content.indexOf('<think>');
  if (openIdx != -1) {
    final partial = content.substring(openIdx + 7).trimLeft();
    if (partial.isNotEmpty) {
      reasoning = reasoning.isEmpty ? partial : '$reasoning\n$partial';
    }
    content = content.substring(0, openIdx);
  }
  return (content: content.trimLeft(), reasoning: reasoning.trim());
}

class LlamaClient {
  LlamaClient({http.Client? httpClient}) : _http = httpClient ?? http.Client();

  final http.Client _http;

  Map<String, String> _headers(String apiKey, {bool json = false}) {
    final map = <String, String>{};
    if (json) {
      map['content-type'] = 'application/json';
    }
    final key = apiKey.trim();
    if (key.isNotEmpty) {
      map['authorization'] = 'Bearer $key';
    }
    return map;
  }

  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async {
    final response = await _jsonRequest(
      'GET',
      '${policy.openaiBaseUrl}/models',
      apiKey,
      timeout: timeout,
    );
    final data = response['data'];
    if (data is! List) {
      throw const LlamaException(
        'The server did not return an OpenAI model list.',
        'Le serveur ne renvoie pas une liste de modèles OpenAI.',
      );
    }
    final legacy = response['models'];
    final served = <String, ServedModel>{};
    for (final entry in data.whereType<Map>()) {
      final id = entry['id'];
      if (id is! String || id.isEmpty) continue;
      final architecture = entry['architecture'];
      final modalities = architecture is Map
          ? architecture['input_modalities']
          : null;
      final legacyModel = legacy is List
          ? legacy
                .whereType<Map>()
                .where((item) => item['name'] == id || item['model'] == id)
                .firstOrNull
          : null;
      final caps = entry['capabilities'] ?? legacyModel?['capabilities'];
      final vision = entry['supports_vision'];
      served[id] = ServedModel(
        id: id,
        isLlamaCpp: entry['owned_by'] == 'llamacpp' || legacyModel != null,
        vision: switch (modalities) {
          List() => modalities.contains('image'),
          _ when vision is bool => vision,
          _
              when caps is List &&
                  (caps.contains('vision') || caps.contains('multimodal')) =>
            true,
          _ when legacyModel != null && caps is List => false,
          _ => null,
        },
      );
    }
    return served.values.toList();
  }

  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async {
    try {
      final url = policy.openaiBaseUrl;
      final props = await _jsonRequest(
        'GET',
        '${url.substring(0, url.length - 3)}/props',
        apiKey,
        timeout: const Duration(seconds: 2),
      );
      final caps = props['chat_template_caps'];
      final modalities = props['modalities'];
      final template = props['chat_template'];
      final inkling =
          template is String &&
          template.contains('Thinking effort level:') &&
          template.contains('reasoning_effort');
      return LlamaCapabilities(
        needsExplicitZeroEffort: inkling,
        prefillsTextChannel:
            inkling && template.contains("'<|message_model|><|content_text|>'"),
        thinkingToken: inkling
            ? await _inklingThinkingToken(url, apiKey)
            : null,
        vision: modalities is Map ? modalities['vision'] as bool? : null,
        efforts: caps is Map && caps['supports_reasoning_effort'] == true
            ? (caps['reasoning_effort_levels'] as List?)
                  ?.whereType<String>()
                  .toList()
            : null,
      );
    } on Exception {
      return null;
    }
  }

  Future<int?> _inklingThinkingToken(String base, String apiKey) async {
    try {
      final raw = await _jsonRequest(
        'POST',
        '${base.substring(0, base.length - 3)}/tokenize',
        apiKey,
        body: const {
          'content': '<|content_thinking|>',
          'add_special': false,
          'parse_special': true,
        },
        timeout: const Duration(seconds: 2),
      );
      final tokens = raw['tokens'];
      final token = tokens is List && tokens.length == 1 ? tokens.single : null;
      return token is int && token >= 0 ? token : null;
    } on Exception {
      return null;
    }
  }

  Future<Map<String, dynamic>> _jsonRequest(
    String method,
    String url,
    String key, {
    required Duration timeout,
    Map<String, dynamic>? body,
  }) async {
    final req = http.Request(method, Uri.parse(url))..followRedirects = false;
    req.headers.addAll(_headers(key, json: body != null));
    if (body != null) req.body = jsonEncode(body);
    final operation = _http.send(req).then(http.Response.fromStream);
    final response = await operation.timeout(timeout);
    if (response.statusCode != 200) {
      throw _responseError(
        response.statusCode,
        utf8.decode(response.bodyBytes, allowMalformed: true),
      );
    }
    final value = jsonDecode(utf8.decode(response.bodyBytes));
    if (value is! Map<String, dynamic>) {
      throw const LlamaException(
        'Invalid engine response.',
        'Réponse du moteur invalide.',
      );
    }
    return value;
  }

  LlamaException _responseError(int status, String body) {
    final trimmed = body.trim();
    try {
      final payload = jsonDecode(trimmed);
      if (payload is Map && payload['error'] != null) {
        final error = payload['error'];
        final message = error is Map
            ? error['message']?.toString()
            : error.toString();
        if (message != null && message.isNotEmpty) {
          return LlamaException(
            message.length > 600 ? message.substring(0, 600) : message,
          );
        }
      }
    } on FormatException {
      // Some compatible servers return plain text errors.
    }
    return LlamaException(
      trimmed.isNotEmpty && !trimmed.startsWith('<')
          ? 'HTTP $status · ${trimmed.length > 300 ? trimmed.substring(0, 300) : trimmed}'
          : 'The engine returned HTTP $status.',
      trimmed.isEmpty || trimmed.startsWith('<')
          ? 'Le moteur a répondu HTTP $status.'
          : null,
    );
  }

  Stream<ChatStreamEvent> streamCompletion({
    required ExposurePolicy policy,
    required String apiKey,
    required Map<String, dynamic> body,
    required http.Client requestClient,
  }) async* {
    final req = http.Request(
      'POST',
      Uri.parse('${policy.openaiBaseUrl}/chat/completions'),
    )..followRedirects = false;
    req.headers.addAll(_headers(apiKey, json: true));
    req.body = jsonEncode(body);

    final idleTimeout = body['return_progress'] == true
        ? const Duration(minutes: 30)
        : const Duration(minutes: 5);
    final streamed = await requestClient.send(req).timeout(idleTimeout);
    final response = streamed.stream.timeout(idleTimeout);
    if (streamed.statusCode != 200) {
      final rawErr = await response
          .transform(const Utf8Decoder(allowMalformed: true))
          .join();
      throw _responseError(streamed.statusCode, rawErr);
    }

    final contentType = streamed.headers['content-type'] ?? '';
    if (!contentType.contains('text/event-stream')) {
      final raw = await response.transform(utf8.decoder).join();
      final json = jsonDecode(raw) as Map<String, dynamic>;
      if (json['error'] != null) throw _responseError(200, raw);
      final choices = json['choices'] as List<dynamic>?;
      final msg = choices != null && choices.isNotEmpty
          ? (choices.first as Map<String, dynamic>)['message']
                as Map<String, dynamic>?
          : null;
      final timings = json['timings'] as Map<String, dynamic>?;
      final usage = json['usage'] as Map<String, dynamic>?;
      final promptDetails = usage?['prompt_tokens_details'] as Map<String, dynamic>?;
      final cachedN = (timings?['cache_n'] as num?)?.toInt() ??
          (promptDetails?['cached_tokens'] as num?)?.toInt();
      final evalPromptN = (timings?['prompt_n'] as num?)?.toInt();
      final totalPromptN = evalPromptN != null
          ? evalPromptN + (cachedN ?? 0)
          : (usage?['prompt_tokens'] as num?)?.toInt();
      yield ChatStreamEvent(
        contentDelta: (msg?['content'] as String?) ?? '',
        reasoningDelta:
            (msg?['reasoning_content'] ?? msg?['reasoning']) as String? ?? '',
        tokensPerSecond: (timings?['predicted_per_second'] as num?)?.toDouble(),
        tokens:
            (timings?['predicted_n'] as num?)?.toInt() ??
            (usage?['completion_tokens'] as num?)?.toInt(),
        prefillMilliseconds: (timings?['prompt_ms'] as num?)?.toDouble(),
        cachedPromptTokens: cachedN,
        promptTokens: totalPromptN,
      );
      return;
    }

    final lineStream = response
        .transform(utf8.decoder)
        .transform(const LineSplitter());

    await for (final rawLine in lineStream) {
      final line = rawLine.trim();
      if (!line.startsWith('data:')) continue;
      final payload = line.substring(5).trim();
      if (payload == '[DONE]') break;
      if (payload.isEmpty) continue;

      Map<String, dynamic> chunk;
      try {
        chunk = jsonDecode(payload) as Map<String, dynamic>;
      } catch (_) {
        continue;
      }

      if (chunk['error'] != null) throw _responseError(200, payload);
      final timings = chunk['timings'] as Map<String, dynamic>?;
      final usage = chunk['usage'] as Map<String, dynamic>?;
      final choices = chunk['choices'] as List<dynamic>?;
      final delta = choices != null && choices.isNotEmpty
          ? (choices.first as Map<String, dynamic>)['delta']
                as Map<String, dynamic>?
          : null;

      final contentDelta = (delta?['content'] as String?) ?? '';
      final reasoningDelta =
          (delta?['reasoning_content'] ?? delta?['reasoning']) as String? ?? '';
      final tps = (timings?['predicted_per_second'] as num?)?.toDouble();
      final tok =
          (timings?['predicted_n'] as num?)?.toInt() ??
          (usage?['completion_tokens'] as num?)?.toInt();
      final prefill = (timings?['prompt_ms'] as num?)?.toDouble();
      final promptDetails = usage?['prompt_tokens_details'] as Map<String, dynamic>?;
      final cached = (timings?['cache_n'] as num?)?.toInt() ??
          (promptDetails?['cached_tokens'] as num?)?.toInt();
      final evalPrompt = (timings?['prompt_n'] as num?)?.toInt();
      final totalPrompt = evalPrompt != null
          ? evalPrompt + (cached ?? 0)
          : (usage?['prompt_tokens'] as num?)?.toInt();
      final progress = chunk['prompt_progress'];
      final total = progress is Map ? progress['total'] : null;
      final processed = progress is Map ? progress['processed'] : null;
      final prefillProgress = total is int && total > 0 && processed is int
          ? (processed: processed.clamp(0, total), total: total)
          : null;

      if (contentDelta.isNotEmpty ||
          reasoningDelta.isNotEmpty ||
          tps != null ||
          tok != null ||
          prefill != null ||
          cached != null ||
          totalPrompt != null ||
          prefillProgress != null) {
        yield ChatStreamEvent(
          contentDelta: contentDelta,
          reasoningDelta: reasoningDelta,
          tokensPerSecond: tps,
          tokens: tok,
          prefillMilliseconds: prefill,
          cachedPromptTokens: cached,
          promptTokens: totalPrompt,
          prefillProgress: prefillProgress,
        );
      }
    }
  }

  Future<BenchResult> measureThroughput({
    required ExposurePolicy policy,
    required ChatSettings settings,
    required int benchTokens,
    LlamaCapabilities? capabilities,
  }) async {
    final benchSettings = settings.copyWith(
      systemPrompt: '',
      maxTokens: benchTokens,
      temperature: 0,
      effort: 'none',
      think: false,
    );
    final body = buildChatRequest(
      settings: benchSettings,
      text: 'Reply with only one word: ready.',
      stream: false,
      capabilities: capabilities,
    );

    final sw = Stopwatch()..start();
    final json = await _jsonRequest(
      'POST',
      '${policy.openaiBaseUrl}/chat/completions',
      settings.apiKey,
      timeout: const Duration(seconds: 60),
      body: body,
    );
    sw.stop();

    final elapsed = sw.elapsedMilliseconds / 1000.0;
    final timings = json['timings'] as Map<String, dynamic>?;
    final usage = json['usage'] as Map<String, dynamic>?;
    final usageDetails =
        usage?['completion_tokens_details'] as Map<String, dynamic>?;

    final tokens =
        (timings?['predicted_n'] as num?)?.toInt() ??
        (usage?['completion_tokens'] as num?)?.toInt() ??
        (usageDetails?['reasoning_tokens'] as num?)?.toInt();

    var tps = (timings?['predicted_per_second'] as num?)?.toDouble();
    if (tps == null || !tps.isFinite || tps <= 0) {
      if (tokens == null || tokens <= 0 || elapsed <= 0) {
        throw const LlamaException(
          'Missing throughput in the response.',
          'Débit introuvable dans la réponse.',
        );
      }
      tps = tokens / elapsed;
    }

    return BenchResult(
      tokensPerSecond: tps,
      tokens: tokens,
      elapsedSeconds: elapsed,
    );
  }
}
