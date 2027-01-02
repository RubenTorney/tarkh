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
    this.prefillTokensPerSecond,
    this.decodeMilliseconds,
    this.cachedPromptTokens,
    this.promptTokens,
    this.prefillProgress,
    this.finishReason,
    this.specAccepted,
    this.specDrafted,
    this.specAccPct,
    this.specMeanLen,
  });

  final String contentDelta;
  final String reasoningDelta;
  final double? tokensPerSecond;
  final int? tokens;
  final double? prefillMilliseconds;
  final double? prefillTokensPerSecond;
  final double? decodeMilliseconds;
  final int? cachedPromptTokens;
  final int? promptTokens;
  final ({int processed, int total})? prefillProgress;
  final String? finishReason;
  final int? specAccepted;
  final int? specDrafted;
  final double? specAccPct;
  final double? specMeanLen;
}

/// Live status of an optional per-model `.steer` behavioral steering vector (`GET/POST /v1/tarkh/steer`).
class SteerStatus {
  const SteerStatus({
    required this.available,
    required this.enabled,
    required this.strength,
    required this.defaultStrength,
    this.name = '',
    this.method = '',
    this.layersSteered = 0,
  });

  final bool available;
  final bool enabled;
  final double strength;
  final double defaultStrength;
  final String name;
  final String method;
  final int layersSteered;

  factory SteerStatus.fromJson(Map<String, dynamic> m) {
    double asD(String k, double def) {
      final v = m[k];
      return v is num ? v.toDouble() : def;
    }

    return SteerStatus(
      available: m['available'] == true,
      enabled: m['enabled'] == true,
      strength: asD('strength', 1.0),
      defaultStrength: asD('default_strength', 1.0),
      name: (m['name'] as String?) ?? '',
      method: (m['method'] as String?) ?? '',
      layersSteered: (m['layers_steered'] is num)
          ? (m['layers_steered'] as num).toInt()
          : 0,
    );
  }
}

/// Strictly anonymous runtime telemetry snapshot returned by `GET /tarkh/telemetry`.
class EngineTelemetry {
  const EngineTelemetry({
    this.socName,
    this.isa,
    this.threads,
    this.tempC,
    this.powerW,
    this.rssMib,
    this.memTotalMib,
    this.memAvailMib,
    this.swapUsedMib,
    this.kvUsedTokens,
    this.kvMaxTokens,
    this.kvRamMib,
    this.kvSpillMib,
    this.kvSpillEnabled,
    this.mflashEnabled,
    this.mflashHitPct,
    this.expertPoolMib,
    this.expertPoolHitPct,
    this.specAccPct,
    this.specMeanLen,
    this.specAccepted,
    this.specDrafted,
    this.lastPpTps,
    this.lastTgTps,
  });

  factory EngineTelemetry.fromJson(Map<String, dynamic> json) {
    double? posDouble(Object? raw) {
      final v = (raw as num?)?.toDouble();
      return (v != null && v.isFinite && v > 0) ? v : null;
    }

    double? nonNegDouble(Object? raw) {
      final v = (raw as num?)?.toDouble();
      return (v != null && v.isFinite && v >= 0) ? v : null;
    }

    int? nonNegInt(Object? raw) {
      final v = (raw as num?)?.toInt();
      return (v != null && v >= 0) ? v : null;
    }

    String? nonEmptyStr(Object? raw) {
      if (raw is! String) return null;
      final t = raw.trim();
      return t.isEmpty ? null : t;
    }

    final specAcc = nonNegInt(json['spec_accepted']);
    final specDraft = nonNegInt(json['spec_drafted']);
    final rawSpecPct = nonNegDouble(json['spec_acc_pct'] ?? json['spec_acc']);
    final specAccPct = (specDraft != null && specDraft > 0 && specAcc != null)
        ? (100.0 * specAcc / specDraft)
        : (rawSpecPct != null && rawSpecPct > 0 ? rawSpecPct : null);

    final rawMflashHits = nonNegInt(json['mflash_hits']);
    final rawMflashTotal = nonNegInt(json['mflash_lookups'] ?? json['mflash_total']);
    final rawMflashMisses = nonNegInt(json['mflash_misses']);
    double? mflashHitPct = nonNegDouble(json['mflash_hit_pct']);
    if (mflashHitPct == null && rawMflashHits != null) {
      final denom = rawMflashTotal ??
          (rawMflashMisses != null ? rawMflashHits + rawMflashMisses : null);
      if (denom != null && denom > 0) {
        mflashHitPct = 100.0 * rawMflashHits / denom;
      }
    }

    final rawPoolHits = nonNegInt(json['expert_pool_hits']);
    final rawPoolMisses = nonNegInt(json['expert_pool_misses']);
    double? expertPoolHitPct = nonNegDouble(json['expert_pool_hit_pct']);
    if (expertPoolHitPct == null &&
        rawPoolHits != null &&
        rawPoolMisses != null &&
        rawPoolHits + rawPoolMisses > 0) {
      expertPoolHitPct = 100.0 * rawPoolHits / (rawPoolHits + rawPoolMisses);
    }

    final rawMflashEnabled = json['mflash_enabled'];
    final mflashEnabled = rawMflashEnabled is bool
        ? rawMflashEnabled
        : (mflashHitPct != null ? true : null);

    return EngineTelemetry(
      socName: nonEmptyStr(json['soc_name']),
      isa: nonEmptyStr(json['isa']),
      threads: nonNegInt(json['threads']),
      tempC: posDouble(json['temp_c']),
      powerW: posDouble(json['power_w']),
      rssMib: nonNegDouble(json['rss_mib']),
      memTotalMib: nonNegInt(json['mem_total_mib']),
      memAvailMib: nonNegInt(json['mem_avail_mib']),
      swapUsedMib: nonNegInt(json['swap_used_mib']),
      kvUsedTokens: nonNegInt(json['kv_used_tokens'] ?? json['kv_used']),
      kvMaxTokens: nonNegInt(
        json['kv_max_tokens'] ?? json['kv_max'] ?? json['max_ctx'],
      ),
      kvRamMib: nonNegDouble(json['kv_ram_mib'] ?? json['kv_ram_mb']),
      kvSpillMib: nonNegDouble(json['kv_spill_mib'] ?? json['kv_spill_mb']),
      kvSpillEnabled: json['kv_spill_enabled'] is bool
          ? json['kv_spill_enabled'] as bool
          : null,
      mflashEnabled: mflashEnabled,
      mflashHitPct: mflashHitPct,
      expertPoolMib: nonNegDouble(
        json['expert_pool_mib'] ?? json['expert_pool_mb'],
      ),
      expertPoolHitPct: expertPoolHitPct,
      specAccPct: specAccPct,
      specMeanLen: posDouble(json['spec_mean_len'] ?? json['spec_avg_len']),
      specAccepted: specAcc,
      specDrafted: specDraft,
      lastPpTps: posDouble(json['last_pp_tps']),
      lastTgTps: posDouble(json['last_tg_tps']),
    );
  }

  final String? socName;
  final String? isa;
  final int? threads;
  final double? tempC;
  final double? powerW;
  final double? rssMib;
  final int? memTotalMib;
  final int? memAvailMib;
  final int? swapUsedMib;
  final int? kvUsedTokens;
  final int? kvMaxTokens;
  final double? kvRamMib;
  final double? kvSpillMib;
  final bool? kvSpillEnabled;
  final bool? mflashEnabled;
  final double? mflashHitPct;
  final double? expertPoolMib;
  final double? expertPoolHitPct;
  final double? specAccPct;
  final double? specMeanLen;
  final int? specAccepted;
  final int? specDrafted;
  final double? lastPpTps;
  final double? lastTgTps;
}

class ServedModel {
  const ServedModel({
    required this.id,
    this.vision,
    this.duplex,
    this.isLlamaCpp = false,
    this.contextSize,
  });

  final String id;
  final bool? vision;
  final bool? duplex;
  final bool isLlamaCpp;

  /// Context window advertised by the provider in `GET /models`
  /// (`context_window` on Groq, `context_length` / `max_model_len` elsewhere).
  final int? contextSize;
}

class LlamaCapabilities {
  const LlamaCapabilities({
    this.vision,
    this.duplex,
    this.efforts,
    this.needsExplicitZeroEffort = false,
    this.thinkingToken,
    this.prefillsTextChannel = false,
    this.contextSize,
  });

  final bool? vision;
  final bool? duplex;
  final List<String>? efforts;
  final bool needsExplicitZeroEffort;
  final int? thinkingToken;
  final bool prefillsTextChannel;
  final int? contextSize;
}

class BenchResult {
  const BenchResult({
    required this.tokensPerSecond,
    this.tokens,
    required this.elapsedSeconds,
    this.prefillTokensPerSecond,
    this.ttftMs,
    this.prefillMs,
    this.decodeMs,
    this.promptTokens,
    this.cachedPromptTokens,
    this.specAccPct,
    this.specMeanLen,
  });

  final double tokensPerSecond;
  final int? tokens;
  final double elapsedSeconds;
  final double? prefillTokensPerSecond;
  final double? ttftMs;
  final double? prefillMs;
  final double? decodeMs;
  final int? promptTokens;
  final int? cachedPromptTokens;
  final double? specAccPct;
  final double? specMeanLen;
}

/// Maps Tarkh effort levels to the values hosted APIs accept
/// (Groq / OpenAI: low, medium, high). Returns null when the field must be
/// omitted entirely, e.g. reasoning off, which hosted APIs do not accept
/// as `reasoning_effort: "none"` on every model.
String? _remoteReasoningEffort(String reasoning) => switch (reasoning) {
  'minimal' || 'low' => 'low',
  'medium' => 'medium',
  'high' || 'xhigh' || 'max' => 'high',
  _ => null,
};

Map<String, dynamic> buildChatRequest({
  required ChatSettings settings,
  required String text,
  List<QuantaAttachment> attachments = const [],
  List<Map<String, dynamic>> history = const [],
  bool stream = false,
  LlamaCapabilities? capabilities,
  bool disableThink = false,
  bool continueFinalMessage = false,
  int? maxTokensOverride,
  bool enforceResponseLanguage = false,
  AppLanguage? responseLanguageOverride,
  String? extraSystemPrompt,
  double? repeatPenaltyOverride,
}) {
  final effectiveMaxTokens = maxTokensOverride ?? settings.maxTokens;
  if (!settings.temperature.isFinite ||
      settings.temperature < 0 ||
      settings.temperature > 2) {
    throw FormatException(
      settings.language.text('Invalid temperature', 'Température invalide'),
    );
  }
  if (effectiveMaxTokens < 1 || effectiveMaxTokens > 131072) {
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

  final customSystem = settings.systemPrompt.trim();
  final activeResponseLang = responseLanguageOverride ?? settings.language;
  final hasExtraSystem =
      extraSystemPrompt != null && extraSystemPrompt.trim().isNotEmpty;
  final lengthHint = hasExtraSystem
      ? ''
      : settings.replyLength.chatDirective(activeResponseLang);
  final parts = <String>[
    if (customSystem.isNotEmpty) customSystem,
    if (lengthHint.isNotEmpty) lengthHint,
    if (hasExtraSystem) extraSystemPrompt.trim(),
    if (enforceResponseLanguage) activeResponseLang.responseLanguageDirective,
  ];
  final effectiveSystem = parts.join('\n\n');

  final List<Map<String, dynamic>> messagesPayload;
  if (continueFinalMessage) {
    if (history.isEmpty || history.last['role'] != 'assistant') {
      throw FormatException(
        settings.language.text(
          'No assistant response to continue',
          'Aucune réponse de l’assistant à poursuivre',
        ),
      );
    }
    messagesPayload = [
      if (effectiveSystem.isNotEmpty)
        {'role': 'system', 'content': effectiveSystem},
      ...history,
    ];
  } else {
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
        final detail = file.visionDetail ?? (file.fastVision ? 'low' : null);
        images.add({
          'type': 'image_url',
          'image_url': {
            'url': url,
            'detail': ?detail,
          },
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

    messagesPayload = [
      if (effectiveSystem.isNotEmpty)
        {'role': 'system', 'content': effectiveSystem},
      ...history,
      {
        'role': 'user',
        'content': images.isEmpty
            ? content.map((part) => part['text']).join('\n\n')
            // Some vision models need the image in context before the question.
            : [...images, ...content],
      },
    ];
  }

  final effectiveThink = disableThink ? false : settings.think;
  final reasoning = effectiveThink ? settings.effort : 'none';
  final model = settings.model.trim().isEmpty ? 'local' : settings.model.trim();

  // Hosted OpenAI-compatible APIs (Groq, OpenAI, ...) reject llama.cpp-only
  // sampling fields such as min_p / repeat_penalty and template kwargs with
  // "property 'min_p' is unsupported", so they get the standard OpenAI
  // payload. Confirmed local engines keep the full payload even on a
  // non-loopback address (LAN / Tailscale llama.cpp, Raspberry Pi 5 /
  // TarkhOS): a probed capabilities object or the llama.cpp protocol
  // identifies them, which a hosted API never has.
  final endpointHost = settings.endpoint.trim().isEmpty
      ? settings.host
      : (Uri.tryParse(settings.endpoint.trim())?.host ?? '');
  final protocol = settings.reasoningProtocol;
  final remoteApi =
      !settings.useEmbedded &&
      !isLoopbackHost(endpointHost) &&
      capabilities == null &&
      protocol != ReasoningProtocol.llamaCpp;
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
  final effectiveRepeatPenalty =
      (repeatPenaltyOverride ?? settings.repeatPenalty).clamp(1.0, 2.0);
  final customRepeatPenalty = (settings.repeatPenalty - 1.05).abs() > 1e-4;
  final includeLocalSampling =
      !remoteApi &&
      (settings.temperature > 0 ||
          repeatPenaltyOverride != null ||
          customRepeatPenalty);
  final effectivePresencePenalty = settings.presencePenalty > 0
      ? settings.presencePenalty.clamp(0.0, 2.0)
      : 0.0;
  return {
    'model': model,
    'temperature': settings.temperature,
    'top_p': settings.topP,
    if (includeLocalSampling) ...{
      if (settings.temperature > 0) 'min_p': 0.05,
      'repeat_penalty': effectiveRepeatPenalty,
      if (effectiveRepeatPenalty > 1.0001) 'repeat_last_n': 256,
    },
    if (effectivePresencePenalty > 0)
      'presence_penalty': effectivePresencePenalty,
    if (!remoteApi &&
        effectiveThink &&
        reasoning != 'none' &&
        settings.thinkingBudget > 0)
      'thinking_budget': settings.thinkingBudget,
    'max_tokens': effectiveMaxTokens,
    'stream': stream,
    'messages': messagesPayload,
    if (!remoteApi && continueFinalMessage) ...{
      'continue_final_message': true,
      'add_generation_prompt': false,
    },
    if (protocol != ReasoningProtocol.standard &&
        !zeroEffortInTemplate &&
        (!remoteApi || _remoteReasoningEffort(reasoning) != null))
      'reasoning_effort': remoteApi
          ? _remoteReasoningEffort(reasoning)
          : reasoning,
    // Suppress the Inkling thought channel before generation. A zero budget
    // alone can keep closing and reopening the same channel.
    if (thinkingToken != null)
      'logit_bias': {'$thinkingToken': -100}
    else if (!remoteApi && zeroEffortInTemplate)
      'reasoning_budget_tokens': 0,
    if (!remoteApi && hasTemplateArgs)
      'chat_template_kwargs': {
        'reasoning_effort': reasoning,
        'think': effectiveThink,
        'enable_thinking': effectiveThink && reasoning != 'none',
        'effort': disableThink ? 'none' : settings.effort,
        if (continueFinalMessage) ...{
          'continue_final_message': true,
          'add_generation_prompt': false,
        },
      },
  };
}

// Prepare the wire request separately so the archive and KV restore logic retain
// the actual user and assistant turns even when a repeated answer needs recovery.
Map<String, dynamic> prepareInklingTextChat(
  Map<String, dynamic> request,
  LlamaCapabilities? capabilities,
) {
  if (request['continue_final_message'] == true) {
    return request;
  }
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

final RegExp _closedThinkTagPattern = RegExp(r'<think>([\s\S]*?)</think>');
final RegExp _omniControlTagPattern = RegExp(
  r'<\|(?:tts_eos|tts_bos|spk_eos|spk_bos|audio_bos|audio_eos|audio_start|audio_end|listen|speak|im_end|im_start|endoftext)\|>',
);
final RegExp _partialOmniControlTagTailPattern = RegExp(
  r'<\|(?:t(?:ts(?:_(?:e(?:os?)?|b(?:os?)?))?)?|s(?:pk(?:_(?:e(?:os?)?|b(?:os?)?))?|p(?:e(?:ak?)?)?)?|a(?:udio(?:_(?:b(?:os?)?|e(?:os?|nd?)?|s(?:t(?:a(?:rt?)?)?)?))?)?|l(?:i(?:s(?:t(?:en?)?)?)?)?|i(?:m_(?:e(?:nd?)?|s(?:t(?:a(?:rt?)?)?)?))?)?$',
);

String stripControlTokens(String text) {
  if (!text.contains('<|')) return text;
  return text
      .replaceAll(_omniControlTagPattern, '')
      .replaceAll(_partialOmniControlTagTailPattern, '');
}

({String content, String reasoning}) splitThinkTags(
  String rawContent,
  String rawReasoning,
) {
  final cleanedRaw = stripControlTokens(rawContent);
  if (!cleanedRaw.contains('<think>')) {
    return (content: cleanedRaw.trimLeft(), reasoning: rawReasoning.trim());
  }
  var content = cleanedRaw;
  var reasoning = rawReasoning;
  content = content.replaceAllMapped(_closedThinkTagPattern, (match) {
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
      final duplex = entry['supports_duplex'];
      final advertisedCtx =
          (entry['context_window'] as num?)?.toInt() ??
          (entry['context_length'] as num?)?.toInt() ??
          (entry['max_model_len'] as num?)?.toInt();
      served[id] = ServedModel(
        id: id,
        contextSize: advertisedCtx != null && advertisedCtx > 0
            ? advertisedCtx
            : null,
        isLlamaCpp: entry['owned_by'] == 'llamacpp' || legacyModel != null,
        duplex: duplex is bool ? duplex : null,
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
      final defaultGen = props['default_generation_settings'];
      final serverCtx = defaultGen is Map
          ? (defaultGen['n_ctx'] as num?)?.toInt()
          : (props['n_ctx'] as num?)?.toInt();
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
        duplex: modalities is Map ? modalities['duplex'] as bool? : null,
        contextSize: serverCtx != null && serverCtx > 0 ? serverCtx : null,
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

  /// Best-effort fetch of live runtime telemetry (`GET /tarkh/telemetry`).
  /// Returns `null` silently on non-Tarkh servers or network errors.
  Future<EngineTelemetry?> fetchTelemetry(
    ExposurePolicy policy,
    String apiKey,
  ) async {
    try {
      final url = policy.openaiBaseUrl;
      final base = url.endsWith('/v1') ? url.substring(0, url.length - 3) : url;
      final data = await _jsonRequest(
        'GET',
        '$base/tarkh/telemetry',
        apiKey,
        timeout: const Duration(milliseconds: 1200),
      );
      return EngineTelemetry.fromJson(data);
    } catch (_) {
      return null;
    }
  }

  /// Best-effort fetch of optional `.steer` sidecar status (`GET /v1/tarkh/steer`).
  Future<SteerStatus?> fetchSteerStatus(
    ExposurePolicy policy,
    String apiKey,
  ) async {
    try {
      final url = policy.openaiBaseUrl;
      final base = url.endsWith('/v1') ? url.substring(0, url.length - 3) : url;
      final data = await _jsonRequest(
        'GET',
        '$base/v1/tarkh/steer',
        apiKey,
        timeout: const Duration(milliseconds: 1200),
      );
      return SteerStatus.fromJson(data);
    } catch (_) {
      return null;
    }
  }

  /// Live toggle of optional per-model `.steer` vector (`POST /v1/tarkh/steer`).
  Future<SteerStatus?> setSteerEnabled(
    ExposurePolicy policy,
    String apiKey, {
    required bool enabled,
    double? strength,
  }) async {
    final url = policy.openaiBaseUrl;
    final base = url.endsWith('/v1') ? url.substring(0, url.length - 3) : url;
    final body = <String, dynamic>{'enabled': enabled};
    if (strength != null) body['strength'] = strength;
    final data = await _jsonRequest(
      'POST',
      '$base/v1/tarkh/steer',
      apiKey,
      body: body,
      timeout: const Duration(seconds: 4),
    );
    return SteerStatus.fromJson(data);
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
      final firstChoice = choices != null && choices.isNotEmpty
          ? choices.first as Map<String, dynamic>
          : null;
      final msg = firstChoice?['message'] as Map<String, dynamic>?;
      final finishReason = firstChoice?['finish_reason'] as String?;
      final timings = json['timings'] as Map<String, dynamic>?;
      final usage = json['usage'] as Map<String, dynamic>?;
      final promptDetails = usage?['prompt_tokens_details'] as Map<String, dynamic>?;
      final cachedN = (timings?['cache_n'] as num?)?.toInt() ??
          (promptDetails?['cached_tokens'] as num?)?.toInt();
      final evalPromptN = (timings?['prompt_n'] as num?)?.toInt();
      final totalPromptN = evalPromptN != null
          ? evalPromptN + (cachedN ?? 0)
          : (usage?['prompt_tokens'] as num?)?.toInt();
      final specDrafted = (timings?['spec_drafted'] as num?)?.toInt();
      final specAccepted = (timings?['spec_accepted'] as num?)?.toInt();
      final rawSpecAccPct = (timings?['spec_acc_pct'] as num?)?.toDouble();
      final specAccPct = (specDrafted != null && specDrafted > 0 && specAccepted != null)
          ? (100.0 * specAccepted / specDrafted)
          : (rawSpecAccPct != null && rawSpecAccPct.isFinite && rawSpecAccPct >= 0
                ? rawSpecAccPct
                : null);
      final rawSpecMean = (timings?['spec_mean_len'] as num?)?.toDouble();
      final specMeanLen = (rawSpecMean != null && rawSpecMean.isFinite && rawSpecMean > 0)
          ? rawSpecMean
          : null;
      final rawPpTps = (timings?['prompt_per_second'] as num?)?.toDouble();
      final ppTps = (rawPpTps != null && rawPpTps.isFinite && rawPpTps > 0)
          ? rawPpTps
          : null;
      final rawDecMs = (timings?['predicted_ms'] as num?)?.toDouble();
      final decMs = (rawDecMs != null && rawDecMs.isFinite && rawDecMs > 0)
          ? rawDecMs
          : null;
      yield ChatStreamEvent(
        contentDelta: (msg?['content'] as String?) ?? '',
        reasoningDelta:
            (msg?['reasoning_content'] ?? msg?['reasoning']) as String? ?? '',
        tokensPerSecond: (timings?['predicted_per_second'] as num?)?.toDouble(),
        tokens:
            (timings?['predicted_n'] as num?)?.toInt() ??
            (usage?['completion_tokens'] as num?)?.toInt(),
        prefillMilliseconds: (timings?['prompt_ms'] as num?)?.toDouble(),
        prefillTokensPerSecond: ppTps,
        decodeMilliseconds: decMs,
        cachedPromptTokens: cachedN,
        promptTokens: totalPromptN,
        finishReason: finishReason,
        specAccepted: specAccepted,
        specDrafted: specDrafted,
        specAccPct: specAccPct,
        specMeanLen: specMeanLen,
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
      final firstChoice = choices != null && choices.isNotEmpty
          ? choices.first as Map<String, dynamic>
          : null;
      final delta = firstChoice?['delta'] as Map<String, dynamic>?;
      final finishReason = firstChoice?['finish_reason'] as String?;

      final contentDelta = (delta?['content'] as String?) ?? '';
      final reasoningDelta =
          (delta?['reasoning_content'] ?? delta?['reasoning']) as String? ?? '';
      final tps = (timings?['predicted_per_second'] as num?)?.toDouble();
      final tok =
          (timings?['predicted_n'] as num?)?.toInt() ??
          (usage?['completion_tokens'] as num?)?.toInt();
      final prefill = (timings?['prompt_ms'] as num?)?.toDouble();
      final rawPpTps = (timings?['prompt_per_second'] as num?)?.toDouble();
      final ppTps = (rawPpTps != null && rawPpTps.isFinite && rawPpTps > 0)
          ? rawPpTps
          : null;
      final rawDecMs = (timings?['predicted_ms'] as num?)?.toDouble();
      final decMs = (rawDecMs != null && rawDecMs.isFinite && rawDecMs > 0)
          ? rawDecMs
          : null;
      final specDrafted = (timings?['spec_drafted'] as num?)?.toInt();
      final specAccepted = (timings?['spec_accepted'] as num?)?.toInt();
      final rawSpecAccPct = (timings?['spec_acc_pct'] as num?)?.toDouble();
      final specAccPct = (specDrafted != null && specDrafted > 0 && specAccepted != null)
          ? (100.0 * specAccepted / specDrafted)
          : (rawSpecAccPct != null && rawSpecAccPct.isFinite && rawSpecAccPct >= 0
                ? rawSpecAccPct
                : null);
      final rawSpecMean = (timings?['spec_mean_len'] as num?)?.toDouble();
      final specMeanLen = (rawSpecMean != null && rawSpecMean.isFinite && rawSpecMean > 0)
          ? rawSpecMean
          : null;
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
          ppTps != null ||
          decMs != null ||
          cached != null ||
          totalPrompt != null ||
          prefillProgress != null ||
          specAccPct != null ||
          specMeanLen != null ||
          (finishReason != null && finishReason.isNotEmpty)) {
        yield ChatStreamEvent(
          contentDelta: contentDelta,
          reasoningDelta: reasoningDelta,
          tokensPerSecond: tps,
          tokens: tok,
          prefillMilliseconds: prefill,
          prefillTokensPerSecond: ppTps,
          decodeMilliseconds: decMs,
          cachedPromptTokens: cached,
          promptTokens: totalPrompt,
          prefillProgress: prefillProgress,
          finishReason: finishReason,
          specAccepted: specAccepted,
          specDrafted: specDrafted,
          specAccPct: specAccPct,
          specMeanLen: specMeanLen,
        );
      }
    }
  }

  Future<bool> preencodeVisionFrame(
    ExposurePolicy policy,
    String apiKey, {
    required String dataUrl,
    String detail = 'low',
    Duration timeout = const Duration(seconds: 6),
  }) async {
    if (!policy.allowed || dataUrl.isEmpty) return false;
    try {
      final res = await _jsonRequest(
        'POST',
        '${policy.openaiBaseUrl}/vision/preencode',
        apiKey,
        timeout: timeout,
        body: {'image_url': dataUrl, 'detail': detail},
      );
      return res['cached'] == true;
    } catch (_) {
      return false;
    }
  }

  Future<void> unloadVision(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 2),
  }) async {
    if (!policy.allowed) return;
    try {
      await _jsonRequest(
        'POST',
        '${policy.openaiBaseUrl}/vision/unload',
        apiKey,
        timeout: timeout,
        body: const <String, dynamic>{},
      );
    } catch (_) {
      // Best-effort RAM reclaim
    }
  }

  /// Warms the system-prompt (or attached open-media prefix) KV + DeltaNet cache
  /// in the background while the user is typing/speaking so the next turn skips cold
  /// ViT + prompt prefill (zero wasted compute; preemptible by any foreground request).
  Future<bool> prewarmKv(
    ExposurePolicy policy,
    String apiKey, {
    required List<Map<String, dynamic>> messages,
    bool openMediaPrefix = false,
    Duration? timeout,
  }) async {
    if (!policy.allowed || messages.isEmpty) return false;
    try {
      final body = <String, dynamic>{'messages': messages};
      if (openMediaPrefix) body['open_media_prefix'] = true;
      final res = await _jsonRequest(
        'POST',
        '${policy.openaiBaseUrl}/kv/prewarm',
        apiKey,
        timeout: timeout ?? Duration(seconds: openMediaPrefix ? 12 : 6),
        body: body,
      );
      return res['prewarmed'] == true;
    } catch (_) {
      return false;
    }
  }

  /// Initializes an official MiniCPM-o 5.5 append-only `<unit>` full-duplex session.
  Future<bool> duplexInit(
    ExposurePolicy policy,
    String apiKey, {
    required String systemPrompt,
    Duration timeout = const Duration(seconds: 8),
  }) async {
    if (!policy.allowed) return false;
    try {
      final res = await _jsonRequest(
        'POST',
        '${policy.openaiBaseUrl}/duplex/init',
        apiKey,
        timeout: timeout,
        body: {'system_prompt': systemPrompt},
      );
      return res['ok'] == true;
    } catch (_) {
      return false;
    }
  }

  /// Lock-free <1 ms barge-in interrupt signal for active `/v1/duplex/unit` streams.
  Future<void> duplexInterrupt(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 2),
  }) async {
    if (!policy.allowed) return;
    try {
      await _jsonRequest(
        'POST',
        '${policy.openaiBaseUrl}/duplex/interrupt',
        apiKey,
        timeout: timeout,
        body: const <String, dynamic>{},
      );
    } catch (_) {
      // Best-effort instant interrupt
    }
  }

  /// Cleanly exits MiniCPM-o 5.5 duplex mode when closing Live Voice/Video.
  Future<void> duplexReset(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 2),
  }) async {
    if (!policy.allowed) return;
    try {
      await _jsonRequest(
        'POST',
        '${policy.openaiBaseUrl}/duplex/reset',
        apiKey,
        timeout: timeout,
        body: const <String, dynamic>{},
      );
    } catch (_) {
      // Best-effort reset
    }
  }

  /// Sends one passive (`force_listen: true`, non-streaming) `<unit>` containing ONLY a
  /// pre-encoded vision frame so `quanta_core` prefills the 24 visual tokens into DeltaNet + KV
  /// cache WHILE the user is still speaking (cutting live-video TTFT to ~260-400 ms!).
  Future<bool> duplexListenUnit(
    ExposurePolicy policy,
    String apiKey, {
    required String imageDataUrl,
    String detail = 'low',
    String? systemPrompt,
    Duration timeout = const Duration(seconds: 6),
  }) async {
    if (!policy.allowed || imageDataUrl.isEmpty) return false;
    try {
      final res = await _jsonRequest(
        'POST',
        '${policy.openaiBaseUrl}/duplex/unit',
        apiKey,
        timeout: timeout,
        body: <String, dynamic>{
          'stream': false,
          'image_url': imageDataUrl,
          'detail': detail,
          'force_listen': true,
          'force_speak': false,
          if (systemPrompt != null && systemPrompt.isNotEmpty)
            'system_prompt': systemPrompt,
        },
      );
      if (res['ignored'] == true) return false;
      return res['is_listen'] == true || res['unit_idx'] != null;
    } catch (_) {
      return false;
    }
  }

  /// Streams one append-only `<unit>` turn through MiniCPM-o 5.5's native full-duplex endpoint
  /// (zero history re-prefill, ~260-650 ms live video/barge-in TTFT on mobile!).
  Stream<ChatStreamEvent> streamDuplexUnit({
    required ExposurePolicy policy,
    required String apiKey,
    required http.Client requestClient,
    String? imageDataUrl,
    String detail = 'low',
    String? text,
    String? systemPrompt,
    int maxTokens = 96,
    bool forceSpeak = true,
    bool forceListen = false,
    bool finishTurn = true,
    double temperature = 0.0,
  }) async* {
    final body = <String, dynamic>{
      'stream': true,
      'max_tokens': maxTokens,
      'force_speak': forceSpeak,
      'force_listen': forceListen,
      'finish_turn': finishTurn,
      'temperature': temperature,
      if (imageDataUrl != null && imageDataUrl.isNotEmpty) ...{
        'image_url': imageDataUrl,
        'detail': detail,
      },
      if (text != null && text.isNotEmpty) 'text': text,
      if (systemPrompt != null && systemPrompt.isNotEmpty)
        'system_prompt': systemPrompt,
    };
    final req = http.Request(
      'POST',
      Uri.parse('${policy.openaiBaseUrl}/duplex/unit'),
    )..followRedirects = false;
    req.headers.addAll(_headers(apiKey, json: true));
    req.body = jsonEncode(body);

    const idleTimeout = Duration(minutes: 2);
    final streamed = await requestClient.send(req).timeout(idleTimeout);
    final response = streamed.stream.timeout(idleTimeout);
    if (streamed.statusCode != 200) {
      final rawErr = await response
          .transform(const Utf8Decoder(allowMalformed: true))
          .join();
      throw _responseError(streamed.statusCode, rawErr);
    }

    await for (final line in response
        .transform(const Utf8Decoder(allowMalformed: true))
        .transform(const LineSplitter())) {
      if (!line.startsWith('data:')) continue;
      final payload = line.substring(5).trim();
      if (payload.isEmpty || payload == '[DONE]') break;
      final Map<String, dynamic> obj;
      try {
        obj = jsonDecode(payload) as Map<String, dynamic>;
      } catch (_) {
        continue;
      }
      final duplexMeta = obj['duplex'] as Map<String, dynamic>?;
      final choices = obj['choices'] as List<dynamic>?;
      final firstChoice = choices != null && choices.isNotEmpty
          ? choices.first as Map<String, dynamic>
          : null;
      final delta = firstChoice?['delta'] as Map<String, dynamic>?;
      final content = (delta?['content'] as String?) ?? '';
      final finishReason = firstChoice?['finish_reason'] as String?;
      final rawTps = (duplexMeta?['predicted_per_second'] as num?)?.toDouble();
      final predN = (duplexMeta?['predicted_n'] as num?)?.toInt();
      final specAcc = (duplexMeta?['spec_accepted'] as num?)?.toInt();
      final specDr = (duplexMeta?['spec_drafted'] as num?)?.toInt();
      final predMs = (duplexMeta?['predicted_ms'] as num?)?.toDouble();
      if (content.isNotEmpty || finishReason != null || duplexMeta != null) {
        yield ChatStreamEvent(
          contentDelta: content,
          finishReason: finishReason,
          tokensPerSecond: (rawTps != null && rawTps.isFinite && rawTps > 0)
              ? rawTps
              : null,
          tokens: predN,
          decodeMilliseconds: predMs,
          specAccepted: specAcc,
          specDrafted: specDr,
          specAccPct: (specDr != null && specDr > 0 && specAcc != null)
              ? (100.0 * specAcc / specDr)
              : null,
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
      text:
          'Write a clean, idiomatic Python TokenBucketRateLimiter class with '
          'allow(cost=1) and time_until_ready(), then briefly explain its O(1) complexity.',
      stream: false,
      capabilities: capabilities,
    );

    final sw = Stopwatch()..start();
    final json = await _jsonRequest(
      'POST',
      '${policy.openaiBaseUrl}/chat/completions',
      settings.apiKey,
      timeout: const Duration(seconds: 90),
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
    final rawPp = (timings?['prompt_per_second'] as num?)?.toDouble();
    final pp = (rawPp != null && rawPp.isFinite && rawPp > 0) ? rawPp : null;
    final rawTtft = (timings?['prompt_ms'] as num?)?.toDouble();
    final ttft = (rawTtft != null && rawTtft.isFinite && rawTtft > 0)
        ? rawTtft
        : null;
    final rawDecMs = (timings?['predicted_ms'] as num?)?.toDouble();
    final decMs = (rawDecMs != null && rawDecMs.isFinite && rawDecMs > 0)
        ? rawDecMs
        : (tokens != null && tokens > 0 && tps > 0
              ? (tokens * 1000.0 / tps)
              : null);
    final cachedN = (timings?['cache_n'] as num?)?.toInt();
    final evalPromptN = (timings?['prompt_n'] as num?)?.toInt();
    final promptN = evalPromptN != null
        ? evalPromptN + (cachedN ?? 0)
        : (usage?['prompt_tokens'] as num?)?.toInt();
    final specDrafted = (timings?['spec_drafted'] as num?)?.toInt();
    final specAccepted = (timings?['spec_accepted'] as num?)?.toInt();
    final rawSpecAcc = (timings?['spec_acc_pct'] as num?)?.toDouble();
    final specAccPct = (specDrafted != null && specDrafted > 0 && specAccepted != null)
        ? (100.0 * specAccepted / specDrafted)
        : (rawSpecAcc != null && rawSpecAcc.isFinite && rawSpecAcc >= 0
              ? rawSpecAcc
              : null);
    final rawSpecMean = (timings?['spec_mean_len'] as num?)?.toDouble();
    final specMeanLen = (rawSpecMean != null && rawSpecMean.isFinite && rawSpecMean > 0)
        ? rawSpecMean
        : null;

    return BenchResult(
      tokensPerSecond: tps,
      tokens: tokens,
      elapsedSeconds: elapsed,
      prefillTokensPerSecond: pp,
      ttftMs: ttft,
      prefillMs: ttft,
      decodeMs: decMs,
      promptTokens: promptN,
      cachedPromptTokens: cachedN,
      specAccPct: specAccPct,
      specMeanLen: specMeanLen,
    );
  }
}
