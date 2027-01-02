import 'package:material_ui/material_ui.dart';

import 'app_language.dart';
import 'download_source.dart';

enum ReasoningProtocol { automatic, standard, openAi, llamaCpp }

enum KvCacheFormat { f16, q8, q4 }

enum PowerProfile { eco, sweetSpot, max }

/// Global reply length preference synced across Chat and Tarkh Voice for all models.
enum ReplyLength {
  short,
  balanced,
  detailed;

  int get defaultChatMaxTokens => switch (this) {
    ReplyLength.short => 512,
    ReplyLength.balanced => 2048,
    ReplyLength.detailed => 4096,
  };

  int voiceMaxTokens(int globalMaxTokens) {
    final safeGlobal = globalMaxTokens.clamp(128, 131072);
    return switch (this) {
      ReplyLength.short => safeGlobal < 256 ? safeGlobal : 256,
      ReplyLength.balanced => safeGlobal < 640 ? safeGlobal : 640,
      ReplyLength.detailed => safeGlobal < 1536 ? 1536 : safeGlobal,
    };
  }

  String chatDirective(AppLanguage lang) => switch (this) {
    ReplyLength.short => lang == AppLanguage.fr
        ? 'Style de réponse : reste concis et va droit au but (2 à 4 phrases courtes).'
        : 'Response length preference: keep answers concise and direct (2 to 4 short sentences).',
    ReplyLength.balanced => '',
    ReplyLength.detailed => lang == AppLanguage.fr
        ? 'Style de réponse : donne une réponse complète, structurée et détaillée.'
        : 'Response length preference: provide a thorough, well-structured, detailed answer.',
  };

  ReplyLength get next => switch (this) {
    ReplyLength.short => ReplyLength.balanced,
    ReplyLength.balanced => ReplyLength.detailed,
    ReplyLength.detailed => ReplyLength.short,
  };
}

const List<String> effortLevels = [
  'none',
  'minimal',
  'low',
  'medium',
  'high',
  'xhigh',
  'max',
];

class ChatSettings {
  /// Computes the Auto hard thinking budget for [maxTokens], always reserving
  /// at least 25% of [maxTokens] for the final answer and capping at 4096.
  static int resolveAutoThinkingBudget(int maxTokens) {
    final safeMax = maxTokens < 1 ? 1 : maxTokens;
    final threeQuarters = (safeMax * 3) ~/ 4;
    if (threeQuarters <= 0) return 0;
    return threeQuarters > 4096 ? 4096 : threeQuarters;
  }

  const ChatSettings({
    this.useEmbedded = false,
    this.endpoint = '',
    this.contextSize = 4096,
    this.threads = 0,
    this.prefillThreads = 0,
    this.useGpuPrefill = false,
    this.useVkDecode = false,
    this.longContextTurbo = false,
    this.codecSpec = 'full',
    this.ramReserveGib = -1,
    this.powerProfile = PowerProfile.sweetSpot,
    this.cpuCapPercent = 85,
    this.gpuCapPercent = 80,
    this.adaptiveSpeculative = true,
    this.adaptiveThermal = true,
    this.kvCacheFormat = KvCacheFormat.q8,
    this.persistContext = true,
    this.reasoningProtocol = ReasoningProtocol.automatic,
    this.host = '127.0.0.1',
    this.port = 8080,
    this.model = 'local',
    this.apiKey = '',
    this.maxTokens = 2048,
    this.replyLength = ReplyLength.balanced,
    this.temperature = 0.6,
    this.topP = 0.95,
    this.repeatPenalty = 1.05,
    this.presencePenalty = -1.0,
    this.systemPrompt = '',
    this.effort = 'high',
    this.think = true,
    this.thinkingBudget = -1,
    this.webSearch = false,
    this.deepResearch = false,
    this.searxngUrl = '',
    this.autoCompact = true,
    this.visionEnabled = true,
    this.expertMode = false,
    this.themeMode = ThemeMode.system,
    this.language = AppLanguage.en,
    this.downloadSource = DownloadSource.auto,
  });

  final bool useEmbedded;
  final String endpoint;
  final int contextSize;
  final int threads;
  final int prefillThreads;
  final bool useGpuPrefill;
  final bool useVkDecode;
  final bool longContextTurbo;
  final String codecSpec;
  final int ramReserveGib;
  final PowerProfile powerProfile;
  final int cpuCapPercent;
  final int gpuCapPercent;
  final bool adaptiveSpeculative;
  final bool adaptiveThermal;
  final KvCacheFormat kvCacheFormat;
  final bool persistContext;
  final ReasoningProtocol reasoningProtocol;
  final String host;
  final int port;
  final String model;
  final String apiKey;
  final int maxTokens;
  final ReplyLength replyLength;
  final double temperature;
  final double topP;
  final double repeatPenalty;

  /// Presence penalty (`0.0..2.0`), or `-1.0` for Auto (applies anti-loop
  /// presence penalty automatically on Qwen4 models when `temperature > 0`).
  final double presencePenalty;
  bool get isPresencePenaltyAuto => presencePenalty < 0;
  final String systemPrompt;
  final String effort;
  final bool think;

  /// Hard thinking token cap (`-1` = Auto reserve >= 25% of `maxTokens` for final answer,
  /// `0` = Unlimited, `> 0` = exact hard cap before forcing `</think>`).
  final int thinkingBudget;
  bool get isThinkingBudgetAuto => thinkingBudget < 0;
  final bool webSearch;
  final bool deepResearch;
  final String searxngUrl;
  final bool autoCompact;
  final bool visionEnabled;
  final bool expertMode;
  final ThemeMode themeMode;
  final AppLanguage language;
  final DownloadSource downloadSource;

  ChatSettings copyWith({
    bool? useEmbedded,
    String? endpoint,
    int? contextSize,
    int? threads,
    int? prefillThreads,
    bool? useGpuPrefill,
    bool? useVkDecode,
    bool? longContextTurbo,
    String? codecSpec,
    int? ramReserveGib,
    PowerProfile? powerProfile,
    int? cpuCapPercent,
    int? gpuCapPercent,
    bool? adaptiveSpeculative,
    bool? adaptiveThermal,
    KvCacheFormat? kvCacheFormat,
    bool? persistContext,
    ReasoningProtocol? reasoningProtocol,
    String? host,
    int? port,
    String? model,
    String? apiKey,
    int? maxTokens,
    ReplyLength? replyLength,
    double? temperature,
    double? topP,
    double? repeatPenalty,
    double? presencePenalty,
    String? systemPrompt,
    String? effort,
    bool? think,
    int? thinkingBudget,
    bool? webSearch,
    bool? deepResearch,
    String? searxngUrl,
    bool? autoCompact,
    bool? visionEnabled,
    bool? expertMode,
    ThemeMode? themeMode,
    AppLanguage? language,
    DownloadSource? downloadSource,
  }) {
    return ChatSettings(
      useEmbedded: useEmbedded ?? this.useEmbedded,
      endpoint: endpoint ?? this.endpoint,
      contextSize: contextSize ?? this.contextSize,
      threads: threads ?? this.threads,
      prefillThreads: prefillThreads ?? this.prefillThreads,
      useGpuPrefill: useGpuPrefill ?? this.useGpuPrefill,
      useVkDecode: useVkDecode ?? this.useVkDecode,
      longContextTurbo: longContextTurbo ?? this.longContextTurbo,
      codecSpec: codecSpec ?? this.codecSpec,
      ramReserveGib: ramReserveGib ?? this.ramReserveGib,
      powerProfile: powerProfile ?? this.powerProfile,
      cpuCapPercent: cpuCapPercent ?? this.cpuCapPercent,
      gpuCapPercent: gpuCapPercent ?? this.gpuCapPercent,
      adaptiveSpeculative: adaptiveSpeculative ?? this.adaptiveSpeculative,
      adaptiveThermal: adaptiveThermal ?? this.adaptiveThermal,
      kvCacheFormat: kvCacheFormat ?? this.kvCacheFormat,
      persistContext: persistContext ?? this.persistContext,
      reasoningProtocol: reasoningProtocol ?? this.reasoningProtocol,
      host: host ?? this.host,
      port: port ?? this.port,
      model: model ?? this.model,
      apiKey: apiKey ?? this.apiKey,
      maxTokens: maxTokens ?? this.maxTokens,
      replyLength: replyLength ?? this.replyLength,
      temperature: temperature ?? this.temperature,
      topP: topP ?? this.topP,
      repeatPenalty: repeatPenalty ?? this.repeatPenalty,
      presencePenalty: presencePenalty ?? this.presencePenalty,
      systemPrompt: systemPrompt ?? this.systemPrompt,
      effort: effort ?? this.effort,
      think: think ?? this.think,
      thinkingBudget: thinkingBudget ?? this.thinkingBudget,
      webSearch: webSearch ?? this.webSearch,
      deepResearch: deepResearch ?? this.deepResearch,
      searxngUrl: searxngUrl ?? this.searxngUrl,
      autoCompact: autoCompact ?? this.autoCompact,
      visionEnabled: visionEnabled ?? this.visionEnabled,
      expertMode: expertMode ?? this.expertMode,
      themeMode: themeMode ?? this.themeMode,
      language: language ?? this.language,
      downloadSource: downloadSource ?? this.downloadSource,
    );
  }
}
