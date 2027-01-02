import 'dart:convert';
import 'dart:ui' show PlatformDispatcher;

import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../../domain/models/app_language.dart';
import '../../domain/models/chat_settings.dart';
import '../../domain/models/download_source.dart';
import '../../domain/models/peer_pairing.dart';
import 'native_engine.dart';

class PrefsStore {
  PrefsStore({this.systemLocalesResolver});

  final List<Locale> Function()? systemLocalesResolver;

  static const _kSavedPeers = 'quanta.savedPeers';
  static const _kFavoriteModels = 'quanta.favoriteModels';
  static const _kUncensoredModels = 'quanta.uncensoredModels';
  static const _kLastLoadedModelId = 'quanta.lastLoadedModelId';
  static const _kModelLastUsedMs = 'quanta.modelLastUsedMs';
  static const _kAutoUnloadOnExit = 'quanta.autoUnloadOnExit';
  static const _kEmbedded = 'quanta.embedded';
  static const _kEndpoint = 'quanta.endpoint';
  static const _kContext = 'quanta.context';
  static const _kLegacyKvCache = 'quanta.quantizedKvCache';
  static const _kKvCache = 'quanta.kvCacheFormat';
  static const _kThreads = 'quanta.threads';
  static const _kPrefillThreads = 'quanta.prefillThreads';
  static const _kGpuPrefill = 'quanta.useGpuPrefill';
  static const _kVkDecode = 'quanta.useVkDecode';
  static const _kLongContextTurbo = 'quanta.longContextTurbo';
  static const _kCodecSpec = 'quanta.codecSpec';
  static const _kRamReserveGib = 'quanta.ramReserveGib';
  static const _kPowerProfile = 'quanta.powerProfile';
  static const _kCpuCapPercent = 'quanta.cpuCapPercent';
  static const _kGpuCapPercent = 'quanta.gpuCapPercent';
  static const _kAdaptiveSpeculative = 'quanta.adaptiveSpeculative';
  static const _kAdaptiveThermal = 'quanta.adaptiveThermal';
  static const _kPersistContext = 'quanta.persistContext';
  static const _kReasoning = 'quanta.reasoningProtocol';
  static const _kHost = 'quanta.host';
  static const _kPort = 'quanta.port';
  static const _kModel = 'quanta.model';
  static const _kMaxTokens = 'quanta.maxTokens';
  static const _kReplyLength = 'quanta.replyLength';
  static const _kTemperature = 'quanta.temperature';
  static const _kTopP = 'quanta.topP';
  static const _kRepeatPenalty = 'quanta.repeatPenalty';
  static const _kPresencePenalty = 'quanta.presencePenalty';
  static const _kSystem = 'quanta.system';
  static const _kEffort = 'quanta.effort';
  static const _kThink = 'quanta.think';
  static const _kThinkingBudget = 'quanta.thinkingBudget';
  static const _kWebSearch = 'quanta.webSearch';
  static const _kDeepResearch = 'quanta.deepResearch';
  static const _kSearxngUrl = 'quanta.searxngUrl';
  static const _kAutoCompact = 'quanta.autoCompact';
  static const _kVisionEnabled = 'quanta.visionEnabled';
  static const _kExpertMode = 'quanta.expertMode';
  static const _kLanguage = 'quanta.language';
  static const _kDownloadSource = 'quanta.downloadSource';
  static const _kTheme = 'quanta.theme';
  static const _kDismissedUpdateVersion = 'quanta.dismissedUpdateVersion';
  static const _kOnboardingCompleted = 'quanta.onboardingCompletedV1';
  static const _kVoiceAvatarStyle = 'quanta.voiceAvatarStyle';
  static const _kOmniVoiceUrl = 'quanta.omniVoiceUrl';

  Future<ChatSettings> load() async {
    final prefs = await SharedPreferences.getInstance();
    final themeStr = prefs.getString(_kTheme);
    final themeMode = switch (themeStr) {
      'light' => ThemeMode.light,
      'dark' => ThemeMode.dark,
      _ => ThemeMode.system,
    };
    final effort = prefs.getString(_kEffort) ?? 'high';
    final cacheFormat = switch (prefs.getString(_kKvCache)) {
      'f16' => KvCacheFormat.f16,
      'q4' => KvCacheFormat.q4,
      'q8' => KvCacheFormat.q8,
      _ =>
        prefs.getBool(_kLegacyKvCache) == false
            ? KvCacheFormat.f16
            : KvCacheFormat.q8,
    };
    return ChatSettings(
      useEmbedded:
          prefs.getBool(_kEmbedded) ??
          (NativeEngine.isAndroid && !prefs.containsKey(_kHost)),
      endpoint: prefs.getString(_kEndpoint) ?? '',
      contextSize: (prefs.getInt(_kContext) ?? 4096).clamp(512, 262144),
      threads: (prefs.getInt(_kThreads) ?? 0).clamp(0, 16),
      prefillThreads: (prefs.getInt(_kPrefillThreads) ?? 0).clamp(0, 16),
      useGpuPrefill: prefs.getBool(_kGpuPrefill) ?? false,
      useVkDecode: prefs.getBool(_kVkDecode) ?? false,
      longContextTurbo: prefs.getBool(_kLongContextTurbo) ?? false,
      codecSpec: prefs.getString(_kCodecSpec) ?? 'full',
      ramReserveGib: (prefs.getInt(_kRamReserveGib) ?? -1).clamp(-1, 12),
      powerProfile: PowerProfile.values.firstWhere(
        (value) => value.name == prefs.getString(_kPowerProfile),
        orElse: () => PowerProfile.sweetSpot,
      ),
      cpuCapPercent: (prefs.getInt(_kCpuCapPercent) ?? 85).clamp(50, 100),
      gpuCapPercent: (prefs.getInt(_kGpuCapPercent) ?? 80).clamp(0, 100),
      adaptiveSpeculative: prefs.getBool(_kAdaptiveSpeculative) ?? true,
      adaptiveThermal: prefs.getBool(_kAdaptiveThermal) ?? true,
      kvCacheFormat: cacheFormat,
      persistContext: prefs.getBool(_kPersistContext) ?? true,
      reasoningProtocol: ReasoningProtocol.values.firstWhere(
        (value) => value.name == prefs.getString(_kReasoning),
        orElse: () => ReasoningProtocol.automatic,
      ),
      host: prefs.getString(_kHost) ?? '127.0.0.1',
      port: prefs.getInt(_kPort) ?? 8080,
      model: prefs.getString(_kModel) ?? 'local',
      maxTokens: prefs.getInt(_kMaxTokens) ?? 2048,
      replyLength: ReplyLength.values.firstWhere(
        (v) => v.name == prefs.getString(_kReplyLength),
        orElse: () => ReplyLength.balanced,
      ),
      temperature: (prefs.getDouble(_kTemperature) ?? 0.6).clamp(0, 2),
      topP: (prefs.getDouble(_kTopP) ?? 0.95).clamp(0.05, 1),
      repeatPenalty: (prefs.getDouble(_kRepeatPenalty) ?? 1.05).clamp(1.0, 2.0),
      presencePenalty: switch (prefs.getDouble(_kPresencePenalty)) {
        null => -1.0,
        final v when v < 0 => -1.0,
        final v => v.clamp(0.0, 2.0),
      },
      systemPrompt: prefs.getString(_kSystem) ?? '',
      effort: effortLevels.contains(effort) ? effort : 'high',
      think: prefs.getBool(_kThink) ?? true,
      thinkingBudget: switch (prefs.getInt(_kThinkingBudget)) {
        null => -1,
        final v when v < 0 => -1,
        final v => v.clamp(0, 32768),
      },
      webSearch: prefs.getBool(_kWebSearch) ?? false,
      deepResearch: prefs.getBool(_kDeepResearch) ?? false,
      searxngUrl: (prefs.getString(_kSearxngUrl) ?? '').trim(),
      autoCompact: prefs.getBool(_kAutoCompact) ?? true,
      visionEnabled: prefs.getBool(_kVisionEnabled) ?? true,
      expertMode: prefs.getBool(_kExpertMode) ?? false,
      themeMode: themeMode,
      language:
          AppLanguage.fromCode(prefs.getString(_kLanguage)) ??
          _detectSystemLanguage(),
      downloadSource: DownloadSource.fromCode(
        prefs.getString(_kDownloadSource),
      ),
    );
  }

  AppLanguage _detectSystemLanguage() {
    if (systemLocalesResolver != null) {
      return AppLanguage.fromLocales(systemLocalesResolver!());
    }
    try {
      final dispatcher = WidgetsBinding.instance.platformDispatcher;
      return AppLanguage.fromLocales(
        dispatcher.locales,
        fallback: dispatcher.locale,
      );
    } catch (_) {
      final dispatcher = PlatformDispatcher.instance;
      return AppLanguage.fromLocales(
        dispatcher.locales,
        fallback: dispatcher.locale,
      );
    }
  }

  /// Persiste les réglages hors clé API (jamais stockée sur disque).
  Future<void> save(ChatSettings settings) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool(_kEmbedded, settings.useEmbedded);
    await prefs.setString(_kEndpoint, settings.endpoint);
    await prefs.setInt(_kContext, settings.contextSize);
    await prefs.setInt(_kThreads, settings.threads);
    await prefs.setInt(_kPrefillThreads, settings.prefillThreads);
    await prefs.setBool(_kGpuPrefill, settings.useGpuPrefill);
    await prefs.setBool(_kVkDecode, settings.useVkDecode);
    await prefs.setBool(_kLongContextTurbo, settings.longContextTurbo);
    await prefs.setString(_kCodecSpec, settings.codecSpec);
    await prefs.setInt(_kRamReserveGib, settings.ramReserveGib);
    await prefs.setString(_kPowerProfile, settings.powerProfile.name);
    await prefs.setInt(_kCpuCapPercent, settings.cpuCapPercent.clamp(50, 100));
    await prefs.setInt(_kGpuCapPercent, settings.gpuCapPercent.clamp(0, 100));
    await prefs.setBool(_kAdaptiveSpeculative, settings.adaptiveSpeculative);
    await prefs.setBool(_kAdaptiveThermal, settings.adaptiveThermal);
    await prefs.setString(_kKvCache, settings.kvCacheFormat.name);
    await prefs.setBool(_kPersistContext, settings.persistContext);
    await prefs.setString(_kReasoning, settings.reasoningProtocol.name);
    await prefs.setString(_kHost, settings.host);
    await prefs.setInt(_kPort, settings.port);
    await prefs.setString(_kModel, settings.model);
    await prefs.setInt(_kMaxTokens, settings.maxTokens);
    await prefs.setString(_kReplyLength, settings.replyLength.name);
    await prefs.setDouble(_kTemperature, settings.temperature);
    await prefs.setDouble(_kTopP, settings.topP);
    await prefs.setDouble(_kRepeatPenalty, settings.repeatPenalty);
    await prefs.setDouble(_kPresencePenalty, settings.presencePenalty);
    await prefs.setString(_kSystem, settings.systemPrompt);
    await prefs.setString(_kEffort, settings.effort);
    await prefs.setBool(_kThink, settings.think);
    await prefs.setInt(_kThinkingBudget, settings.thinkingBudget);
    await prefs.setBool(_kWebSearch, settings.webSearch);
    await prefs.setBool(_kDeepResearch, settings.deepResearch);
    await prefs.setString(_kSearxngUrl, settings.searxngUrl.trim());
    await prefs.setBool(_kAutoCompact, settings.autoCompact);
    await prefs.setBool(_kVisionEnabled, settings.visionEnabled);
    await prefs.setBool(_kExpertMode, settings.expertMode);
    await prefs.setString(_kTheme, settings.themeMode.name);
    await prefs.setString(_kLanguage, settings.language.name);
    await prefs.setString(_kDownloadSource, settings.downloadSource.code);
  }

  Future<List<SavedPeer>> loadSavedPeers() async {
    if (runtimeType != PrefsStore) return const [];
    try {
      final prefs = await SharedPreferences.getInstance();
      return SavedPeer.decodeList(prefs.getString(_kSavedPeers));
    } catch (_) {
      return const [];
    }
  }

  Future<void> saveSavedPeers(List<SavedPeer> peers) async {
    if (runtimeType != PrefsStore) return;
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(_kSavedPeers, SavedPeer.encodeList(peers));
    } catch (_) {}
  }

  Future<bool> loadAutoUnloadOnExit() async {
    if (runtimeType != PrefsStore) return true;
    try {
      final prefs = await SharedPreferences.getInstance();
      return prefs.getBool(_kAutoUnloadOnExit) ?? true;
    } catch (_) {
      return true;
    }
  }

  Future<void> saveAutoUnloadOnExit(bool enabled) async {
    if (runtimeType != PrefsStore) return;
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setBool(_kAutoUnloadOnExit, enabled);
    } catch (_) {}
  }

  Future<Set<String>> loadFavoriteModels() async {
    if (runtimeType != PrefsStore) return const {};
    try {
      final prefs = await SharedPreferences.getInstance();
      final list = prefs.getStringList(_kFavoriteModels);
      if (list == null) return const {};
      return list.where((e) => e.trim().isNotEmpty).toSet();
    } catch (_) {
      return const {};
    }
  }

  Future<void> saveFavoriteModels(Set<String> favorites) async {
    if (runtimeType != PrefsStore) return;
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setStringList(
        _kFavoriteModels,
        favorites.where((e) => e.trim().isNotEmpty).toList()..sort(),
      );
    } catch (_) {}
  }

  Future<Set<String>> loadUncensoredModels() async {
    if (runtimeType != PrefsStore) return const {};
    try {
      final prefs = await SharedPreferences.getInstance();
      final list = prefs.getStringList(_kUncensoredModels);
      if (list == null) return const {};
      return list.where((e) => e.trim().isNotEmpty).toSet();
    } catch (_) {
      return const {};
    }
  }

  Future<void> saveUncensoredModels(Set<String> modelIds) async {
    if (runtimeType != PrefsStore) return;
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setStringList(
        _kUncensoredModels,
        modelIds.where((e) => e.trim().isNotEmpty).toList()..sort(),
      );
    } catch (_) {}
  }

  Future<String?> loadLastLoadedModelId() async {
    if (runtimeType != PrefsStore) return null;
    try {
      final prefs = await SharedPreferences.getInstance();
      final id = prefs.getString(_kLastLoadedModelId)?.trim();
      return (id == null || id.isEmpty) ? null : id;
    } catch (_) {
      return null;
    }
  }

  Future<void> saveLastLoadedModelId(String? modelId) async {
    if (runtimeType != PrefsStore) return;
    try {
      final prefs = await SharedPreferences.getInstance();
      final trimmed = modelId?.trim();
      if (trimmed == null || trimmed.isEmpty) {
        await prefs.remove(_kLastLoadedModelId);
      } else {
        await prefs.setString(_kLastLoadedModelId, trimmed);
      }
    } catch (_) {}
  }

  Future<Map<String, int>> loadModelLastUsed() async {
    if (runtimeType != PrefsStore) return const {};
    try {
      final prefs = await SharedPreferences.getInstance();
      final raw = prefs.getString(_kModelLastUsedMs);
      if (raw == null || raw.isEmpty) return const {};
      final decoded = jsonDecode(raw);
      if (decoded is! Map) return const {};
      final out = <String, int>{};
      decoded.forEach((key, value) {
        if (key is String && key.trim().isNotEmpty && value is num) {
          out[key] = value.toInt();
        }
      });
      return out;
    } catch (_) {
      return const {};
    }
  }

  Future<void> saveModelLastUsed(Map<String, int> lastUsed) async {
    if (runtimeType != PrefsStore) return;
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(_kModelLastUsedMs, jsonEncode(lastUsed));
    } catch (_) {}
  }

  Future<String?> loadDismissedUpdateVersion() async {
    if (runtimeType != PrefsStore) return null;
    try {
      final prefs = await SharedPreferences.getInstance();
      final v = prefs.getString(_kDismissedUpdateVersion)?.trim();
      return (v == null || v.isEmpty) ? null : v;
    } catch (_) {
      return null;
    }
  }

  Future<void> saveDismissedUpdateVersion(String? version) async {
    if (runtimeType != PrefsStore) return;
    try {
      final prefs = await SharedPreferences.getInstance();
      final trimmed = version?.trim();
      if (trimmed == null || trimmed.isEmpty) {
        await prefs.remove(_kDismissedUpdateVersion);
      } else {
        await prefs.setString(_kDismissedUpdateVersion, trimmed);
      }
    } catch (_) {}
  }

  /// Returns `true` if onboarding was already completed or dismissed.
  /// Subclasses in unit tests default to `true` unless overridden so existing
  /// widget tests are not interrupted by the first-run modal.
  Future<bool> loadOnboardingCompleted() async {
    if (runtimeType != PrefsStore) return true;
    try {
      final prefs = await SharedPreferences.getInstance();
      return prefs.getBool(_kOnboardingCompleted) ?? false;
    } catch (_) {
      return true;
    }
  }

  Future<void> saveOnboardingCompleted(bool completed) async {
    if (runtimeType != PrefsStore) return;
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setBool(_kOnboardingCompleted, completed);
    } catch (_) {}
  }

  Future<String> loadVoiceAvatarStyle() async {
    if (runtimeType != PrefsStore) return 'spectralOrb';
    try {
      final prefs = await SharedPreferences.getInstance();
      final v = prefs.getString(_kVoiceAvatarStyle)?.trim();
      return (v == null || v.isEmpty) ? 'spectralOrb' : v;
    } catch (_) {
      return 'spectralOrb';
    }
  }

  Future<void> saveVoiceAvatarStyle(String style) async {
    if (runtimeType != PrefsStore) return;
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(_kVoiceAvatarStyle, style.trim());
    } catch (_) {}
  }

  Future<String> loadOmniVoiceUrl() async {
    if (runtimeType != PrefsStore) return '';
    try {
      final prefs = await SharedPreferences.getInstance();
      return (prefs.getString(_kOmniVoiceUrl) ?? '').trim();
    } catch (_) {
      return '';
    }
  }

  Future<void> saveOmniVoiceUrl(String url) async {
    if (runtimeType != PrefsStore) return;
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString(_kOmniVoiceUrl, url.trim());
    } catch (_) {}
  }
}
