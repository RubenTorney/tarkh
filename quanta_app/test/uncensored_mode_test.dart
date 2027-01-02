import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/download_source.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _TestPrefsStore extends PrefsStore {
  _TestPrefsStore(this._settings);

  ChatSettings _settings;
  Set<String> _uncensored = const {};

  @override
  Future<ChatSettings> load() async => _settings;

  @override
  Future<void> save(ChatSettings settings) async {
    _settings = settings;
  }

  @override
  Future<Set<String>> loadUncensoredModels() async => _uncensored;

  @override
  Future<void> saveUncensoredModels(Set<String> modelIds) async {
    _uncensored = Set.unmodifiable(modelIds);
  }
}

class _TestLlamaClient extends LlamaClient {
  bool steerAvailable = true;
  bool steerEnabled = false;
  int setSteerCalls = 0;

  @override
  Future<SteerStatus?> fetchSteerStatus(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 4),
  }) async => SteerStatus(
    available: steerAvailable,
    enabled: steerEnabled,
    strength: 1.0,
    defaultStrength: 1.0,
    name: 'tarkh-v2-refusal',
  );

  @override
  Future<SteerStatus?> setSteerEnabled(
    ExposurePolicy policy,
    String apiKey, {
    required bool enabled,
    double? strength,
    Duration timeout = const Duration(seconds: 4),
  }) async {
    setSteerCalls++;
    steerEnabled = enabled;
    return SteerStatus(
      available: steerAvailable,
      enabled: steerEnabled,
      strength: strength ?? 1.0,
      defaultStrength: 1.0,
      name: 'tarkh-v2-refusal',
    );
  }

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(vision: false);

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => const [];
}

class _StubNativeEngine extends NativeEngine {
  _StubNativeEngine(this._files);

  final List<LocalModel> _files;
  int downloadBundleCalls = 0;

  @override
  Future<bool> available() async => true;

  @override
  Future<List<LocalModel>> list() async => _files;

  @override
  Future<BundleDownloadResult> downloadBundle({
    required String modelId,
    String modelName = '',
    required List<({String fileName, String url, int expectedBytes})> files,
    DownloadSource downloadSource = DownloadSource.auto,
  }) async {
    downloadBundleCalls++;
    return (ok: true, downloadedCount: files.length, totalBytes: 84000);
  }

  @override
  Future<TerminalDownloadState?> consumeTerminalDownloadState() async => null;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const stockMiniCpm5 = LocalModel(
    id: 'minicpm5_stock',
    name: 'MiniCPM5-15B-A2.5B-Tarkh-v2-L',
    fileName: 'MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh',
    bytes: 5600000000,
    isProjector: false,
    parts: 1,
    format: 'tarkh',
  );
  const stockQwen4 = LocalModel(
    id: 'qwen4_stock',
    name: 'Qwen4-35B-A3B-Tarkh-v2-M',
    fileName: 'Qwen4-35B-A3B-Tarkh-v2-M.tarkh',
    bytes: 7900000000,
    isProjector: false,
    parts: 1,
    format: 'tarkh',
  );
  const bakedAbliterated = LocalModel(
    id: 'minicpm5_ablit',
    name: 'MiniCPM5-15B-A2.5B-Abliterated-Tarkh-v2-L',
    fileName: 'MiniCPM5-15B-A2.5B-Abliterated-Tarkh-v2-L.tarkh',
    bytes: 5650000000,
    isProjector: false,
    parts: 1,
    format: 'tarkh',
  );
  const unsupportedModel = LocalModel(
    id: 'nanbeige_3b',
    name: 'Nanbeige4.3-3B-Q4_K_M',
    fileName: 'Nanbeige4.3-3B-Q4_K_M.gguf',
    bytes: 2100000000,
    isProjector: false,
    parts: 1,
    format: 'gguf',
  );
  const miniCpmSteerFile = LocalModel(
    id: 'steer_minicpm5',
    name: 'MiniCPM5-15B-A2.5B-Tarkh-v2.steer',
    fileName: 'MiniCPM5-15B-A2.5B-Tarkh-v2.steer',
    bytes: 84000,
    isProjector: false,
    isCompanion: true,
    parts: 1,
    format: 'steer',
  );

  group('Issue #50 per-model Uncensored mode', () {
    test('PrefsStore defaults to OFF and persists per-model IDs across restarts', () async {
      SharedPreferences.setMockInitialValues({});
      final store1 = PrefsStore();
      expect(await store1.loadUncensoredModels(), isEmpty);

      await store1.saveUncensoredModels({'minicpm5_stock'});
      final store2 = PrefsStore();
      final restored = await store2.loadUncensoredModels();
      expect(restored, contains('minicpm5_stock'));
      expect(restored, isNot(contains('qwen4_stock')));
    });

    test('supports per-model toggle, hides unsupported models, and isolates per-model state', () async {
      final prefs = _TestPrefsStore(
        const ChatSettings(useEmbedded: true),
      );
      final native = _StubNativeEngine([
        stockMiniCpm5,
        stockQwen4,
        bakedAbliterated,
        unsupportedModel,
        miniCpmSteerFile,
      ]);
      final client = _TestLlamaClient();
      final vm = ChatViewModel(
        prefsStore: prefs,
        nativeEngine: native,
        client: client,
      );
      addTearDown(vm.dispose);

      await vm.init();
      await vm.refreshLocalModels();

      // Support detection
      expect(vm.modelSupportsUncensored(stockMiniCpm5), isTrue);
      expect(vm.modelSupportsUncensored(stockQwen4), isTrue);
      expect(vm.modelSupportsUncensored(bakedAbliterated), isTrue);
      expect(vm.modelSupportsUncensored(unsupportedModel), isFalse);

      // OFF by default for stock models, ON natively for baked Abliterated
      expect(vm.isModelUncensored(stockMiniCpm5), isFalse);
      expect(vm.isModelUncensored(stockQwen4), isFalse);
      expect(vm.isModelUncensored(bakedAbliterated), isTrue);
      expect(vm.isBakedAbliteratedModel(bakedAbliterated), isTrue);

      // Toggling ON for MiniCPM5 persists ONLY for MiniCPM5 and does not leak to Qwen4
      final enabledOk = await vm.setModelUncensored(stockMiniCpm5, true);
      expect(enabledOk, isTrue);
      expect(vm.isModelUncensored(stockMiniCpm5), isTrue);
      expect(vm.isModelUncensored(stockQwen4), isFalse);
      expect(await prefs.loadUncensoredModels(), equals({'minicpm5_stock'}));
      // MiniCPM5 .steer was already present on disk -> zero download needed
      expect(native.downloadBundleCalls, 0);

      // Turning ON for Qwen4 when its .steer is missing auto-fetches the tiny sidecar
      final qwenOk = await vm.setModelUncensored(stockQwen4, true);
      expect(qwenOk, isTrue);
      expect(native.downloadBundleCalls, 1);
      expect(vm.isModelUncensored(stockQwen4), isTrue);

      // Turning OFF for MiniCPM5 leaves Qwen4 untouched
      await vm.setModelUncensored(stockMiniCpm5, false);
      expect(vm.isModelUncensored(stockMiniCpm5), isFalse);
      expect(vm.isModelUncensored(stockQwen4), isTrue);
      expect(await prefs.loadUncensoredModels(), equals({'qwen4_stock'}));

      // Unsupported model cannot be toggled ON
      expect(await vm.setModelUncensored(unsupportedModel, true), isFalse);
      expect(vm.isModelUncensored(unsupportedModel), isFalse);

      // Baked abliterated model never triggers .steer download
      final bakedBefore = native.downloadBundleCalls;
      expect(await vm.setModelUncensored(bakedAbliterated, true), isTrue);
      expect(native.downloadBundleCalls, bakedBefore);

      // Fresh app launch ALWAYS resets Uncensored toggle to OFF (unchecked) by default
      // for stock models even if a previous session had toggled one ON.
      final vmRestarted = ChatViewModel(
        prefsStore: prefs,
        nativeEngine: native,
        client: client,
      );
      addTearDown(vmRestarted.dispose);
      await vmRestarted.init();
      await vmRestarted.refreshLocalModels();
      expect(vmRestarted.isModelUncensored(stockMiniCpm5), isFalse);
      expect(vmRestarted.isModelUncensored(stockQwen4), isFalse);
      expect(vmRestarted.isModelUncensored(bakedAbliterated), isTrue);
    });
  });
}
