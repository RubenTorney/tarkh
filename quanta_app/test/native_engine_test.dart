import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('migrates legacy cache settings, defaults to sweetSpot & persists expertMode', () async {
    final store = PrefsStore();
    SharedPreferences.setMockInitialValues({});
    final defaults = await store.load();
    expect(defaults.kvCacheFormat, KvCacheFormat.q8);
    expect(defaults.threads, 0);
    expect(defaults.useVkDecode, isFalse);
    expect(defaults.powerProfile, PowerProfile.sweetSpot);
    expect(defaults.cpuCapPercent, 85);
    expect(defaults.gpuCapPercent, 80);
    expect(defaults.adaptiveSpeculative, isTrue);
    expect(defaults.adaptiveThermal, isTrue);
    expect(defaults.expertMode, isFalse);

    SharedPreferences.setMockInitialValues({'quanta.quantizedKvCache': false});
    final oldSettings = await store.load();
    expect(oldSettings.kvCacheFormat, KvCacheFormat.f16);
    expect(oldSettings.visionEnabled, isTrue);
    expect(oldSettings.powerProfile, PowerProfile.sweetSpot);
    await store.save(
      oldSettings.copyWith(
        kvCacheFormat: KvCacheFormat.q4,
        threads: 4,
        prefillThreads: 16,
        useVkDecode: true,
        longContextTurbo: true,
        codecSpec: 'cyrillic',
        ramReserveGib: 6,
        visionEnabled: false,
        adaptiveSpeculative: false,
        adaptiveThermal: false,
        expertMode: true,
      ),
    );
    final saved = await store.load();
    expect(saved.kvCacheFormat, KvCacheFormat.q4);
    expect(saved.threads, 4);
    expect(saved.prefillThreads, 16);
    expect(saved.useVkDecode, isTrue);
    expect(saved.longContextTurbo, isTrue);
    expect(saved.codecSpec, 'cyrillic');
    expect(saved.ramReserveGib, 6);
    expect(saved.visionEnabled, isFalse);
    expect(saved.adaptiveSpeculative, isFalse);
    expect(saved.adaptiveThermal, isFalse);
    expect(saved.expertMode, isTrue);
  });

  test('passes context, cache and independent CPU limits to Android', () async {
    const channel = MethodChannel('dev.quanta/native_engine');
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(channel, (call) async {
      expect(call.method, 'start');
      expect(call.arguments, {
        'id': 'model.gguf',
        'projector': null,
        'context': 131072,
        'threads': 16,
        'prefillThreads': 8,
        'kvCacheFormat': 'q4',
        'useGpuPrefill': true,
        'useVkDecode': true,
        'longContextTurbo': true,
        'codecSpec': 'latin,cyrillic',
        'ramReserveGib': 5,
        'powerProfile': 'eco',
        'cpuCapPercent': 65,
        'gpuCapPercent': 40,
        'adaptiveSpeculative': false,
        'adaptiveThermal': true,
      });
      return {'port': 43100, 'key': 'test-only-key'};
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
    final session = await NativeEngine(channel: channel).start(
      id: 'model.gguf',
      projectorId: null,
      contextSize: 131072,
      threads: 16,
      prefillThreads: 8,
      kvCacheFormat: KvCacheFormat.q4,
      useGpuPrefill: true,
      useVkDecode: true,
      longContextTurbo: true,
      codecSpec: 'latin,cyrillic',
      ramReserveGib: 5,
      powerProfile: PowerProfile.eco,
      cpuCapPercent: 65,
      gpuCapPercent: 40,
      adaptiveSpeculative: false,
      adaptiveThermal: true,
    );
    expect(session.port, 43100);
  });

  test('KvRamBudget computes exact anti-crash ceiling for Nanbeige, Qwen4 & MiniCPM5', () {
    // 6 GB Android phone with Nanbeige4.3-3B (44L, 71.5 KiB/tok K8V4)
    final nb6 = KvRamBudget.compute(
      deviceTotalRamMb: 6144,
      modelName: 'Nanbeige4.3-3B-Q4_K_M.gguf',
      modelFileBytes: 2400 * 1024 * 1024,
      kvCacheFormat: KvCacheFormat.q8,
      isAndroid: true,
    );
    expect(nb6.kvBytesPerTok, 73216);
    expect(nb6.maxSafeRamCtx, inInclusiveRange(2048, 18432));
    expect(nb6.maxSafeRamCtx % 1024, 0);

    // 12 GB Android phone with Qwen4-35B-A3B (10 full-attn layers, 8.125 KiB/tok K8V4)
    final q4_12 = KvRamBudget.compute(
      deviceTotalRamMb: 12288,
      modelName: 'Qwen4-35B-A3B-Q4Core.gguf',
      modelFileBytes: 10800 * 1024 * 1024,
      kvCacheFormat: KvCacheFormat.q8,
      isAndroid: true,
    );
    expect(q4_12.kvBytesPerTok, 8320);
    expect(q4_12.maxSafeRamCtx, greaterThanOrEqualTo(65536));

    // MiniCPM5-15B exact KV per token in K8V4 vs FP16
    final cpmK8 = KvRamBudget.compute(
      deviceTotalRamMb: 12288,
      modelName: 'MiniCPM5-15B-A2.5B.gguf',
      modelFileBytes: 5200 * 1024 * 1024,
      kvCacheFormat: KvCacheFormat.q8,
      isAndroid: true,
    );
    final cpmF16 = KvRamBudget.compute(
      deviceTotalRamMb: 12288,
      modelName: 'MiniCPM5-15B-A2.5B.gguf',
      modelFileBytes: 5200 * 1024 * 1024,
      kvCacheFormat: KvCacheFormat.f16,
      isAndroid: true,
    );
    expect(cpmK8.kvBytesPerTok, 11648);
    expect(cpmF16.kvBytesPerTok, 28672);
    expect(cpmK8.maxSafeRamCtx, greaterThanOrEqualTo(cpmF16.maxSafeRamCtx));

    // Native .tarkh Qwen4 splits PLE into qwen4_ple.tarkh — must NOT subtract 5.4 GB PLE!
    final q4Tarkh = KvRamBudget.compute(
      deviceTotalRamMb: 12288,
      modelName: 'Qwen4-35B-A3B-Tarkh-v2.tarkh',
      modelFileBytes: 9438519104, // 8.79 GiB
      kvCacheFormat: KvCacheFormat.q8,
      isAndroid: true,
    );
    expect(q4Tarkh.activeWeightsMib, greaterThan(9000.0));
    expect(q4Tarkh.supportsUfsSpill, isTrue);
    expect(q4Tarkh.usesUfsSpill(65536), isTrue);
  });

  test('uses separate native operations for resume and purge', () async {
    const channel = MethodChannel('dev.quanta/native_engine');
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    final calls = <MethodCall>[];
    messenger.setMockMethodCallHandler(channel, (call) async {
      calls.add(call);
      return call.method == 'restoreCache' ? true : null;
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
    final engine = NativeEngine(channel: channel);
    await engine.saveCache('chat-1');
    expect(await engine.restoreCache('chat-1'), isTrue);
    await engine.deleteChatCache('chat-1');
    await engine.purgeCache();
    expect(calls.map((call) => call.method), [
      'saveCache',
      'restoreCache',
      'deleteChatCache',
      'purgeCache',
    ]);
    expect(calls.first.arguments, {'chat': 'chat-1'});
    expect(calls.last.arguments, isNull);
  });

  test('classifies companion .pack drafters and quanta_core-only models cleanly', () {
    final pack = LocalModel.fromMap({
      'id': 'grp/qwen4-dflash2-q4.pack',
      'name': 'qwen4-dflash2-q4.pack',
      'bytes': 222298112,
      'projector': false,
      'companion': true,
      'parts': 1,
    });
    expect(pack.isCompanion, isTrue);
    expect(pack.isProjector, isFalse);

    final qwen4 = LocalModel.fromMap({
      'id': 'grp/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf',
      'name': 'Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf',
      'bytes': 10844792422,
      'projector': false,
      'parts': 1,
    });
    expect(qwen4.isCompanion, isFalse);
    expect(qwen4.requiresQuantaCore, isTrue);

    final minicpm5 = LocalModel.fromMap({
      'id': 'grp/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf',
      'name': 'MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf',
      'bytes': 5476083302,
      'projector': false,
      'parts': 1,
    });
    expect(minicpm5.requiresQuantaCore, isTrue);

    final generic = LocalModel.fromMap({
      'id': 'grp/gemma-3-4b-it-Q4_K_M.gguf',
      'name': 'gemma-3-4b-it-Q4_K_M.gguf',
      'bytes': 2500000000,
      'projector': false,
      'parts': 1,
    });
    expect(generic.requiresQuantaCore, isFalse);
  });
}
