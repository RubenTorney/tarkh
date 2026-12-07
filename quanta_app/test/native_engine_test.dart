import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('migrates legacy cache settings and preserves the new format', () async {
    final store = PrefsStore();
    SharedPreferences.setMockInitialValues({});
    expect((await store.load()).kvCacheFormat, KvCacheFormat.q8);
    SharedPreferences.setMockInitialValues({'quanta.quantizedKvCache': false});
    final oldSettings = await store.load();
    expect(oldSettings.kvCacheFormat, KvCacheFormat.f16);
    expect(oldSettings.visionEnabled, isTrue);
    await store.save(
      oldSettings.copyWith(
        kvCacheFormat: KvCacheFormat.q4,
        prefillThreads: 16,
        longContextTurbo: true,
        codecSpec: 'cyrillic',
        ramReserveGib: 6,
        visionEnabled: false,
      ),
    );
    final saved = await store.load();
    expect(saved.kvCacheFormat, KvCacheFormat.q4);
    expect(saved.prefillThreads, 16);
    expect(saved.longContextTurbo, isTrue);
    expect(saved.codecSpec, 'cyrillic');
    expect(saved.ramReserveGib, 6);
    expect(saved.visionEnabled, isFalse);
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
        'longContextTurbo': true,
        'codecSpec': 'latin,cyrillic',
        'ramReserveGib': 5,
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
      longContextTurbo: true,
      codecSpec: 'latin,cyrillic',
      ramReserveGib: 5,
    );
    expect(session.port, 43100);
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
}
