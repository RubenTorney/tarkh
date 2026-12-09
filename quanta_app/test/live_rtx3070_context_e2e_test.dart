import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/data/services/chat_archive.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _LiveLocalNativeEngine extends NativeEngine {
  @override
  Future<bool> available() async => false;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  final livePort = int.tryParse(Platform.environment['TARKH_LIVE_PORT'] ?? '');

  test(
    'LIVE RTX 3070 E2E: preserves personal facts + web results + KV cache prefix across web searches and chat reload',
    () async {
      // Allow real localhost llama-server + real DuckDuckGo/Wikipedia HTTPS in this live E2E test.
      HttpOverrides.global = null;
      SharedPreferences.setMockInitialValues({});

      final archiveDir = await Directory.systemTemp.createTemp('tarkh-live-e2e-');
      addTearDown(() => archiveDir.delete(recursive: true));

      Future<ChatViewModel> makeVm() async {
        final vm = ChatViewModel(
          prefsStore: PrefsStore(),
          nativeEngine: _LiveLocalNativeEngine(),
          chatArchive: ChatArchive(archiveDir.path),
        );
        await vm.init();
        vm.updateSettings(
          vm.settings.copyWith(
            useEmbedded: false,
            host: '127.0.0.1',
            port: livePort!,
            language: AppLanguage.fr,
            webSearch: true,
            think: false,
            temperature: 0.1,
            maxTokens: 256,
          ),
        );
        await vm.refreshModel();
        return vm;
      }

      final vm = await makeVm();
      addTearDown(vm.dispose);

      // Turn 1: User states a unique personal fact (even with Web Search toggled ON).
      expect(
        await vm.sendMessage(
          'Bonjour ! Pour info, mon projet interne s’appelle Projet Orion-7742 et mon budget est de 4200 euros. Confirme simplement que tu l’as bien noté.',
        ),
        isTrue,
      );
      final r1 = vm.messages.last;
      stdout.writeln('[TURN 1] ${r1.stats} | reply: ${r1.text}');
      expect(r1.isError, isFalse);
      expect(r1.text.isNotEmpty, isTrue);

      // Turn 2: Live Web Search on a completely different factual topic.
      expect(
        await vm.sendMessage(
          'Recherche sur le web les caractéristiques principales du Samsung Galaxy S24 Ultra (processeur et batterie).',
        ),
        isTrue,
      );
      final r2 = vm.messages.last;
      final u2 = vm.messages[vm.messages.length - 2];
      stdout.writeln(
        '[TURN 2 WEB] sources=${r2.webSources.length} | cached=${r2.cachedTokens}/${r2.promptTokens} | ${r2.stats} | reply: ${r2.text}',
      );
      expect(r2.isError, isFalse);
      expect(r2.webSources, isNotEmpty, reason: 'Live web search should return sources');
      expect(u2.text, isNot(contains('[Résultats de recherche Web')));
      expect(u2.contextText, contains('[Résultats de recherche Web'));

      // Turn 3: Follow-up referencing BOTH Turn-2 web facts AND Turn-1 personal fact!
      expect(
        await vm.sendMessage(
          'Rappelle-moi deux choses : (1) le nom exact de mon projet interne et mon budget du début, et (2) le processeur du Galaxy S24 Ultra d’après la recherche précédente.',
        ),
        isTrue,
      );
      final r3 = vm.messages.last;
      stdout.writeln(
        '[TURN 3 RECALL] sources=${r3.webSources.length} | cached=${r3.cachedTokens}/${r3.promptTokens} | ${r3.stats} | reply: ${r3.text}',
      );
      expect(r3.isError, isFalse);
      expect(
        r3.webSources,
        isEmpty,
        reason: 'Pure recall follow-up should skip noisy DuckDuckGo search',
      );
      expect(
        r3.cachedTokens ?? 0,
        greaterThan(50),
        reason: 'Turn 3 MUST hit llama-server KV prompt cache prefix from Turn 1+2!',
      );
      expect(r3.text, contains('Orion-7742'));
      expect(r3.text.replaceAll(RegExp(r'[\s\u00A0\u202F]'), ''), contains('4200'));
      expect(r3.text.toLowerCase(), contains('snapdragon'));

      // Turn 4: Archive reload in a brand-new ChatViewModel -> verify full context survives!
      final savedChats = await ChatArchive(archiveDir.path).list();
      expect(savedChats, isNotEmpty);

      final vm2 = await makeVm();
      addTearDown(vm2.dispose);
      await vm2.openChat(savedChats.first.id);
      expect(
        await vm2.sendMessage(
          'Résume en une phrase mon projet et le smartphone dont on a parlé.',
        ),
        isTrue,
      );
      final r4 = vm2.messages.last;
      stdout.writeln(
        '[TURN 4 REOPENED] sources=${r4.webSources.length} | cached=${r4.cachedTokens}/${r4.promptTokens} | ${r4.stats} | reply: ${r4.text}',
      );
      expect(r4.isError, isFalse);
      expect(r4.webSources, isEmpty);
      expect(r4.text, contains('Orion-7742'));
      expect(r4.text.toLowerCase(), contains('s24 ultra'));
    },
    skip: livePort == null
        ? 'Set TARKH_LIVE_PORT=<port> to run live RTX 3070 E2E test'
        : false,
    timeout: const Timeout(Duration(minutes: 3)),
  );
}
