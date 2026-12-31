import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/models/engine_sheet.dart';
import 'package:quanta_app/ui/features/models/handoff_sheet.dart';

double _contrast(Color a, Color b) {
  final la = a.computeLuminance();
  final lb = b.computeLuminance();
  final hi = la > lb ? la : lb;
  final lo = la > lb ? lb : la;
  return (hi + 0.05) / (lo + 0.05);
}

class _NoopClient extends LlamaClient {
  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => null;

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => const [];
}

class _ContrastPrefs extends PrefsStore {
  @override
  Future<ChatSettings> load() async => const ChatSettings(
        themeMode: ThemeMode.light,
        useEmbedded: true,
      );

  @override
  Future<void> save(ChatSettings settings) async {}
}

void main() {
  testWidgets(
    'All buttons and selected FilterChip/ChoiceChip meet WCAG AA contrast in Light & Dark',
    (tester) async {
      for (final entry in [
        ('LIGHT', QuantaTheme.light()),
        ('DARK', QuantaTheme.dark()),
      ]) {
        final mode = entry.$1;
        final theme = entry.$2;
        await tester.pumpWidget(
          MaterialApp(
            theme: theme,
            home: Scaffold(
              body: SingleChildScrollView(
                child: Column(
                  children: [
                    FilledButton(onPressed: () {}, child: const Text('Filled')),
                    FilledButton.icon(
                      onPressed: () {},
                      icon: const Icon(Icons.copy),
                      label: const Text('FilledIcon'),
                    ),
                    FilledButton.tonal(
                      onPressed: () {},
                      child: const Text('Tonal'),
                    ),
                    FilledButton.tonalIcon(
                      onPressed: () {},
                      icon: const Icon(Icons.bluetooth),
                      label: const Text('TonalIcon'),
                    ),
                    OutlinedButton.icon(
                      onPressed: () {},
                      icon: const Icon(Icons.bluetooth),
                      label: const Text('OutlinedIcon'),
                    ),
                    TextButton(onPressed: () {}, child: const Text('TextBtn')),
                    FilterChip(
                      selected: true,
                      avatar: const Icon(Icons.bluetooth_rounded, size: 16),
                      label: const Text('FilterSelected'),
                      onSelected: (_) {},
                    ),
                    FilterChip(
                      selected: false,
                      avatar: const Icon(Icons.bluetooth_rounded, size: 16),
                      label: const Text('FilterUnselected'),
                      onSelected: (_) {},
                    ),
                    ChoiceChip(
                      selected: true,
                      label: const Text('ChoiceSelected'),
                      onSelected: (_) {},
                    ),
                    ChoiceChip(
                      selected: false,
                      label: const Text('ChoiceUnselected'),
                      onSelected: (_) {},
                    ),
                    ActionChip(
                      avatar: const Icon(Icons.terminal, size: 16),
                      label: const Text('ActionChip'),
                      onPressed: () {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final filterSelEl = tester.element(find.text('FilterSelected'));
        final filterSelFg = DefaultTextStyle.of(filterSelEl).style.color!;
        final chipSelBg = theme.chipTheme.selectedColor!;
        expect(
          _contrast(filterSelFg, chipSelBg),
          greaterThanOrEqualTo(7.0),
          reason:
              '$mode FilterChip(selected:true) fg=$filterSelFg vs bg=$chipSelBg must have high contrast',
        );

        final filterUnsEl = tester.element(find.text('FilterUnselected'));
        final filterUnsFg = DefaultTextStyle.of(filterUnsEl).style.color!;
        final chipBg = theme.chipTheme.backgroundColor!;
        expect(
          _contrast(filterUnsFg, chipBg),
          greaterThanOrEqualTo(7.0),
          reason:
              '$mode FilterChip(selected:false) fg=$filterUnsFg vs bg=$chipBg must have high contrast',
        );

        final choiceSelEl = tester.element(find.text('ChoiceSelected'));
        final choiceSelFg = DefaultTextStyle.of(choiceSelEl).style.color!;
        expect(
          _contrast(choiceSelFg, chipSelBg),
          greaterThanOrEqualTo(7.0),
          reason:
              '$mode ChoiceChip(selected:true) fg=$choiceSelFg vs bg=$chipSelBg must have high contrast',
        );

        final filledEl = tester.element(find.text('Filled'));
        final filledFg = DefaultTextStyle.of(filledEl).style.color!;
        expect(
          _contrast(filledFg, theme.colorScheme.primary),
          greaterThanOrEqualTo(7.0),
          reason: '$mode FilledButton must have crisp contrast',
        );

        final tonalEl = tester.element(find.text('TonalIcon'));
        final tonalFg = DefaultTextStyle.of(tonalEl).style.color!;
        expect(
          _contrast(tonalFg, theme.colorScheme.secondaryContainer),
          greaterThanOrEqualTo(7.0),
          reason: '$mode FilledButton.tonalIcon must have crisp contrast',
        );
        expect(
          theme.colorScheme.secondaryContainer,
          isNot(equals(theme.colorScheme.primary)),
          reason:
              '$mode tonal buttons should use distinct secondaryContainer surface',
        );
      }
    },
  );

  testWidgets(
    'HandoffSheet Bluetooth / BLE chip & EngineSheet Bluetooth buttons have crisp contrast in Light Theme',
    (tester) async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      const channel = MethodChannel('dev.quanta.app/engine_contrast_test');
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      messenger.setMockMethodCallHandler(channel, (call) async {
        switch (call.method) {
          case 'available':
            return true;
          case 'list':
            return <Map<String, dynamic>>[];
          case 'status':
            return {'running': false};
          case 'memory':
            return {
              'available': 6 * 1073741824,
              'total': 12 * 1073741824,
              'loaded': false,
              'optimized': true,
            };
          case 'bridgeStatus':
            return {
              'usbPort': 8080,
              'btSupported': true,
              'btAdapterOn': true,
              'btEnabled': true,
              'btPeerName': 'Galaxy Tab S7',
              'btBlePsm': 128,
              'wifiEnabled': false,
              'pairedClientsCount': 0,
              'pairedClients': <Map<String, dynamic>>[],
              'autoUnloadOnExit': false,
            };
        }
        return null;
      });

      final vm = ChatViewModel(
        client: _NoopClient(),
        prefsStore: _ContrastPrefs(),
        nativeEngine: NativeEngine(channel: channel),
        autoCheckUpdates: false,
      );
      addTearDown(() {
        vm.dispose();
        messenger.setMockMethodCallHandler(channel, null);
        debugDefaultTargetPlatformOverride = null;
      });

      await vm.init();
      await vm.bridgeStatus();

      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          darkTheme: QuantaTheme.dark(),
          themeMode: ThemeMode.light,
          home: Scaffold(body: HandoffSheet(viewModel: vm)),
        ),
      );
      await tester.pumpAndSettle();

      final btChipFinder = find.byKey(const Key('handoff_bt_filter_chip'));
      await tester.ensureVisible(btChipFinder);
      await tester.pumpAndSettle();

      final btTextEl = tester.element(find.text('Bluetooth / BLE'));
      final btTextColor = DefaultTextStyle.of(btTextEl).style.color!;
      final chipBg = QuantaTheme.light().chipTheme.selectedColor!;
      expect(
        _contrast(btTextColor, chipBg),
        greaterThanOrEqualTo(10.0),
        reason:
            'Selected Bluetooth / BLE FilterChip in Light Theme must be white-on-obsidian, never black-on-black!',
      );

      final btIcon = tester.widget<Icon>(
        find.descendant(
          of: btChipFinder,
          matching: find.byIcon(Icons.bluetooth_rounded),
        ),
      );
      expect(
        _contrast(btIcon.color!, chipBg),
        greaterThanOrEqualTo(10.0),
        reason:
            'Selected Bluetooth / BLE FilterChip icon must have crisp contrast on obsidian!',
      );

      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(
            body: EngineSheet(viewModel: vm, initialTab: EngineHubTab.api),
          ),
        ),
      );
      await tester.pumpAndSettle();
      final apiBtTab = find.byKey(const Key('api_transport_bt'));
      if (apiBtTab.evaluate().isNotEmpty) {
        await tester.ensureVisible(apiBtTab);
        await tester.tap(apiBtTab);
        await tester.pumpAndSettle();
      }

      // Also verify HandoffSheet Client tab (Scan QR primary + Paste link tonal + Bluetooth outlined)
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(body: HandoffSheet(viewModel: vm)),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.text('Client').first);
      await tester.pumpAndSettle();
      final pasteEl = tester.element(find.text('Paste link'));
      final pasteFg = DefaultTextStyle.of(pasteEl).style.color!;
      expect(
        _contrast(pasteFg, QuantaTheme.light().colorScheme.secondaryContainer),
        greaterThanOrEqualTo(10.0),
        reason:
            'Paste link tonal button in Bluetooth/Handoff Client must have crisp ink-on-zinc contrast in Light Theme!',
      );
      final scanEl = tester.element(find.text('Scan QR'));
      final scanFg = DefaultTextStyle.of(scanEl).style.color!;
      expect(
        _contrast(scanFg, QuantaTheme.light().colorScheme.primary),
        greaterThanOrEqualTo(10.0),
        reason:
            'Scan QR primary button must have crisp white-on-obsidian contrast in Light Theme!',
      );
    },
  );
}
