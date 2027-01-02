import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/data/services/speech_input.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const channel = MethodChannel('dev.quanta/speech_input');

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, null);
  });

  test('SpeechInput.openAppSettings invokes native openAppSettings cleanly', () async {
    final calls = <String>[];
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (call) async {
      calls.add(call.method);
      if (call.method == 'openAppSettings') return true;
      return null;
    });

    const speech = SpeechInput();
    final opened = await speech.openAppSettings();
    expect(opened, isTrue);
    expect(calls, ['openAppSettings']);
  });

  test('SpeechInput.openAppSettings returns false safely if unimplemented', () async {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (call) async {
      throw MissingPluginException('not implemented on desktop');
    });

    const speech = SpeechInput();
    final opened = await speech.openAppSettings();
    expect(opened, isFalse);
  });

  group('Android anti-regression static guard (issue #73)', () {
    final kotlinRoot = Directory('android/app/src/main/kotlin/dev/quanta/quanta_app');

    test('all Android Activity request codes are centralized and globally unique', () {
      expect(kotlinRoot.existsSync(), isTrue);
      final ktFiles = kotlinRoot
          .listSync(recursive: true)
          .whereType<File>()
          .where((f) => f.path.endsWith('.kt'))
          .toList()
        ..sort((a, b) => a.path.compareTo(b.path));

      final numericDecl = RegExp(
        r'const\s+val\s+([A-Za-z0-9_]+)\s*=\s*(\d+)\b',
      );
      final requestNamePattern = RegExp(
        r'(REQUEST|PICKER)',
        caseSensitive: false,
      );
      final excludedNamePattern = RegExp(
        r'(TTL_MS|TIMEOUT_MS|DELAY_MS|MAX_)',
        caseSensitive: false,
      );

      final seenByValue = <int, String>{};
      final nonRegistryRawCodes = <String>[];

      for (final file in ktFiles) {
        final name = file.uri.pathSegments.last;
        final src = file.readAsStringSync();
        for (final match in numericDecl.allMatches(src)) {
          final constName = match.group(1)!;
          final intVal = int.parse(match.group(2)!);
          if (!requestNamePattern.hasMatch(constName) ||
              excludedNamePattern.hasMatch(constName)) {
            continue;
          }
          final label = '$name:$constName';
          if (name != 'AndroidRequestCodes.kt') {
            nonRegistryRawCodes.add('$label=$intVal');
          }
          final prev = seenByValue[intVal];
          expect(
            prev,
            isNull,
            reason: 'Collision on Android request code $intVal between $prev and $label',
          );
          seenByValue[intVal] = label;
        }
      }

      expect(
        nonRegistryRawCodes,
        isEmpty,
        reason: 'Define all Activity request code integers in AndroidRequestCodes.kt '
            'instead of raw literals: $nonRegistryRawCodes',
      );
      expect(seenByValue.length, greaterThanOrEqualTo(9));
    });

    test('every requestPermissions call site is dispatched in MainActivity.onRequestPermissionsResult', () {
      final mainActivity = File('${kotlinRoot.path}/MainActivity.kt').readAsStringSync();
      final onReqIdx = mainActivity.indexOf('override fun onRequestPermissionsResult(');
      expect(onReqIdx, greaterThan(0));
      final nextFunIdx = mainActivity.indexOf('\n    private fun ', onReqIdx);
      final onReqBody = mainActivity.substring(
        onReqIdx,
        nextFunIdx > onReqIdx ? nextFunIdx : mainActivity.length,
      );

      expect(onReqBody, contains('LiveCameraStream.PERMISSION_REQUEST'));
      expect(onReqBody, contains('VoiceInput.PERMISSION_REQUEST'));
      expect(onReqBody, contains('NOTIF_PERM_REQUEST'));
      expect(onReqBody, contains('BT_PERM_REQUEST'));
      // Voice permission MUST be dispatched before BT_PERM_REQUEST so it can never be shadowed.
      expect(
        onReqBody.indexOf('VoiceInput.PERMISSION_REQUEST'),
        lessThan(onReqBody.indexOf('BT_PERM_REQUEST')),
      );
    });

    test('VoiceInput handles SpeechRecognizer ERROR_INSUFFICIENT_PERMISSIONS fallback & AppOps', () {
      final voiceInput = File('${kotlinRoot.path}/VoiceInput.kt').readAsStringSync();
      expect(voiceInput, contains('AndroidRequestCodes.VOICE_PERM_REQUEST'));
      expect(voiceInput, contains('AppOpsManager.OPSTR_RECORD_AUDIO'));
      expect(voiceInput, contains('SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS'));
      expect(voiceInput, contains('permDeniedBackends'));
      expect(voiceInput, contains('openAppSettings'));
    });
  });
}
