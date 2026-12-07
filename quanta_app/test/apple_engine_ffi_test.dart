import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/data/services/apple_engine_ffi.dart';

void main() {
  group('CodecProfile', () {
    test('exposes worldwide multi-script presets', () {
      final specs = CodecProfile.presets.map((p) => p.spec).toSet();
      expect(
        specs,
        containsAll(<String>[
          'full',
          'latin',
          'cyrillic',
          'chinese',
          'japanese',
          'korean',
          'arabic',
          'indic',
          'code',
          'latin,cyrillic',
        ]),
      );
    });

    test('normalizes whitespace, case, and empty values cleanly', () {
      expect(CodecProfile.normalizeSpec(''), 'full');
      expect(CodecProfile.normalizeSpec('  ,  '), 'full');
      expect(CodecProfile.normalizeSpec(' Latin , Cyrillic '), 'latin,cyrillic');
      expect(CodecProfile.normalizeSpec('JAPANESE'), 'japanese');
    });
  });

  group('AppleEmbeddedConfig & AppleEngineFfi', () {
    test('defaults match Wave 10 RAM-optimized configuration', () {
      const cfg = AppleEmbeddedConfig(modelPath: '/models/qwen4.gguf');
      expect(cfg.codecSpec, 'full');
      expect(cfg.embdCacheMib, 4);
      expect(cfg.pleCacheMib, 16);
      expect(cfg.kvK8v4, isTrue);
      expect(cfg.specTree, isTrue);
      expect(cfg.port, 0);
    });

    test('gracefully reports non-running when native C-ABI is absent', () {
      const ffi = AppleEngineFfi();
      expect(ffi.isRunning(), isFalse);
      expect(ffi.boundPort(), 0);
      if (!ffi.isSupported) {
        expect(
          () => ffi.startEmbedded(
            const AppleEmbeddedConfig(modelPath: '/nonexistent.gguf'),
          ),
          throwsStateError,
        );
      }
    });
  });
}
