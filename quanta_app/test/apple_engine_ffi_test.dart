import 'dart:io';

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
    test('defaults match Tarkh-Turbo v17.4 RAM-optimized configuration', () {
      const cfg = AppleEmbeddedConfig(modelPath: '/models/qwen4.gguf');
      expect(cfg.codecSpec, 'full');
      expect(cfg.embdCacheMib, 4);
      expect(cfg.pleCacheMib, 16);
      expect(cfg.kvK8v4, isTrue);
      expect(cfg.specTree, isTrue);
      expect(cfg.port, 0);
      expect(cfg.plePath, isEmpty);
      expect(cfg.hotHeadPath, isEmpty);
      expect(cfg.df2Vocab, 0);
      expect(cfg.moeSpecBudget, 0);
      expect(cfg.draftConf, closeTo(0.35, 1e-6));
      expect(cfg.kvSparseK, 0);
    });

    test('matches C-ABI QuantaEmbeddedConfig 112-byte 64-bit layout 1:1', () {
      const ffi = AppleEngineFfi();
      // Dart VM on 64-bit hosts matches Apple arm64 LP64 struct layout (112 bytes).
      expect(ffi.nativeConfigStructSize, 112);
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

    test('auto-discovers Qwen4 .tarkh PLE, DFLASH-2, and HotVocabHead', () {
      final root = Directory.systemTemp.createTempSync('tarkh_ios_qwen4_');
      try {
        final modelDir = Directory('${root.path}/Qwen4-35B-A3B-Tarkh-v1-Apex20')
          ..createSync();
        final modelFile = File('${modelDir.path}/model.tarkh')..writeAsStringSync('TARKH001');
        final pleFile = File('${root.path}/qwen4_ple.tarkh')..writeAsStringSync('TARKH001');
        final df2File = File('${modelDir.path}/qwen4-dflash2-apex20-5l-aligned.pack')
          ..writeAsStringSync('DF2P');
        final hotFile = File('${modelDir.path}/qwen4-eagle3-s8k-v7.pack')
          ..writeAsStringSync('QE3Q4001');

        const ffi = AppleEngineFfi();
        final resolved = ffi.resolveConfig(
          AppleEmbeddedConfig(modelPath: modelDir.path),
        );
        expect(resolved.modelPath, modelFile.path);
        expect(resolved.plePath, pleFile.path);
        expect(resolved.draftPath, df2File.path);
        expect(resolved.hotHeadPath, hotFile.path);
        expect(resolved.df2Vocab, 32768);
        expect(resolved.moeSpecBudget, 0);
        expect(resolved.specK, 7);
        expect(resolved.draftConf, closeTo(0.35, 1e-6));
        expect(resolved.hotHeadTau, closeTo(0.0, 1e-6));
      } finally {
        root.deleteSync(recursive: true);
      }
    });

    test('auto-discovers MiniCPM5 .tarkh drafter & enforces EXACT moeSpecBudget=0', () {
      final root = Directory.systemTemp.createTempSync('tarkh_ios_cpm5_');
      try {
        final modelDir = Directory('${root.path}/MiniCPM5-15B-Tarkh-v1')
          ..createSync();
        final modelFile = File('${modelDir.path}/model.tarkh')..writeAsStringSync('TARKH001');
        final e3File = File('${modelDir.path}/minicpm5-eagle3-v22-apex20pro.pack')
          ..writeAsStringSync('QE3Q4001');

        const ffi = AppleEngineFfi();
        final resolved = ffi.resolveConfig(
          AppleEmbeddedConfig(
            modelPath: modelFile.path,
            maxCtx: 16384,
            moeSpecBudget: 20, // must be forced to 0 EXACT on MiniCPM5!
          ),
        );
        expect(resolved.draftPath, e3File.path);
        expect(resolved.hotHeadPath, e3File.path);
        expect(resolved.moeSpecBudget, 0);
        expect(resolved.df2Vocab, 12288);
        expect(resolved.kvSparseK, 64);
        expect(resolved.hotHeadTau, closeTo(0.0, 1e-6));
        expect(resolved.specK, 4);
      } finally {
        root.deleteSync(recursive: true);
      }
    });

    test('auto-discovers Inkling-2-Mini & Nanbeige4.3-3B .tarkh companions', () {
      final root = Directory.systemTemp.createTempSync('tarkh_ios_ink_nb_');
      try {
        final inkDir = Directory('${root.path}/Inkling-2-Mini-Tarkh-v1')..createSync();
        final inkModel = File('${inkDir.path}/model.tarkh')..writeAsStringSync('TARKH001');
        final inkDf2 = File('${inkDir.path}/inkling2-dflash2-aligned.pack')
          ..writeAsStringSync('DF2P');
        final inkHot = File('${inkDir.path}/inkling2-eagle3-s12k-v7.bin')
          ..writeAsStringSync('QE3M0001');

        final nbDir = Directory('${root.path}/Nanbeige4.3-3B-Tarkh-v1')..createSync();
        final nbModel = File('${nbDir.path}/model.tarkh')..writeAsStringSync('TARKH001');
        final nbDf2 = File('${nbDir.path}/nanbeige-dflash2-ultra20bnd-aligned-5l-q4.pack')
          ..writeAsStringSync('DF2P');
        final nbHot = File('${nbDir.path}/nanbeige-eagle3-freqs8k-v5.pack')
          ..writeAsStringSync('QE3Q4001');

        const ffi = AppleEngineFfi();
        final resInk = ffi.resolveConfig(AppleEmbeddedConfig(modelPath: inkModel.path));
        expect(resInk.draftPath, inkDf2.path);
        expect(resInk.hotHeadPath, inkHot.path);
        expect(resInk.df2Vocab, 12288);
        expect(resInk.moeSpecBudget, 14);
        expect(resInk.hotHeadTau, closeTo(0.0, 1e-6));

        final resNb = ffi.resolveConfig(AppleEmbeddedConfig(modelPath: nbModel.path));
        expect(resNb.draftPath, nbDf2.path);
        expect(resNb.hotHeadPath, nbHot.path);
        expect(resNb.df2Vocab, 8192);
        expect(resNb.moeSpecBudget, 0);
        expect(resNb.draftConf, closeTo(0.55, 1e-6));
        expect(resNb.specK, 7);
        expect(resNb.hotHeadTau, closeTo(0.0, 1e-6));
      } finally {
        root.deleteSync(recursive: true);
      }
    });

    test('prioritizes v2.4 Qwen4 Prexon v9 + TarkhSel and MiniCPM5 DSpark-Q4 Hot-16K .dspk', () {
      final root = Directory.systemTemp.createTempSync('tarkh_ios_v24_');
      try {
        final qDir = Directory('${root.path}/Qwen4-35B-A3B-Tarkh-v2')..createSync();
        final qModel = File('${qDir.path}/model.tarkh')..writeAsStringSync('TARKH001');
        File('${qDir.path}/qwen4-35b-dflash2-tarkh-v2.5.pack').writeAsStringSync('DF2P');
        final prexonPack = File('${qDir.path}/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack')
          ..writeAsStringSync('DF2P');

        const ffi = AppleEngineFfi();
        final resQ = ffi.resolveConfig(AppleEmbeddedConfig(modelPath: qModel.path));
        expect(resQ.draftPath, prexonPack.path);

        final mDir = Directory('${root.path}/MiniCPM5-15B-Tarkh-v2')..createSync();
        final mModel = File('${mDir.path}/model.tarkh')..writeAsStringSync('TARKH001');
        File('${mDir.path}/minicpm5-eagle3-v22-apex20pro.pack').writeAsStringSync('QE3Q4001');
        File('${mDir.path}/minicpm5-15b-dspark-d2t12k.dspk').writeAsStringSync('DSPK0001');
        final hotDspk = File('${mDir.path}/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk')
          ..writeAsStringSync('DSPK0001');

        final resM = ffi.resolveConfig(AppleEmbeddedConfig(modelPath: mModel.path));
        expect(resM.draftPath, hotDspk.path);
        expect(resM.specK, 4);
        expect(resM.draftConf, closeTo(0.40, 1e-6));
      } finally {
        root.deleteSync(recursive: true);
      }
    });
  });
}
