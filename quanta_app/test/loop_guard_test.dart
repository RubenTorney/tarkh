import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/data/services/loop_guard.dart';

void main() {
  group('LoopGuard anti-loop protection', () {
    test('catches verbatim long phrase/sentence repetition and trims cleanly', () {
      const prefix = 'Voici la réponse initiale claire.\n';
      const loopUnit =
          'Je vais maintenant vérifier les paramètres réseau du Raspberry Pi 5. ';
      final broken = '$prefix$loopUnit$loopUnit$loopUnit';

      final res = LoopGuard.inspectGeneration(broken);
      expect(res.loopDetected, isTrue);
      expect(res.trimmedText, '$prefix${loopUnit.trimRight()}');
      expect(res.reason, contains('tail_cycle'));

      // Also catches when the final copy has not yet emitted its trailing space
      final resNoTrail = LoopGuard.inspectGeneration(broken.trimRight());
      expect(resNoTrail.loopDetected, isTrue);
      expect(resNoTrail.trimmedText, '$prefix${loopUnit.trimRight()}');
    });

    test('catches short stutter loops (x6)', () {
      const base = 'D accord, ';
      const stutter = 'oui bien sur ';
      final broken = '$base${stutter * 6}';

      final res = LoopGuard.inspectGeneration(broken);
      expect(res.loopDetected, isTrue);
      expect(res.trimmedText, '$base${stutter.trimRight()}');
    });

    test('catches repeated numbered list stagnation', () {
      const broken = '''
Plan d action :
1. Vérifier la connexion alimentation USB-C sur la carte.
2. Vérifier la connexion alimentation USB-C sur la carte.
3. Vérifier la connexion alimentation USB-C sur la carte.
4. Vérifier la connexion alimentation USB-C sur la carte.
''';
      final res = LoopGuard.inspectGeneration(broken);
      expect(res.loopDetected, isTrue);
      expect(
        res.trimmedText,
        'Plan d action :\n1. Vérifier la connexion alimentation USB-C sur la carte.',
      );
      expect(res.reason, contains('repeated_line'));
    });

    test('zero false positives on valid Python code, JSON, and Markdown tables', () {
      const validCode = '''
```python
def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
```

| Model | Size | Speed |
|---|---|---|
| Qwen4-35B | 8.0 GiB | 48.8 t/s |
| MiniCPM5-15B | 3.7 GiB | 46.1 t/s |
| MiniCPM-o 5.5 | 9.05 GiB | 32.3 t/s |
''';
      final res = LoopGuard.inspectGeneration(validCode);
      expect(res.loopDetected, isFalse);
      expect(res.trimmedText, validCode);
    });

    test('detects speaker echo in hands-free VoiceCallScreen without blocking real user speech', () {
      const assistant =
          'Je vois une carte Raspberry Pi 5 reliée au capteur I2C. Le signal est stable.';
      expect(
        LoopGuard.isLikelySpeakerEcho('Le signal est stable', assistant),
        isTrue,
      );
      expect(
        LoopGuard.isLikelySpeakerEcho(
          'carte Raspberry Pi 5 capteur I2C stable',
          assistant,
        ),
        isTrue,
      );
      expect(
        LoopGuard.isLikelySpeakerEcho(
          'Peux-tu me donner la commande Python pour lire le registre ?',
          assistant,
        ),
        isFalse,
      );
      // Real user questions sharing stopwords ("is", "the") + 1 topic noun ("logo") MUST NOT be blocked!
      expect(
        LoopGuard.isLikelySpeakerEcho(
          'What is the logo?',
          'The screen shows a notes app where there is a logo near the top.',
        ),
        isFalse,
      );
      expect(
        LoopGuard.isLikelySpeakerEcho(
          'Qu’est-ce qui est écrit en bleu ?',
          'Sur l’écran il est écrit un titre en rouge et un texte en bleu.',
        ),
        isFalse,
      );
    });
  });
}
