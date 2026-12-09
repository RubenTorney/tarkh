import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/image_service.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/image/image_studio_sheet.dart';

// 1x1 transparent PNG
final _tinyPng = base64Decode(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
);

void main() {
  group('ImageStudioService', () {
    test('normalizes OpenAI images endpoints cleanly', () {
      expect(
        ImageStudioService.normalizeImagesEndpoint(
          Uri.parse('http://192.168.1.20:8090'),
        ).toString(),
        'http://192.168.1.20:8090/v1/images/generations',
      );
      expect(
        ImageStudioService.normalizeImagesEndpoint(
          Uri.parse('http://192.168.1.20:8090/v1/'),
        ).toString(),
        'http://192.168.1.20:8090/v1/images/generations',
      );
      expect(
        ImageStudioService.normalizeImagesEndpoint(
          Uri.parse('http://192.168.1.20:8090/v1/images/generations'),
        ).toString(),
        'http://192.168.1.20:8090/v1/images/generations',
      );
    });

    test('decorates RGBA transparent prompt without duplicating', () {
      const req = ImageGenerationRequest(
        prompt: 'Matte black studio headphones',
        width: 512,
        height: 512,
        steps: 4,
        seed: 42,
        transparent: true,
      );
      expect(req.effectivePrompt, contains('transparent RGBA'));

      const already = ImageGenerationRequest(
        prompt: 'Logo on transparent background',
        transparent: true,
      );
      expect(already.effectivePrompt, 'Logo on transparent background');
    });

    test('calls OpenAI peer endpoint and decodes RGBA PNG payload', () async {
      late http.Request captured;
      final client = MockClient((req) async {
        captured = req;
        return http.Response(
          jsonEncode({
            'created': 1765000000,
            'model': 'ming-image-0.2-design-turbo',
            'data': [
              {'b64_json': base64Encode(_tinyPng)},
            ],
            'tarkh_meta': {
              'width': 512,
              'height': 512,
              'steps': 4,
              'seed': 7,
              'elapsed_ms': 3450,
              'rgba': true,
            },
          }),
          200,
        );
      });
      final service = ImageStudioService(client: client);
      final res = await service.generateRemote(
        baseUrl: Uri.parse('http://192.168.1.42:8090'),
        apiKey: 'tk-secret',
        request: const ImageGenerationRequest(
          prompt: 'Swiss poster "TARKH"',
          width: 512,
          height: 512,
          steps: 4,
          seed: 7,
        ),
      );
      expect(captured.headers['Authorization'], 'Bearer tk-secret');
      expect(captured.url.path, '/v1/images/generations');
      expect(res.pngBytes, equals(Uint8List.fromList(_tinyPng)));
      expect(res.steps, 4);
      expect(res.elapsedMs, 3450);
      expect(res.backend, 'peer-gpu');
      expect(res.rgba, isTrue);
    });
  });

  testWidgets('ImageStudioSheet renders presets and resolution/step controls', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        theme: QuantaTheme.light(),
        home: Scaffold(
          body: ImageStudioSheet(
            defaultPeerUrl: 'http://192.168.1.42:8090',
            onAttachImage: (_, _) {},
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('Ming-Image-0.2-Design · Turbo RGBA'), findsOneWidget);
    expect(find.text('512²'), findsOneWidget);
    expect(find.text('768²'), findsOneWidget);
    expect(find.text('1024²'), findsOneWidget);
    expect(find.text('4⚡'), findsOneWidget);
  });
}
