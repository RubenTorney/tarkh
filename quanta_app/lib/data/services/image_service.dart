import 'dart:convert';
import 'dart:math';

import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;

import 'native_engine.dart';

class ImageEngineStatus {
  const ImageEngineStatus({
    this.binaryAvailable = false,
    this.modelsReady = false,
    this.isTurbo = false,
    this.diffusionName,
    this.encoderName,
    this.vaeName,
    this.tokenizerName,
    this.dropFolder,
    this.busy = false,
  });

  factory ImageEngineStatus.fromMap(Map<Object?, Object?> map) =>
      ImageEngineStatus(
        binaryAvailable: map['binaryAvailable'] == true,
        modelsReady: map['modelsReady'] == true,
        isTurbo: map['isTurbo'] == true,
        diffusionName: map['diffusionName'] as String?,
        encoderName: map['encoderName'] as String?,
        vaeName: map['vaeName'] as String?,
        tokenizerName: map['tokenizerName'] as String?,
        dropFolder: map['dropFolder'] as String?,
        busy: map['busy'] == true,
      );

  final bool binaryAvailable;
  final bool modelsReady;
  final bool isTurbo;
  final String? diffusionName;
  final String? encoderName;
  final String? vaeName;
  final String? tokenizerName;
  final String? dropFolder;
  final bool busy;
}

class ImageGenerationRequest {
  const ImageGenerationRequest({
    required this.prompt,
    this.width = 768,
    this.height = 768,
    this.steps = 4,
    this.seed,
    this.transparent = false,
  });

  final String prompt;
  final int width;
  final int height;
  final int steps;
  final int? seed;
  final bool transparent;

  int get resolvedSeed => seed ?? Random().nextInt(1 << 30);

  String get effectivePrompt {
    final trimmed = prompt.trim();
    if (!transparent || trimmed.toLowerCase().contains('transparent')) {
      return trimmed;
    }
    return '$trimmed, isolated cleanly on a completely transparent RGBA background, no background, no floor, no drop shadow.';
  }

  Map<String, Object?> toOpenAiBody() => {
    'prompt': effectivePrompt,
    'size': '${width}x$height',
    'steps': steps,
    'seed': resolvedSeed,
    'transparent': transparent,
    'response_format': 'b64_json',
  };
}

class ImageGenerationResult {
  const ImageGenerationResult({
    required this.pngBytes,
    required this.width,
    required this.height,
    required this.steps,
    required this.seed,
    required this.elapsedMs,
    required this.model,
    required this.backend,
    this.rgba = true,
  });

  final Uint8List pngBytes;
  final int width;
  final int height;
  final int steps;
  final int seed;
  final int elapsedMs;
  final String model;
  final String backend;
  final bool rgba;

  double get elapsedSeconds => elapsedMs / 1000.0;
}

class ImageStudioService {
  ImageStudioService({http.Client? client}) : _client = client ?? http.Client();

  static const _channel = MethodChannel('dev.quanta/native_engine');
  final http.Client _client;

  Future<ImageEngineStatus> localStatus() async {
    if (!NativeEngine.isAndroid) return const ImageEngineStatus();
    try {
      final raw = await _channel.invokeMethod<Map<Object?, Object?>>(
        'imageEngineStatus',
      );
      if (raw == null) return const ImageEngineStatus();
      return ImageEngineStatus.fromMap(raw);
    } on PlatformException {
      return const ImageEngineStatus();
    } on MissingPluginException {
      return const ImageEngineStatus();
    }
  }

  Future<bool> cancelLocal() async {
    if (!NativeEngine.isAndroid) return false;
    try {
      return (await _channel.invokeMethod<bool>('cancelImageGeneration')) ??
          false;
    } catch (_) {
      return false;
    }
  }

  Future<ImageGenerationResult> generateLocal(
    ImageGenerationRequest request,
  ) async {
    final seed = request.resolvedSeed;
    final raw = await _channel
        .invokeMethod<Map<Object?, Object?>>('generateImageLocal', {
          'prompt': request.prompt.trim(),
          'width': request.width,
          'height': request.height,
          'steps': request.steps,
          'seed': seed,
          'transparent': request.transparent,
        });
    if (raw == null) {
      throw const FormatException('Empty response from local image engine.');
    }
    final bytes = raw['pngBytes'] as Uint8List?;
    if (bytes == null || bytes.isEmpty) {
      throw const FormatException('Local image engine returned empty PNG.');
    }
    return ImageGenerationResult(
      pngBytes: bytes,
      width: (raw['width'] as num?)?.toInt() ?? request.width,
      height: (raw['height'] as num?)?.toInt() ?? request.height,
      steps: (raw['steps'] as num?)?.toInt() ?? request.steps,
      seed: (raw['seed'] as num?)?.toInt() ?? seed,
      elapsedMs: (raw['elapsedMs'] as num?)?.toInt() ?? 0,
      model: (raw['model'] as String?) ?? 'ming-image-0.2-turbo',
      backend: (raw['backend'] as String?) ?? 'vulkan-local',
      rgba: raw['rgba'] != false,
    );
  }

  Future<ImageGenerationResult> generateRemote({
    required Uri baseUrl,
    required ImageGenerationRequest request,
    String apiKey = '',
  }) async {
    final endpoint = normalizeImagesEndpoint(baseUrl);
    final headers = <String, String>{
      'Content-Type': 'application/json',
      if (apiKey.trim().isNotEmpty) 'Authorization': 'Bearer ${apiKey.trim()}',
    };
    final sw = Stopwatch()..start();
    final resp = await _client.post(
      endpoint,
      headers: headers,
      body: jsonEncode(request.toOpenAiBody()),
    );
    sw.stop();
    if (resp.statusCode < 200 || resp.statusCode >= 300) {
      String detail = resp.body;
      try {
        final err = jsonDecode(resp.body);
        if (err is Map && err['error'] != null) {
          detail = err['error'].toString();
        }
      } catch (_) {}
      throw http.ClientException(
        'HTTP ${resp.statusCode}: $detail',
        endpoint,
      );
    }
    return parseOpenAiImageResponse(
      resp.body,
      fallbackRequest: request,
      fallbackElapsedMs: sw.elapsedMilliseconds,
    );
  }

  static Uri normalizeImagesEndpoint(Uri baseUrl) {
    final raw = baseUrl.toString().replaceAll(RegExp(r'/+$'), '');
    if (raw.endsWith('/v1/images/generations')) return Uri.parse(raw);
    if (raw.endsWith('/v1')) return Uri.parse('$raw/images/generations');
    return Uri.parse('$raw/v1/images/generations');
  }

  static ImageGenerationResult parseOpenAiImageResponse(
    String body, {
    required ImageGenerationRequest fallbackRequest,
    int fallbackElapsedMs = 0,
  }) {
    final decoded = jsonDecode(body);
    if (decoded is! Map<String, dynamic>) {
      throw const FormatException('Invalid JSON response from image server.');
    }
    final data = decoded['data'];
    if (data is! List || data.isEmpty || data.first is! Map) {
      throw const FormatException('Image server returned no image payload.');
    }
    final first = data.first as Map;
    final b64 = first['b64_json'] as String?;
    if (b64 == null || b64.isEmpty) {
      throw const FormatException('Missing b64_json field in image response.');
    }
    final bytes = base64Decode(b64);
    final meta = (decoded['tarkh_meta'] as Map?) ?? const {};
    return ImageGenerationResult(
      pngBytes: bytes,
      width: (meta['width'] as num?)?.toInt() ?? fallbackRequest.width,
      height: (meta['height'] as num?)?.toInt() ?? fallbackRequest.height,
      steps: (meta['steps'] as num?)?.toInt() ?? fallbackRequest.steps,
      seed: (meta['seed'] as num?)?.toInt() ?? fallbackRequest.resolvedSeed,
      elapsedMs: (meta['elapsed_ms'] as num?)?.toInt() ?? fallbackElapsedMs,
      model: (decoded['model'] as String?) ?? 'ming-image-0.2-design',
      backend: 'peer-gpu',
      rgba: meta['rgba'] != false,
    );
  }
}
