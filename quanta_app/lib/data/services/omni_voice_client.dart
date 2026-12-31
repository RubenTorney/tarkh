import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

/// Response returned by a TarkhOS / Pi 5 Omni Voice bridge (`tarkhos-omni`).
class OmniVoiceTurnResult {
  const OmniVoiceTurnResult({
    required this.text,
    this.pcm16,
    this.sampleRate = 24000,
    this.model,
  });

  final String text;
  final Uint8List? pcm16;
  final int sampleRate;
  final String? model;
}

/// Lightweight HTTP client for an optional LAN / Tailscale `tarkhos-omni` bridge
/// running MiniCPM-o 5.5 (24 kHz PCM Token2Wav + Vision) on Raspberry Pi 5.
///
/// When no URL is configured or the bridge is unreachable, [VoiceCallScreen]
/// stays 100% local on-device with zero configuration required.
class OmniVoiceClient {
  OmniVoiceClient({http.Client? httpClient})
    : _http = httpClient ?? http.Client();

  final http.Client _http;

  static Uri? normalizeBaseUri(String rawUrl) {
    final trimmed = rawUrl.trim();
    if (trimmed.isEmpty) return null;
    final withScheme = trimmed.contains('://') ? trimmed : 'http://$trimmed';
    final uri = Uri.tryParse(withScheme);
    if (uri == null || !uri.hasScheme || uri.host.isEmpty) return null;
    final cleanPath = uri.path.endsWith('/')
        ? uri.path.substring(0, uri.path.length - 1)
        : uri.path;
    return uri.replace(path: cleanPath);
  }

  /// Checks whether a remote `tarkhos-omni` endpoint is online (`/health`).
  Future<({bool ok, String? model, String? error})> probeHealth(
    String rawUrl, {
    Duration timeout = const Duration(seconds: 4),
  }) async {
    final base = normalizeBaseUri(rawUrl);
    if (base == null) {
      return (ok: false, model: null, error: 'Invalid URL');
    }
    try {
      final resp = await _http
          .get(base.replace(path: '${base.path}/health'))
          .timeout(timeout);
      if (resp.statusCode >= 200 && resp.statusCode < 300) {
        String? model;
        try {
          final decoded = jsonDecode(resp.body);
          if (decoded is Map<String, dynamic>) {
            model = decoded['model'] as String?;
          }
        } catch (_) {}
        return (ok: true, model: model, error: null);
      }
      return (ok: false, model: null, error: 'HTTP ${resp.statusCode}');
    } catch (err) {
      return (ok: false, model: null, error: err.toString());
    }
  }

  /// Sends a spoken prompt and optional Vision JPEG frame to `/v1/omni/turn`.
  Future<OmniVoiceTurnResult> sendTurn({
    required String rawUrl,
    required String prompt,
    required String languageTag,
    Uint8List? imageBytes,
    String imageMime = 'image/jpeg',
    Duration timeout = const Duration(seconds: 45),
  }) async {
    final base = normalizeBaseUri(rawUrl);
    if (base == null) {
      throw const FormatException('Invalid Omni bridge URL');
    }

    final payload = <String, Object?>{
      'prompt': prompt,
      'language': languageTag,
      'sample_rate': 24000,
      if (imageBytes != null && imageBytes.isNotEmpty) ...{
        'image_b64': base64Encode(imageBytes),
        'image_mime': imageMime,
      },
    };

    final resp = await _http
        .post(
          base.replace(path: '${base.path}/v1/omni/turn'),
          headers: const {'Content-Type': 'application/json'},
          body: jsonEncode(payload),
        )
        .timeout(timeout);

    if (resp.statusCode < 200 || resp.statusCode >= 300) {
      throw Exception('Omni bridge HTTP ${resp.statusCode}');
    }

    final decoded = jsonDecode(resp.body);
    if (decoded is! Map<String, dynamic>) {
      throw const FormatException('Unexpected Omni bridge response');
    }

    final text = (decoded['text'] as String? ?? '').trim();
    final pcmB64 = decoded['pcm16_b64'] as String?;
    final sampleRate = (decoded['sample_rate'] as num?)?.toInt() ?? 24000;
    final model = decoded['model'] as String?;
    Uint8List? pcm;
    if (pcmB64 != null && pcmB64.isNotEmpty) {
      pcm = base64Decode(pcmB64);
    }

    return OmniVoiceTurnResult(
      text: text,
      pcm16: pcm,
      sampleRate: sampleRate,
      model: model,
    );
  }

  void close() => _http.close();
}
