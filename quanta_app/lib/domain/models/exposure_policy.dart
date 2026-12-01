import 'app_language.dart';

const Set<String> _loopbackHosts = {'127.0.0.1', 'localhost', '::1', '[::1]'};

bool isLoopbackHost(String host) =>
    _loopbackHosts.contains(host.trim().toLowerCase());

class ExposurePolicy {
  const ExposurePolicy({
    required this.loopback,
    required this.keyRequired,
    required this.allowed,
    required this.openaiBaseUrl,
    required this.bindHost,
    required this.error,
  });

  final bool loopback;
  final bool keyRequired;
  final bool allowed;
  final String openaiBaseUrl;
  final String? bindHost;
  final String? error;

  factory ExposurePolicy.evaluate({
    required String host,
    required int port,
    required String apiKey,
    String endpoint = '',
    AppLanguage language = AppLanguage.en,
  }) {
    final raw = host.trim();
    final legacyHost = raw == '::1' ? '[::1]' : raw;
    final legacyValid =
        !raw.contains(RegExp(r'[/@?#\s]')) &&
        (raw.startsWith('[') || raw == '::1' || !raw.contains(':'));
    final url = endpoint.trim();
    final parsed = Uri.tryParse(
      url.isEmpty ? 'http://$legacyHost:$port/v1' : url,
    );
    final valid =
        parsed != null &&
        (url.isNotEmpty || legacyValid) &&
        (parsed.scheme == 'http' || parsed.scheme == 'https') &&
        parsed.hasAuthority &&
        parsed.host.isNotEmpty &&
        !parsed.authority.contains('@') &&
        !parsed.hasQuery &&
        !parsed.hasFragment &&
        parsed.port >= 1 &&
        parsed.port <= 65535;

    final loopback = valid && isLoopbackHost(parsed.host);
    final path = valid ? parsed.path.replaceFirst(RegExp(r'/+$'), '') : '';
    final normalized = valid
        ? parsed.replace(path: path.endsWith('/v1') ? path : '$path/v1')
        : null;
    final error = !valid
        ? language.text(
            'Enter a valid HTTP or HTTPS address.',
            'Saisissez une adresse HTTP ou HTTPS valide.',
          )
        : !loopback && apiKey.trim().isEmpty
        ? language.text(
            'An API key is required for addresses outside loopback.',
            'Une clé API est obligatoire hors de la boucle locale.',
          )
        : null;

    return ExposurePolicy(
      loopback: loopback,
      keyRequired: valid && !loopback,
      allowed: error == null,
      openaiBaseUrl: normalized?.toString() ?? '',
      bindHost: error == null ? (loopback ? '127.0.0.1' : '0.0.0.0') : null,
      error: error,
    );
  }
}
