import 'apple_engine_ffi.dart';

bool isAppleFfiSupported() => false;

int nativeConfigStructSize() => 0;

String engineVersion() => '';

bool isRunning() => false;

int boundPort() => 0;

String lastError() => 'Apple FFI is unavailable on this platform.';

AppleEmbeddedConfig resolveEmbeddedConfig(
  AppleEmbeddedConfig config, {
  List<String> extraSearchDirs = const [],
}) => config;

int startEmbedded(AppleEmbeddedConfig config) {
  throw StateError('Apple FFI is unavailable on this platform.');
}

void stopEmbedded() {}
