import 'apple_engine_ffi.dart';

bool isAppleFfiSupported() => false;

String engineVersion() => '';

bool isRunning() => false;

int boundPort() => 0;

String lastError() => 'Apple FFI is unavailable on this platform.';

int startEmbedded(AppleEmbeddedConfig config) {
  throw StateError('Apple FFI is unavailable on this platform.');
}

void stopEmbedded() {}
