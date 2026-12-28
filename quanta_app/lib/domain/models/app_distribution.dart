/// Compile-time distribution channel configuration (`github` vs `play`).
///
/// Build for Google Play Store with:
/// `flutter build appbundle --flavor play --dart-define=TARKH_DISTRIBUTION=play`
///
/// Build for direct GitHub Releases APK with:
/// `flutter build apk --flavor github --dart-define=TARKH_DISTRIBUTION=github`
class TarkhDistribution {
  TarkhDistribution._();

  static const String _envChannel = String.fromEnvironment(
    'TARKH_DISTRIBUTION',
    defaultValue: 'github',
  );

  /// Optional test override (set to `'play'` or `'github'` in unit/widget tests).
  static String? debugChannelOverride;

  static String get channel =>
      (debugChannelOverride ?? _envChannel).trim().toLowerCase();

  static bool get isPlayStore => channel == 'play';

  /// Google Play forbids in-app APK self-updaters (`REQUEST_INSTALL_PACKAGES`).
  static bool get allowSelfUpdate => !isPlayStore;
}
