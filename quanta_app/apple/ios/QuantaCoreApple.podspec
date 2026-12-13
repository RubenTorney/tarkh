Pod::Spec.new do |s|
  s.name             = 'QuantaCoreApple'
  s.version          = '2.0.0'
  s.summary          = 'Tarkh v2.0 quanta_core native Apple Silicon C-ABI engine for Dart FFI.'
  s.description      = <<-DESC
    Embeds and force-links QuantaCore.xcframework (libquanta_core.a for iphoneos and iphonesimulator arm64)
    into the iOS Runner Mach-O binary without dead-stripping so Dart FFI DynamicLibrary.process()
    resolves all quanta_* C-ABI entrypoints reliably on real iPhones and iOS Simulators.
  DESC
  s.homepage         = 'https://github.com/RubenTorney/tarkh'
  s.license          = { :type => 'AGPL-3.0-or-later' }
  s.author           = { 'Ruben Torney' => 'https://github.com/RubenTorney/tarkh' }
  s.source           = { :path => '.' }

  s.ios.deployment_target = '16.0'
  s.vendored_frameworks   = 'QuantaCore.xcframework'
  s.preserve_paths        = 'QuantaCore.xcframework/**/*'
  s.libraries             = 'c++'
  s.static_framework      = true

  # Explicitly retain all 6 Dart FFI C-ABI entrypoints defined in quanta_core/quanta_c_api.hpp
  # so Release dead-stripping and binary stripping NEVER drop symbols looked up via DynamicLibrary.process().
  quanta_keep_syms = %w[
    _quanta_start_server_embedded
    _quanta_stop_server_embedded
    _quanta_server_is_running
    _quanta_server_port
    _quanta_last_error
    _quanta_engine_version
  ].map { |sym| "-Wl,-u,#{sym}" }.join(' ')

  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'DEAD_CODE_STRIPPING' => 'NO',
    'STRIP_STYLE' => 'non-global',
    'OTHER_LDFLAGS[sdk=iphoneos*]' => "$(inherited) -lc++ -force_load \"${PODS_TARGET_SRCROOT}/QuantaCore.xcframework/ios-arm64/libquanta_core.a\" #{quanta_keep_syms}",
    'OTHER_LDFLAGS[sdk=iphonesimulator*]' => "$(inherited) -lc++ -force_load \"${PODS_TARGET_SRCROOT}/QuantaCore.xcframework/ios-arm64-simulator/libquanta_core.a\" #{quanta_keep_syms}"
  }

  s.user_target_xcconfig = {
    'DEAD_CODE_STRIPPING' => 'NO',
    'STRIP_STYLE' => 'non-global',
    'OTHER_LDFLAGS[sdk=iphoneos*]' => "$(inherited) -lc++ -force_load \"${SRCROOT}/../apple/ios/QuantaCore.xcframework/ios-arm64/libquanta_core.a\" #{quanta_keep_syms}",
    'OTHER_LDFLAGS[sdk=iphonesimulator*]' => "$(inherited) -lc++ -force_load \"${SRCROOT}/../apple/ios/QuantaCore.xcframework/ios-arm64-simulator/libquanta_core.a\" #{quanta_keep_syms}"
  }
end
