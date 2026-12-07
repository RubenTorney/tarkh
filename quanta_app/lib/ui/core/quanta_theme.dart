import 'package:material_ui/material_ui.dart';

class QuantaColors extends ThemeExtension<QuantaColors> {
  const QuantaColors({
    required this.surfaceElevated,
    required this.surfaceMuted,
    required this.border,
    required this.mutedText,
    required this.userBubble,
    required this.userBubbleBorder,
    required this.userBubbleText,
    required this.accentSecondary,
    required this.codeBg,
    required this.codeHeaderBg,
    required this.codeText,
    required this.ok,
    required this.warn,
    required this.err,
  });

  final Color surfaceElevated;
  final Color surfaceMuted;
  final Color border;
  final Color mutedText;
  final Color userBubble;
  final Color userBubbleBorder;
  final Color userBubbleText;
  final Color accentSecondary;
  final Color codeBg;
  final Color codeHeaderBg;
  final Color codeText;
  final Color ok;
  final Color warn;
  final Color err;

  @override
  QuantaColors copyWith({
    Color? surfaceElevated,
    Color? surfaceMuted,
    Color? border,
    Color? mutedText,
    Color? userBubble,
    Color? userBubbleBorder,
    Color? userBubbleText,
    Color? accentSecondary,
    Color? codeBg,
    Color? codeHeaderBg,
    Color? codeText,
    Color? ok,
    Color? warn,
    Color? err,
  }) {
    return QuantaColors(
      surfaceElevated: surfaceElevated ?? this.surfaceElevated,
      surfaceMuted: surfaceMuted ?? this.surfaceMuted,
      border: border ?? this.border,
      mutedText: mutedText ?? this.mutedText,
      userBubble: userBubble ?? this.userBubble,
      userBubbleBorder: userBubbleBorder ?? this.userBubbleBorder,
      userBubbleText: userBubbleText ?? this.userBubbleText,
      accentSecondary: accentSecondary ?? this.accentSecondary,
      codeBg: codeBg ?? this.codeBg,
      codeHeaderBg: codeHeaderBg ?? this.codeHeaderBg,
      codeText: codeText ?? this.codeText,
      ok: ok ?? this.ok,
      warn: warn ?? this.warn,
      err: err ?? this.err,
    );
  }

  @override
  QuantaColors lerp(ThemeExtension<QuantaColors>? other, double t) {
    if (other is! QuantaColors) return this;
    return QuantaColors(
      surfaceElevated: Color.lerp(surfaceElevated, other.surfaceElevated, t)!,
      surfaceMuted: Color.lerp(surfaceMuted, other.surfaceMuted, t)!,
      border: Color.lerp(border, other.border, t)!,
      mutedText: Color.lerp(mutedText, other.mutedText, t)!,
      userBubble: Color.lerp(userBubble, other.userBubble, t)!,
      userBubbleBorder: Color.lerp(
        userBubbleBorder,
        other.userBubbleBorder,
        t,
      )!,
      userBubbleText: Color.lerp(userBubbleText, other.userBubbleText, t)!,
      accentSecondary: Color.lerp(accentSecondary, other.accentSecondary, t)!,
      codeBg: Color.lerp(codeBg, other.codeBg, t)!,
      codeHeaderBg: Color.lerp(codeHeaderBg, other.codeHeaderBg, t)!,
      codeText: Color.lerp(codeText, other.codeText, t)!,
      ok: Color.lerp(ok, other.ok, t)!,
      warn: Color.lerp(warn, other.warn, t)!,
      err: Color.lerp(err, other.err, t)!,
    );
  }
}

class QuantaTheme {
  // Swiss-minimalist monochrome palette (rubentorney.com DA):
  // crisp obsidian & paper surfaces with a single muted architectural green status accent.
  static const _inkObsidian = Color(0xFF111111);
  static const _zincSecondaryLight = Color(0xFF3F3F46);

  static const _inkPureWhite = Color(0xFFFAFAFA);
  static const _zincSecondaryDark = Color(0xFFA1A1AA);

  static ThemeData light() {
    const bg = Color(0xFFF7F8FA);
    const surface = Color(0xFFFFFFFF);
    const surfaceMuted = Color(0xFFF1F2F4);
    const ink = Color(0xFF111111);
    const border = Color(0xFFE4E4E7);

    const scheme = ColorScheme.light(
      primary: _inkObsidian,
      onPrimary: Color(0xFFFFFFFF),
      secondary: _zincSecondaryLight,
      onSecondary: Color(0xFFFFFFFF),
      surface: bg,
      onSurface: ink,
      outline: border,
      error: Color(0xFFB91C1C),
      onError: Color(0xFFFFFFFF),
    );

    return ThemeData(
      useMaterial3: true,
      colorScheme: scheme,
      scaffoldBackgroundColor: bg,
      dividerColor: border,
      appBarTheme: const AppBarTheme(
        backgroundColor: bg,
        foregroundColor: ink,
        elevation: 0,
        scrolledUnderElevation: 0,
      ),
      bottomSheetTheme: const BottomSheetThemeData(
        backgroundColor: surface,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
        ),
      ),
      dialogTheme: DialogThemeData(
        backgroundColor: surface,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(20),
          side: const BorderSide(color: border),
        ),
      ),
      popupMenuTheme: PopupMenuThemeData(
        color: surface,
        surfaceTintColor: Colors.transparent,
        elevation: 4,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: const BorderSide(color: border),
        ),
      ),
      snackBarTheme: SnackBarThemeData(
        behavior: SnackBarBehavior.floating,
        backgroundColor: _inkObsidian,
        contentTextStyle: const TextStyle(color: Color(0xFFFAFAFA)),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      ),
      cardTheme: CardThemeData(
        color: surface,
        elevation: 0,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: const BorderSide(color: border),
        ),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          backgroundColor: _inkObsidian,
          foregroundColor: const Color(0xFFFFFFFF),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: ink,
          side: const BorderSide(color: border),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
          ),
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: surfaceMuted.withValues(alpha: 0.72),
        contentPadding: const EdgeInsets.symmetric(
          horizontal: 14,
          vertical: 11,
        ),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: border),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: border),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: _inkObsidian, width: 1.4),
        ),
      ),
      extensions: const [
        QuantaColors(
          surfaceElevated: surface,
          surfaceMuted: surfaceMuted,
          border: border,
          mutedText: Color(0xFF646872),
          userBubble: Color(0xFFF1F2F4),
          userBubbleBorder: Color(0xFFE4E4E7),
          userBubbleText: Color(0xFF111111),
          accentSecondary: _zincSecondaryLight,
          codeBg: Color(0xFF111215),
          codeHeaderBg: Color(0xFF1A1B1F),
          codeText: Color(0xFFF4F4F5),
          ok: Color(0xFF2D6A4F),
          warn: Color(0xFFB45309),
          err: Color(0xFFB91C1C),
        ),
      ],
    );
  }

  static ThemeData dark() {
    const bg = Color(0xFF09090B);
    const surface = Color(0xFF111114);
    const surfaceMuted = Color(0xFF18181B);
    const ink = Color(0xFFFAFAFA);
    const border = Color(0xFF27272A);

    const scheme = ColorScheme.dark(
      primary: _inkPureWhite,
      onPrimary: Color(0xFF09090B),
      secondary: _zincSecondaryDark,
      onSecondary: Color(0xFF09090B),
      surface: bg,
      onSurface: ink,
      outline: border,
      error: Color(0xFFEF4444),
      onError: Color(0xFF09090B),
    );

    return ThemeData(
      useMaterial3: true,
      colorScheme: scheme,
      scaffoldBackgroundColor: bg,
      dividerColor: border,
      appBarTheme: const AppBarTheme(
        backgroundColor: bg,
        foregroundColor: ink,
        elevation: 0,
        scrolledUnderElevation: 0,
      ),
      bottomSheetTheme: const BottomSheetThemeData(
        backgroundColor: surface,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(top: Radius.circular(24)),
        ),
      ),
      dialogTheme: DialogThemeData(
        backgroundColor: surface,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(20),
          side: const BorderSide(color: border),
        ),
      ),
      popupMenuTheme: PopupMenuThemeData(
        color: surface,
        surfaceTintColor: Colors.transparent,
        elevation: 6,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: const BorderSide(color: border),
        ),
      ),
      snackBarTheme: SnackBarThemeData(
        behavior: SnackBarBehavior.floating,
        backgroundColor: const Color(0xFF18181B),
        contentTextStyle: const TextStyle(color: ink),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(12),
          side: const BorderSide(color: border),
        ),
      ),
      cardTheme: CardThemeData(
        color: surface,
        elevation: 0,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: const BorderSide(color: border),
        ),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          backgroundColor: _inkPureWhite,
          foregroundColor: const Color(0xFF09090B),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: ink,
          side: const BorderSide(color: border),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
          ),
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: surfaceMuted.withValues(alpha: 0.8),
        contentPadding: const EdgeInsets.symmetric(
          horizontal: 14,
          vertical: 11,
        ),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: border),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: border),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: _inkPureWhite, width: 1.4),
        ),
      ),
      extensions: const [
        QuantaColors(
          surfaceElevated: surface,
          surfaceMuted: surfaceMuted,
          border: border,
          mutedText: Color(0xFFA1A1AA),
          userBubble: Color(0xFF1C1C20),
          userBubbleBorder: Color(0xFF2E2E34),
          userBubbleText: Color(0xFFFAFAFA),
          accentSecondary: _zincSecondaryDark,
          codeBg: Color(0xFF050507),
          codeHeaderBg: Color(0xFF111114),
          codeText: Color(0xFFE4E4E7),
          ok: Color(0xFF40916C),
          warn: Color(0xFFD97706),
          err: Color(0xFFEF4444),
        ),
      ],
    );
  }
}
