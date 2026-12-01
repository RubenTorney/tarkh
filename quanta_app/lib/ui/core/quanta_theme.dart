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
  // Prism cyan & indigo palette harmonized with the Tarkh crystal icon.
  static const _prismCyanLight = Color(0xFF0284C7);
  static const _prismIndigoLight = Color(0xFF6366F1);

  static const _prismCyanDark = Color(0xFF22D3EE);
  static const _prismIndigoDark = Color(0xFF818CF8);

  static ThemeData light() {
    const bg = Color(0xFFF7F9FC);
    const surface = Color(0xFFFFFFFF);
    const surfaceMuted = Color(0xFFEEF3F8);
    const ink = Color(0xFF0F172A);
    const border = Color(0xFFE2E8F0);

    final scheme = ColorScheme.fromSeed(
      seedColor: _prismCyanLight,
      brightness: Brightness.light,
      primary: _prismCyanLight,
      onPrimary: const Color(0xFFFFFFFF),
      secondary: _prismIndigoLight,
      onSecondary: const Color(0xFFFFFFFF),
      surface: bg,
      onSurface: ink,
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
          borderRadius: BorderRadius.circular(22),
          side: const BorderSide(color: border),
        ),
      ),
      popupMenuTheme: PopupMenuThemeData(
        color: surface,
        surfaceTintColor: Colors.transparent,
        elevation: 6,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: const BorderSide(color: border),
        ),
      ),
      snackBarTheme: SnackBarThemeData(
        behavior: SnackBarBehavior.floating,
        backgroundColor: const Color(0xFF0F172A),
        contentTextStyle: const TextStyle(color: Color(0xFFF8FAFC)),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      ),
      cardTheme: CardThemeData(
        color: surface,
        elevation: 0,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: const BorderSide(color: border),
        ),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          side: const BorderSide(color: border),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
          ),
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: surfaceMuted.withValues(alpha: 0.65),
        contentPadding: const EdgeInsets.symmetric(
          horizontal: 14,
          vertical: 11,
        ),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(14),
          borderSide: const BorderSide(color: border),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(14),
          borderSide: const BorderSide(color: border),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(14),
          borderSide: const BorderSide(color: _prismCyanLight, width: 1.5),
        ),
      ),
      extensions: const [
        QuantaColors(
          surfaceElevated: surface,
          surfaceMuted: surfaceMuted,
          border: border,
          mutedText: Color(0xFF64748B),
          userBubble: Color(0xFFE7F3FE),
          userBubbleBorder: Color(0xFFCCE6FC),
          userBubbleText: Color(0xFF0F172A),
          accentSecondary: _prismIndigoLight,
          codeBg: Color(0xFF0D1117),
          codeHeaderBg: Color(0xFF161D29),
          codeText: Color(0xFFE6EDF3),
          ok: Color(0xFF10B981),
          warn: Color(0xFFD97706),
          err: Color(0xFFDC2626),
        ),
      ],
    );
  }

  static ThemeData dark() {
    const bg = Color(0xFF0B0E14);
    const surface = Color(0xFF121824);
    const surfaceMuted = Color(0xFF1A2232);
    const ink = Color(0xFFF1F5F9);
    const border = Color(0xFF212B3D);

    final scheme = ColorScheme.fromSeed(
      seedColor: _prismCyanDark,
      brightness: Brightness.dark,
      primary: _prismCyanDark,
      onPrimary: const Color(0xFF06131C),
      secondary: _prismIndigoDark,
      onSecondary: const Color(0xFF0B0E18),
      surface: bg,
      onSurface: ink,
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
          borderRadius: BorderRadius.circular(22),
          side: const BorderSide(color: border),
        ),
      ),
      popupMenuTheme: PopupMenuThemeData(
        color: surface,
        surfaceTintColor: Colors.transparent,
        elevation: 8,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: const BorderSide(color: border),
        ),
      ),
      snackBarTheme: SnackBarThemeData(
        behavior: SnackBarBehavior.floating,
        backgroundColor: const Color(0xFF1A2232),
        contentTextStyle: const TextStyle(color: ink),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: const BorderSide(color: border),
        ),
      ),
      cardTheme: CardThemeData(
        color: surface,
        elevation: 0,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(18),
          side: const BorderSide(color: border),
        ),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          side: const BorderSide(color: border),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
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
          borderRadius: BorderRadius.circular(14),
          borderSide: const BorderSide(color: border),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(14),
          borderSide: const BorderSide(color: border),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(14),
          borderSide: const BorderSide(color: _prismCyanDark, width: 1.5),
        ),
      ),
      extensions: const [
        QuantaColors(
          surfaceElevated: surface,
          surfaceMuted: surfaceMuted,
          border: border,
          mutedText: Color(0xFF8B99B0),
          userBubble: Color(0xFF182336),
          userBubbleBorder: Color(0xFF273A57),
          userBubbleText: Color(0xFFF8FAFC),
          accentSecondary: _prismIndigoDark,
          codeBg: Color(0xFF070A0F),
          codeHeaderBg: Color(0xFF101622),
          codeText: Color(0xFFE2E8F0),
          ok: Color(0xFF34D399),
          warn: Color(0xFFFBBF24),
          err: Color(0xFFF87171),
        ),
      ],
    );
  }
}
