import 'package:material_ui/material_ui.dart';

class QuantaColors extends ThemeExtension<QuantaColors> {
  const QuantaColors({
    required this.surfaceElevated,
    required this.surfaceMuted,
    required this.cardSurface,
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
    required this.okBright,
    required this.warn,
    required this.warnBright,
    required this.err,
  });

  final Color surfaceElevated;
  final Color surfaceMuted;
  final Color cardSurface;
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
  final Color okBright;
  final Color warn;
  final Color warnBright;
  final Color err;

  @override
  QuantaColors copyWith({
    Color? surfaceElevated,
    Color? surfaceMuted,
    Color? cardSurface,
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
    Color? okBright,
    Color? warn,
    Color? warnBright,
    Color? err,
  }) {
    return QuantaColors(
      surfaceElevated: surfaceElevated ?? this.surfaceElevated,
      surfaceMuted: surfaceMuted ?? this.surfaceMuted,
      cardSurface: cardSurface ?? this.cardSurface,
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
      okBright: okBright ?? this.okBright,
      warn: warn ?? this.warn,
      warnBright: warnBright ?? this.warnBright,
      err: err ?? this.err,
    );
  }

  @override
  QuantaColors lerp(ThemeExtension<QuantaColors>? other, double t) {
    if (other is! QuantaColors) return this;
    return QuantaColors(
      surfaceElevated: Color.lerp(surfaceElevated, other.surfaceElevated, t)!,
      surfaceMuted: Color.lerp(surfaceMuted, other.surfaceMuted, t)!,
      cardSurface: Color.lerp(cardSurface, other.cardSurface, t)!,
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
      okBright: Color.lerp(okBright, other.okBright, t)!,
      warn: Color.lerp(warn, other.warn, t)!,
      warnBright: Color.lerp(warnBright, other.warnBright, t)!,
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
    const surfaceHigh = Color(0xFFEBECEF);
    const surfaceHighest = Color(0xFFE4E4E7);
    const ink = Color(0xFF111111);
    const inkMuted = Color(0xFF52525B);
    const border = Color(0xFFE4E4E7);
    const borderStrong = Color(0xFFD4D4D8);

    const scheme = ColorScheme.light(
      primary: _inkObsidian,
      onPrimary: Color(0xFFFFFFFF),
      primaryContainer: surfaceMuted,
      onPrimaryContainer: ink,
      secondary: _zincSecondaryLight,
      onSecondary: Color(0xFFFFFFFF),
      secondaryContainer: surfaceHigh,
      onSecondaryContainer: ink,
      surface: bg,
      onSurface: ink,
      onSurfaceVariant: inkMuted,
      surfaceContainerLowest: surface,
      surfaceContainerLow: surface,
      surfaceContainer: surfaceMuted,
      surfaceContainerHigh: surfaceHigh,
      surfaceContainerHighest: surfaceHighest,
      outline: borderStrong,
      outlineVariant: border,
      error: Color(0xFFB91C1C),
      onError: Color(0xFFFFFFFF),
    );

    return ThemeData(
      useMaterial3: true,
      brightness: Brightness.light,
      colorScheme: scheme,
      scaffoldBackgroundColor: bg,
      canvasColor: surface,
      dividerColor: border,
      dividerTheme: const DividerThemeData(color: border, thickness: 1),
      appBarTheme: const AppBarTheme(
        backgroundColor: bg,
        foregroundColor: ink,
        elevation: 0,
        scrolledUnderElevation: 0,
      ),
      bottomSheetTheme: const BottomSheetThemeData(
        backgroundColor: surface,
        modalBackgroundColor: surface,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(top: Radius.circular(28)),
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
      menuTheme: MenuThemeData(
        style: MenuStyle(
          backgroundColor: const WidgetStatePropertyAll(surface),
          surfaceTintColor: const WidgetStatePropertyAll(Colors.transparent),
          side: const WidgetStatePropertyAll(BorderSide(color: border)),
          shape: WidgetStatePropertyAll(
            RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
          ),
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
        surfaceTintColor: Colors.transparent,
        elevation: 0,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: const BorderSide(color: border),
        ),
      ),
      chipTheme: ChipThemeData(
        backgroundColor: surfaceMuted,
        selectedColor: _inkObsidian,
        disabledColor: surfaceMuted.withValues(alpha: 0.55),
        surfaceTintColor: Colors.transparent,
        checkmarkColor: Colors.white,
        side: const BorderSide(color: border),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
        labelStyle: TextStyle(
          color: WidgetStateColor.resolveWith((states) {
            if (states.contains(WidgetState.selected)) {
              return states.contains(WidgetState.disabled)
                  ? Colors.white.withValues(alpha: 0.75)
                  : Colors.white;
            }
            if (states.contains(WidgetState.disabled)) {
              return inkMuted.withValues(alpha: 0.65);
            }
            return ink;
          }),
          fontSize: 13.5,
          fontWeight: FontWeight.w500,
        ),
        secondaryLabelStyle: const TextStyle(
          color: Colors.white,
          fontSize: 13.5,
          fontWeight: FontWeight.w600,
        ),
        iconTheme: IconThemeData(
          size: 18,
          color: WidgetStateColor.resolveWith((states) {
            if (states.contains(WidgetState.selected)) {
              return states.contains(WidgetState.disabled)
                  ? Colors.white.withValues(alpha: 0.75)
                  : Colors.white;
            }
            if (states.contains(WidgetState.disabled)) {
              return inkMuted.withValues(alpha: 0.65);
            }
            return ink;
          }),
        ),
      ),
      segmentedButtonTheme: SegmentedButtonThemeData(
        style: ButtonStyle(
          backgroundColor: WidgetStateProperty.resolveWith((states) {
            if (states.contains(WidgetState.selected)) return _inkObsidian;
            return surface;
          }),
          foregroundColor: WidgetStateProperty.resolveWith((states) {
            if (states.contains(WidgetState.selected)) return Colors.white;
            return ink;
          }),
          iconColor: WidgetStateProperty.resolveWith((states) {
            if (states.contains(WidgetState.selected)) return Colors.white;
            return ink;
          }),
          side: const WidgetStatePropertyAll(BorderSide(color: borderStrong)),
          surfaceTintColor: const WidgetStatePropertyAll(Colors.transparent),
        ),
      ),
      switchTheme: SwitchThemeData(
        thumbColor: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.disabled)) {
            return const Color(0xFFA1A1AA);
          }
          if (states.contains(WidgetState.selected)) return Colors.white;
          return const Color(0xFF71717A);
        }),
        trackColor: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.disabled)) return surfaceMuted;
          if (states.contains(WidgetState.selected)) return _inkObsidian;
          return surfaceHigh;
        }),
        trackOutlineColor: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.selected)) return Colors.transparent;
          return borderStrong;
        }),
      ),
      sliderTheme: SliderThemeData(
        activeTrackColor: _inkObsidian,
        inactiveTrackColor: surfaceHighest,
        thumbColor: _inkObsidian,
        overlayColor: _inkObsidian.withValues(alpha: 0.12),
        valueIndicatorColor: _inkObsidian,
        valueIndicatorTextStyle: const TextStyle(color: Colors.white),
      ),
      expansionTileTheme: const ExpansionTileThemeData(
        iconColor: inkMuted,
        collapsedIconColor: inkMuted,
        textColor: ink,
        collapsedTextColor: ink,
        shape: Border(),
        collapsedShape: Border(),
      ),
      listTileTheme: const ListTileThemeData(
        iconColor: inkMuted,
        textColor: ink,
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: ButtonStyle(
          shape: WidgetStatePropertyAll(
            RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(12),
            ),
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: ink,
          side: const BorderSide(color: borderStrong),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
          ),
        ),
      ),
      textButtonTheme: TextButtonThemeData(
        style: TextButton.styleFrom(
          foregroundColor: ink,
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: surfaceMuted.withValues(alpha: 0.72),
        labelStyle: const TextStyle(color: inkMuted),
        floatingLabelStyle: const TextStyle(
          color: ink,
          fontWeight: FontWeight.w500,
        ),
        hintStyle: const TextStyle(color: Color(0xFF71717A)),
        suffixStyle: const TextStyle(color: inkMuted),
        contentPadding: const EdgeInsets.symmetric(
          horizontal: 14,
          vertical: 12,
        ),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: border),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: border),
        ),
        disabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: BorderSide(color: border.withValues(alpha: 0.75)),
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
          cardSurface: Color(0xFFF8F8FA),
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
          okBright: Color(0xFF2D6A4F),
          warn: Color(0xFFB45309),
          warnBright: Color(0xFF92400E),
          err: Color(0xFFB91C1C),
        ),
      ],
    );
  }

  static ThemeData dark() {
    const bg = Color(0xFF09090B);
    const surface = Color(0xFF111114);
    const surfaceMuted = Color(0xFF18181B);
    const surfaceHigh = Color(0xFF202025);
    const surfaceHighest = Color(0xFF27272A);
    const ink = Color(0xFFFAFAFA);
    const inkMuted = Color(0xFFA1A1AA);
    const border = Color(0xFF27272A);
    const borderStrong = Color(0xFF3F3F46);

    const scheme = ColorScheme.dark(
      primary: _inkPureWhite,
      onPrimary: Color(0xFF09090B),
      primaryContainer: surfaceHigh,
      onPrimaryContainer: ink,
      secondary: _zincSecondaryDark,
      onSecondary: Color(0xFF09090B),
      secondaryContainer: surfaceHighest,
      onSecondaryContainer: ink,
      surface: bg,
      onSurface: ink,
      onSurfaceVariant: inkMuted,
      surfaceContainerLowest: bg,
      surfaceContainerLow: surface,
      surfaceContainer: surfaceMuted,
      surfaceContainerHigh: surfaceHigh,
      surfaceContainerHighest: surfaceHighest,
      outline: borderStrong,
      outlineVariant: border,
      error: Color(0xFFEF4444),
      onError: Color(0xFF09090B),
    );

    return ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      colorScheme: scheme,
      scaffoldBackgroundColor: bg,
      canvasColor: surfaceMuted,
      dividerColor: border,
      dividerTheme: const DividerThemeData(color: border, thickness: 1),
      appBarTheme: const AppBarTheme(
        backgroundColor: bg,
        foregroundColor: ink,
        elevation: 0,
        scrolledUnderElevation: 0,
      ),
      bottomSheetTheme: const BottomSheetThemeData(
        backgroundColor: surface,
        modalBackgroundColor: surface,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(top: Radius.circular(28)),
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
        color: surfaceMuted,
        surfaceTintColor: Colors.transparent,
        elevation: 6,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: const BorderSide(color: border),
        ),
      ),
      menuTheme: MenuThemeData(
        style: MenuStyle(
          backgroundColor: const WidgetStatePropertyAll(surfaceMuted),
          surfaceTintColor: const WidgetStatePropertyAll(Colors.transparent),
          side: const WidgetStatePropertyAll(BorderSide(color: border)),
          shape: WidgetStatePropertyAll(
            RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
          ),
        ),
      ),
      snackBarTheme: SnackBarThemeData(
        behavior: SnackBarBehavior.floating,
        backgroundColor: surfaceMuted,
        contentTextStyle: const TextStyle(color: ink),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(12),
          side: const BorderSide(color: border),
        ),
      ),
      cardTheme: CardThemeData(
        color: surface,
        surfaceTintColor: Colors.transparent,
        elevation: 0,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: const BorderSide(color: border),
        ),
      ),
      chipTheme: ChipThemeData(
        backgroundColor: surfaceMuted,
        selectedColor: _inkPureWhite,
        disabledColor: surfaceMuted.withValues(alpha: 0.45),
        surfaceTintColor: Colors.transparent,
        checkmarkColor: bg,
        side: const BorderSide(color: border),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
        labelStyle: TextStyle(
          color: WidgetStateColor.resolveWith((states) {
            if (states.contains(WidgetState.selected)) {
              return states.contains(WidgetState.disabled)
                  ? bg.withValues(alpha: 0.75)
                  : bg;
            }
            if (states.contains(WidgetState.disabled)) {
              return inkMuted.withValues(alpha: 0.65);
            }
            return ink;
          }),
          fontSize: 13.5,
          fontWeight: FontWeight.w500,
        ),
        secondaryLabelStyle: const TextStyle(
          color: bg,
          fontSize: 13.5,
          fontWeight: FontWeight.w600,
        ),
        iconTheme: IconThemeData(
          size: 18,
          color: WidgetStateColor.resolveWith((states) {
            if (states.contains(WidgetState.selected)) {
              return states.contains(WidgetState.disabled)
                  ? bg.withValues(alpha: 0.75)
                  : bg;
            }
            if (states.contains(WidgetState.disabled)) {
              return inkMuted.withValues(alpha: 0.65);
            }
            return ink;
          }),
        ),
      ),
      segmentedButtonTheme: SegmentedButtonThemeData(
        style: ButtonStyle(
          backgroundColor: WidgetStateProperty.resolveWith((states) {
            if (states.contains(WidgetState.selected)) return _inkPureWhite;
            return surfaceMuted;
          }),
          foregroundColor: WidgetStateProperty.resolveWith((states) {
            if (states.contains(WidgetState.selected)) return bg;
            return ink;
          }),
          iconColor: WidgetStateProperty.resolveWith((states) {
            if (states.contains(WidgetState.selected)) return bg;
            return ink;
          }),
          side: const WidgetStatePropertyAll(BorderSide(color: borderStrong)),
          surfaceTintColor: const WidgetStatePropertyAll(Colors.transparent),
        ),
      ),
      switchTheme: SwitchThemeData(
        thumbColor: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.disabled)) {
            return const Color(0xFF52525B);
          }
          if (states.contains(WidgetState.selected)) return bg;
          return inkMuted;
        }),
        trackColor: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.disabled)) return surfaceMuted;
          if (states.contains(WidgetState.selected)) return _inkPureWhite;
          return surfaceHigh;
        }),
        trackOutlineColor: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.selected)) return Colors.transparent;
          return borderStrong;
        }),
      ),
      sliderTheme: SliderThemeData(
        activeTrackColor: _inkPureWhite,
        inactiveTrackColor: surfaceHighest,
        thumbColor: _inkPureWhite,
        overlayColor: _inkPureWhite.withValues(alpha: 0.14),
        valueIndicatorColor: _inkPureWhite,
        valueIndicatorTextStyle: const TextStyle(color: bg),
      ),
      expansionTileTheme: const ExpansionTileThemeData(
        iconColor: inkMuted,
        collapsedIconColor: inkMuted,
        textColor: ink,
        collapsedTextColor: ink,
        shape: Border(),
        collapsedShape: Border(),
      ),
      listTileTheme: const ListTileThemeData(
        iconColor: inkMuted,
        textColor: ink,
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: ButtonStyle(
          shape: WidgetStatePropertyAll(
            RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(12),
            ),
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          foregroundColor: ink,
          side: const BorderSide(color: borderStrong),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
          ),
        ),
      ),
      textButtonTheme: TextButtonThemeData(
        style: TextButton.styleFrom(
          foregroundColor: ink,
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: surfaceMuted,
        labelStyle: const TextStyle(color: inkMuted),
        floatingLabelStyle: const TextStyle(
          color: ink,
          fontWeight: FontWeight.w500,
        ),
        hintStyle: const TextStyle(color: Color(0xFF71717A)),
        suffixStyle: const TextStyle(color: inkMuted),
        contentPadding: const EdgeInsets.symmetric(
          horizontal: 14,
          vertical: 12,
        ),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: border),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: const BorderSide(color: border),
        ),
        disabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(12),
          borderSide: BorderSide(color: border.withValues(alpha: 0.75)),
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
          cardSurface: Color(0xFF141417),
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
          okBright: Color(0xFF74C69D),
          warn: Color(0xFFD97706),
          warnBright: Color(0xFFFBBF24),
          err: Color(0xFFEF4444),
        ),
      ],
    );
  }
}
