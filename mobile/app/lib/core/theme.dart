import 'package:material_ui/material_ui.dart';

enum Accent {
  mint('薄荷', Color(0xFF9FDDB4), Color(0xFFF3BE73)),
  amber('琥珀', Color(0xFFF3BE73), Color(0xFFF08A6B)),
  sea('海藍', Color(0xFF84C9F2), Color(0xFF9FDDB4)),
  coral('珊瑚', Color(0xFFF79A86), Color(0xFFF6CF7F));

  const Accent(this.label, this.color, this.partner);
  final String label;
  final Color color;
  final Color partner;
}

abstract final class Hue {
  static const bg = Color(0xFF0D1412);
  static const surface = Color(0xFF17211E);
  static const raised = Color(0xFF20302B);
  static const line = Color(0xFF32443D);
  static const text = Color(0xFFEAF3ED);
  static const dim = Color(0xFF9DB2A7);
  static const danger = Color(0xFFFF9C8F);
  static const onAccent = Color(0xFF0C1713);
}

ThemeData sincoTheme(Accent accent) {
  final scheme = ColorScheme.fromSeed(seedColor: accent.color, brightness: Brightness.dark).copyWith(
    primary: accent.color,
    onPrimary: Hue.onAccent,
    secondary: accent.partner,
    onSecondary: Hue.onAccent,
    surface: Hue.surface,
    onSurface: Hue.text,
    onSurfaceVariant: Hue.dim,
    outline: Hue.line,
    outlineVariant: Hue.line,
    error: Hue.danger,
  );
  return ThemeData(
    colorScheme: scheme,
    scaffoldBackgroundColor: Hue.bg,
    splashFactory: InkSparkle.splashFactory,
    textTheme: const TextTheme(
      headlineMedium: TextStyle(fontSize: 28, fontWeight: FontWeight.w800, height: 1.25),
      titleLarge: TextStyle(fontSize: 22, fontWeight: FontWeight.w800, height: 1.3),
      titleMedium: TextStyle(fontSize: 16, fontWeight: FontWeight.w700, height: 1.35),
      bodyLarge: TextStyle(fontSize: 16, height: 1.55),
      bodyMedium: TextStyle(fontSize: 14, height: 1.5),
    ).apply(bodyColor: Hue.text, displayColor: Hue.text).copyWith(
      bodySmall: const TextStyle(fontSize: 13, height: 1.45, color: Hue.dim),
    ),
    bottomSheetTheme: const BottomSheetThemeData(
      backgroundColor: Hue.surface,
      showDragHandle: true,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.vertical(top: Radius.circular(28))),
    ),
    snackBarTheme: const SnackBarThemeData(
      backgroundColor: Hue.raised,
      contentTextStyle: TextStyle(color: Hue.text, fontSize: 14),
      behavior: SnackBarBehavior.floating,
    ),
  );
}
