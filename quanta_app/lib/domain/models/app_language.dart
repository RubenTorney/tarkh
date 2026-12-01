import 'package:flutter/widgets.dart';

enum AppLanguage {
  en,
  fr;

  String text(String english, String french) => this == fr ? french : english;
}

extension AppTranslation on BuildContext {
  String tr(String english, String french) =>
      Localizations.localeOf(this).languageCode == 'fr' ? french : english;
}
