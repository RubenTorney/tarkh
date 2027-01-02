import 'package:flutter/widgets.dart';

import 'app_translations.dart';

/// All 16 languages natively supported across Tarkh (Flutter, Android Native,
/// Embedded USB-C Web UI, Rust Desktop, and multilingual documentation).
enum AppLanguage {
  en(
    code: 'en',
    nativeName: 'English',
    englishName: 'English',
    shortBadge: 'EN',
    speechLocaleTag: 'en-US',
    wikiLangCode: 'en',
  ),
  zh(
    code: 'zh',
    nativeName: '简体中文',
    englishName: 'Chinese (Simplified)',
    shortBadge: '中文',
    speechLocaleTag: 'zh-CN',
    wikiLangCode: 'zh',
  ),
  zhHant(
    code: 'zh-Hant',
    nativeName: '繁體中文',
    englishName: 'Chinese (Traditional)',
    shortBadge: '繁體',
    speechLocaleTag: 'zh-TW',
    wikiLangCode: 'zh',
  ),
  ja(
    code: 'ja',
    nativeName: '日本語',
    englishName: 'Japanese',
    shortBadge: '日本語',
    speechLocaleTag: 'ja-JP',
    wikiLangCode: 'ja',
  ),
  ko(
    code: 'ko',
    nativeName: '한국어',
    englishName: 'Korean',
    shortBadge: '한국어',
    speechLocaleTag: 'ko-KR',
    wikiLangCode: 'ko',
  ),
  fr(
    code: 'fr',
    nativeName: 'Français',
    englishName: 'French',
    shortBadge: 'FR',
    speechLocaleTag: 'fr-FR',
    wikiLangCode: 'fr',
  ),
  es(
    code: 'es',
    nativeName: 'Español',
    englishName: 'Spanish',
    shortBadge: 'ES',
    speechLocaleTag: 'es-ES',
    wikiLangCode: 'es',
  ),
  pt(
    code: 'pt',
    nativeName: 'Português',
    englishName: 'Portuguese',
    shortBadge: 'PT',
    speechLocaleTag: 'pt-BR',
    wikiLangCode: 'pt',
  ),
  ru(
    code: 'ru',
    nativeName: 'Русский',
    englishName: 'Russian',
    shortBadge: 'RU',
    speechLocaleTag: 'ru-RU',
    wikiLangCode: 'ru',
  ),
  de(
    code: 'de',
    nativeName: 'Deutsch',
    englishName: 'German',
    shortBadge: 'DE',
    speechLocaleTag: 'de-DE',
    wikiLangCode: 'de',
  ),
  it(
    code: 'it',
    nativeName: 'Italiano',
    englishName: 'Italian',
    shortBadge: 'IT',
    speechLocaleTag: 'it-IT',
    wikiLangCode: 'it',
  ),
  vi(
    code: 'vi',
    nativeName: 'Tiếng Việt',
    englishName: 'Vietnamese',
    shortBadge: 'VI',
    speechLocaleTag: 'vi-VN',
    wikiLangCode: 'vi',
  ),
  id(
    code: 'id',
    nativeName: 'Bahasa Indonesia',
    englishName: 'Indonesian',
    shortBadge: 'ID',
    speechLocaleTag: 'id-ID',
    wikiLangCode: 'id',
  ),
  th(
    code: 'th',
    nativeName: 'ไทย',
    englishName: 'Thai',
    shortBadge: 'ไทย',
    speechLocaleTag: 'th-TH',
    wikiLangCode: 'th',
  ),
  hi(
    code: 'hi',
    nativeName: 'हिन्दी',
    englishName: 'Hindi',
    shortBadge: 'हिन्दी',
    speechLocaleTag: 'hi-IN',
    wikiLangCode: 'hi',
  ),
  ar(
    code: 'ar',
    nativeName: 'العربية',
    englishName: 'Arabic',
    shortBadge: 'عربي',
    speechLocaleTag: 'ar-SA',
    wikiLangCode: 'ar',
    isRtl: true,
  );

  const AppLanguage({
    required this.code,
    required this.nativeName,
    required this.englishName,
    required this.shortBadge,
    required this.speechLocaleTag,
    required this.wikiLangCode,
    this.isRtl = false,
  });

  final String code;
  final String nativeName;
  final String englishName;
  final String shortBadge;
  final String speechLocaleTag;
  final String wikiLangCode;
  final bool isRtl;

  /// Explicit system-level language lock adapted to the active UI language so
  /// models never randomly drift into English (e.g. after reading English web
  /// sources or technical docs), while still honoring explicit user requests to
  /// translate or reply in another language.
  String get responseLanguageDirective => switch (this) {
    AppLanguage.en =>
      'Always respond in English (even if retrieved web sources or attached excerpts are in another language), unless the user explicitly asks for another language.',
    AppLanguage.fr =>
      'Réponds toujours en français (même si des sources web, extraits ou documents joints sont en anglais ou dans une autre langue), sauf si l’utilisateur demande explicitement une autre langue.',
    AppLanguage.zh =>
      '请始终使用简体中文回答（即使检索到的网页来源或附件内容是英文或其他语言），除非用户明确要求使用其他语言。',
    AppLanguage.zhHant =>
      '請始終使用繁體中文回答（即使檢索到的網頁來源或附件內容是英文或其他語言），除非使用者明確要求使用其他語言。',
    AppLanguage.ja =>
      '常に日本語で回答してください（検索ソースや添付資料が英語や他言語であっても）。ただしユーザーが明示的に別言語を指定した場合は除きます。',
    AppLanguage.ko =>
      '항상 한국어로 답변하세요(웹 출처나 첨부 문서가 영어 또는 다른 언어이더라도). 사용자가 명시적으로 다른 언어를 요청한 경우는 예외입니다.',
    AppLanguage.es =>
      'Responde siempre en español (aunque las fuentes web o documentos adjuntos estén en inglés u otro idioma), salvo que el usuario pida explícitamente otro idioma.',
    AppLanguage.pt =>
      'Responda sempre em português (mesmo que as fontes da web ou documentos anexados estejam em inglês ou outro idioma), salvo se o usuário pedir explicitamente outro idioma.',
    AppLanguage.ru =>
      'Всегда отвечай на русском языке (даже если веб-источники или прикреплённые документы на английском или другом языке), если пользователь явно не попросил другой язык.',
    AppLanguage.de =>
      'Antworte immer auf Deutsch (auch wenn Webquellen oder angehängte Dokumente auf Englisch oder in einer anderen Sprache sind), außer der Nutzer verlangt ausdrücklich eine andere Sprache.',
    AppLanguage.it =>
      'Rispondi sempre in italiano (anche se le fonti web o i documenti allegati sono in inglese o in un’altra lingua), salvo che l’utente richieda esplicitamente un’altra lingua.',
    AppLanguage.vi =>
      'Luôn trả lời bằng tiếng Việt (ngay cả khi nguồn web hoặc tài liệu đính kèm bằng tiếng Anh hay ngôn ngữ khác), trừ khi người dùng yêu cầu rõ ngôn ngữ khác.',
    AppLanguage.id =>
      'Selalu jawab dalam bahasa Indonesia (meskipun sumber web atau dokumen lampiran berbahasa Inggris atau bahasa lain), kecuali pengguna secara eksplisit meminta bahasa lain.',
    AppLanguage.th =>
      'ตอบเป็นภาษาไทยเสมอ (แม้ว่าแหล่งข้อมูลเว็บหรือเอกสารแนบจะเป็นภาษาอังกฤษหรือภาษาอื่น) เว้นแต่ผู้ใช้จะระบุให้ใช้ภาษาอื่นอย่างชัดเจน',
    AppLanguage.hi =>
      'हमेशा हिंदी में उत्तर दें (भले ही वेब स्रोत या संलग्न दस्तावेज़ अंग्रेज़ी या किसी अन्य भाषा में हों), जब तक उपयोगकर्ता स्पष्ट रूप से किसी अन्य भाषा का अनुरोध न करे।',
    AppLanguage.ar =>
      'أجب دائماً باللغة العربية (حتى لو كانت مصادر الويب أو المستندات المرفقة بالإنجليزية أو بلغة أخرى)، إلا إذا طلب المستخدم صراحةً لغة أخرى.',
  };

  /// Reinforced language lock injected right after web search / Deep Research
  /// source blocks, which often contain predominantly English pages.
  String get webSearchLanguageGuard => switch (this) {
    AppLanguage.en =>
      'Write your entire final answer in English (unless the user explicitly asks for another language).',
    AppLanguage.fr =>
      'Rédige impérativement toute ta réponse en français, même si les sources ci-dessus sont en anglais (sauf demande explicite d’une autre langue).',
    AppLanguage.zh =>
      '无论上述来源使用何种语言，请务必全程使用简体中文作答（除非用户明确要求其他语言）。',
    AppLanguage.zhHant =>
      '無論上述來源使用何種語言，請務必全程使用繁體中文作答（除非使用者明確要求其他語言）。',
    AppLanguage.ja =>
      '上記の出典が英語など他言語であっても、最終回答は必ず日本語で書いてください（別言語の明示指定を除く）。',
    AppLanguage.ko =>
      '위 출처가 영어 등 다른 언어이더라도 최종 답변은 반드시 한국어로 작성하세요(다른 언어 명시 요청 제외).',
    AppLanguage.es =>
      'Redacta toda tu respuesta en español, aunque las fuentes anteriores estén en inglés (salvo petición explícita de otro idioma).',
    AppLanguage.pt =>
      'Redija toda a sua resposta em português, mesmo que as fontes acima estejam em inglês (salvo pedido explícito de outro idioma).',
    AppLanguage.ru =>
      'Напиши весь итоговый ответ на русском языке, даже если источники выше на английском (если явно не запрошен другой язык).',
    AppLanguage.de =>
      'Verfasse deine gesamte Antwort auf Deutsch, auch wenn die obigen Quellen auf Englisch sind (außer es wird ausdrücklich eine andere Sprache gewünscht).',
    AppLanguage.it =>
      'Scrivi tutta la tua risposta in italiano, anche se le fonti sopra sono in inglese (salvo richiesta esplicita di un’altra lingua).',
    AppLanguage.vi =>
      'Hãy viết toàn bộ câu trả lời bằng tiếng Việt, ngay cả khi các nguồn trên bằng tiếng Anh (trừ khi có yêu cầu ngôn ngữ khác).',
    AppLanguage.id =>
      'Tulis seluruh jawaban dalam bahasa Indonesia, meskipun sumber di atas berbahasa Inggris (kecuali diminta bahasa lain).',
    AppLanguage.th =>
      'เขียนคำตอบทั้งหมดเป็นภาษาไทย แม้แหล่งข้อมูลด้านบนจะเป็นภาษาอังกฤษ (เว้นแต่ระบุภาษาอื่น)',
    AppLanguage.hi =>
      'ऊपर दिए गए स्रोत अंग्रेज़ी में होने पर भी पूरा उत्तर हिंदी में लिखें (जब तक अन्य भाषा न माँगी गई हो)।',
    AppLanguage.ar =>
      'اكتب إجابتك الكاملة باللغة العربية حتى لو كانت المصادر أعلاه بالإنجليزية (ما لم يُطلب غير ذلك صراحةً).',
  };

  Locale get locale => switch (this) {
    AppLanguage.zh => const Locale.fromSubtags(
      languageCode: 'zh',
      scriptCode: 'Hans',
    ),
    AppLanguage.zhHant => const Locale.fromSubtags(
      languageCode: 'zh',
      scriptCode: 'Hant',
    ),
    _ => Locale(code),
  };

  static List<Locale> get supportedLocales =>
      values.map((lang) => lang.locale).toList(growable: false);

  static AppLanguage? fromCode(String? raw) {
    if (raw == null || raw.trim().isEmpty) return null;
    final norm = raw.trim().replaceAll('_', '-').toLowerCase();
    for (final lang in values) {
      if (lang.name.toLowerCase() == norm || lang.code.toLowerCase() == norm) {
        return lang;
      }
    }
    if (norm.startsWith('zh')) {
      if (norm.contains('hant') ||
          norm.contains('-tw') ||
          norm.contains('-hk') ||
          norm.contains('-mo')) {
        return AppLanguage.zhHant;
      }
      return AppLanguage.zh;
    }
    final base = norm.split('-').first;
    for (final lang in values) {
      if (lang.code.toLowerCase() == base) return lang;
    }
    return null;
  }

  static AppLanguage? tryFromLocale(Locale locale) {
    final lang = locale.languageCode.toLowerCase();
    if (lang.isEmpty || lang == 'und') return null;
    if (lang == 'zh') {
      final script = locale.scriptCode?.toLowerCase() ?? '';
      final country = locale.countryCode?.toUpperCase() ?? '';
      if (script == 'hant' ||
          country == 'TW' ||
          country == 'HK' ||
          country == 'MO') {
        return AppLanguage.zhHant;
      }
      return AppLanguage.zh;
    }
    return fromCode(lang);
  }

  static AppLanguage fromLocale(Locale locale) =>
      tryFromLocale(locale) ?? AppLanguage.en;

  /// Resolves the first supported language from the device's ordered preferred
  /// locale list, falling back to [fallback] and finally English.
  static AppLanguage fromLocales(
    Iterable<Locale> locales, {
    Locale? fallback,
  }) {
    for (final locale in locales) {
      final matched = tryFromLocale(locale);
      if (matched != null) return matched;
    }
    if (fallback != null) {
      return fromLocale(fallback);
    }
    return AppLanguage.en;
  }

  /// Resolves a localized string cleanly across all 16 languages:
  /// - `en` / `fr` return the inline literals directly.
  /// - All other 14 languages use O(1) static dictionary lookup plus compiled
  ///   parameterized template matching for dynamic interpolated strings.
  String text(String english, String french) {
    if (this == AppLanguage.en) return english;
    if (this == AppLanguage.fr) return french;
    final table = kAppTranslations[this];
    if (table == null) return english;
    final exact = table[english];
    if (exact != null) return exact;
    return _translateTemplate(english, table) ?? english;
  }
}

class _DynamicRule {
  const _DynamicRule(this.pattern, this.templateKey);
  final RegExp pattern;
  final String templateKey;
}

final List<_DynamicRule> _kDynamicRules = [
  _DynamicRule(RegExp(r'^(.+) exceeds 8 MiB\.$'), '{0} exceeds 8 MiB.'),
  _DynamicRule(
    RegExp(r'^\[Attachment: (.+)\]\n([\s\S]*)\n\[End of attachment\]$'),
    '[Attachment: {0}]\n{1}\n[End of attachment]',
  ),
  _DynamicRule(RegExp(r'^Measuring (.+) input tokens…$'), 'Measuring {0} input tokens…'),
  _DynamicRule(RegExp(r'^Measured model: (.+)$'), 'Measured model: {0}'),
  _DynamicRule(RegExp(r'^Loaded context: (.+) tokens$'), 'Loaded context: {0} tokens'),
  _DynamicRule(RegExp(r'^Allow the agent to click element \[(.+)\]\?$'), 'Allow the agent to click element [{0}]?'),
  _DynamicRule(RegExp(r'^Allow the agent to type "(.+)" into \[(.+)\]\?$'), 'Allow the agent to type "{0}" into [{1}]?'),
  _DynamicRule(RegExp(r'^Photo optimized · (.+) \(−(.+)%\)$'), 'Photo optimized · {0} (−{1}%)'),
  _DynamicRule(RegExp(r'^Exported (.+)$'), 'Exported {0}'),
  _DynamicRule(RegExp(r'^Projected → (.+) \((.+) live\)$'), 'Projected → {0} ({1} live)'),
  _DynamicRule(RegExp(r'^Hosting active \((.+) connected\)$'), 'Hosting active ({0} connected)'),
  _DynamicRule(RegExp(r'^Slide left → (.+)$'), 'Slide left → {0}'),
  _DynamicRule(RegExp(r'^Web search · (.+) sources$'), 'Web search · {0} sources'),
  _DynamicRule(RegExp(r'^Prefill (.+) / (.+) tokens$'), 'Prefill {0} / {1} tokens'),
  _DynamicRule(RegExp(r'^Reasoning in progress \((.+) chars\)$'), 'Reasoning in progress ({0} chars)'),
  _DynamicRule(RegExp(r'^Reasoning \((.+) chars\)$'), 'Reasoning ({0} chars)'),
  _DynamicRule(RegExp(r'^KV Cache hit: (.+) / (.+) tokens reused \((.+)%\)$'), 'KV Cache hit: {0} / {1} tokens reused ({2}%)'),
  _DynamicRule(RegExp(r'^KV Cache hit: (.+) prompt tokens reused$'), 'KV Cache hit: {0} prompt tokens reused'),
  _DynamicRule(RegExp(r'^Delete (.+) selected chats\?$'), 'Delete {0} selected chats?'),
  _DynamicRule(RegExp(r'^Delete \((.+)\)$'), 'Delete ({0})'),
  _DynamicRule(RegExp(r'^(.+) chats deleted$'), '{0} chats deleted'),
  _DynamicRule(RegExp(r'^Purge all (.+) chats\?$'), 'Purge all {0} chats?'),
  _DynamicRule(RegExp(r'^Generate (.+)×(.+) · (.+) steps$'), 'Generate {0}×{1} · {2} steps'),
  _DynamicRule(RegExp(r'^Encoding prompt → Denoising \((.+) steps\) → Decoding RGBA…$'), 'Encoding prompt → Denoising ({0} steps) → Decoding RGBA…'),
  _DynamicRule(RegExp(r'^Freed \+(.+) MiB · (.+) GiB RAM available \((.+) bg apps trimmed\)$'), 'Freed +{0} MiB · {1} GiB RAM available ({2} bg apps trimmed)'),
  _DynamicRule(RegExp(r'^Background apps trimmed · (.+) GiB RAM available$'), 'Background apps trimmed · {0} GiB RAM available'),
  _DynamicRule(RegExp(r'^Imported drafter: (.+) \(auto-paired on next load\)$'), 'Imported drafter: {0} (auto-paired on next load)'),
  _DynamicRule(RegExp(r'^Bluetooth tunnel open \((.+)\)! Paste the server API key below and tap Connect\.$'), 'Bluetooth tunnel open ({0})! Paste the server API key below and tap Connect.'),
  _DynamicRule(RegExp(r'^Connected via Bluetooth \((.+)\) to (.+)!$'), 'Connected via Bluetooth ({0}) to {1}!'),
  _DynamicRule(RegExp(r'^Synced peer (.+)$'), 'Synced peer {0}'),
  _DynamicRule(RegExp(r'^Revoked (.+)\.$'), 'Revoked {0}.'),
  _DynamicRule(RegExp(r'^Paired (.+)$'), 'Paired {0}'),
  _DynamicRule(RegExp(r'^Last used (.+)$'), 'Last used {0}'),
  _DynamicRule(RegExp(r'^Resume \((.+) GB left\)$'), 'Resume ({0} GB left)'),
  _DynamicRule(RegExp(r'^Key synced for (.+)\. Connecting over Bluetooth…$'), 'Key synced for {0}. Connecting over Bluetooth…'),
  _DynamicRule(RegExp(r'^API key loaded for (.+)\. Tap it below once paired in Bluetooth\.$'), 'API key loaded for {0}. Tap it below once paired in Bluetooth.'),
  _DynamicRule(RegExp(r'^Installed \((.+)\)$'), 'Installed ({0})'),
  _DynamicRule(RegExp(r'^Active · Vision \((.+)\)$'), 'Active · Vision ({0})'),
  _DynamicRule(RegExp(r'^Filter (.+) models…$'), 'Filter {0} models…'),
  _DynamicRule(RegExp(r'^(.+) · (.+) GiB free$'), '{0} · {1} GiB free'),
  _DynamicRule(RegExp(r'^(.+) copied$'), '{0} copied'),
  _DynamicRule(RegExp(r'^Server ready · (.+)$'), 'Server ready · {0}'),
  _DynamicRule(RegExp(r'^USB :(.+) · Secured Bearer key$'), 'USB :{0} · Secured Bearer key'),
  _DynamicRule(RegExp(r'^● Connected: (.+)$'), '● Connected: {0}'),
  _DynamicRule(RegExp(r'^Connected: (.+)$'), 'Connected: {0}'),
  _DynamicRule(RegExp(r'^Active on (.+):(.+) · Local router only$'), 'Active on {0}:{1} · Local router only'),
  _DynamicRule(RegExp(r'^Drafters & companions \((.+)\)$'), 'Drafters & companions ({0})'),
  _DynamicRule(RegExp(r'^Vision projectors \((.+)\)$'), 'Vision projectors ({0})'),
  _DynamicRule(RegExp(r'^CPU: (.+)/(.+) optimal threads \((.+) GB/s DRAM\)$'), 'CPU: {0}/{1} optimal threads ({2} GB/s DRAM)'),
  _DynamicRule(
    RegExp(r'^CPU: (.+)/(.+) optimal threads \((.+) GB/s DRAM\)\nGPU: (.+) \((.+)\)\nRAM: (.+) / (.+) GiB · Recommended ctx: (.+)$'),
    'CPU: {0}/{1} optimal threads ({2} GB/s DRAM)\nGPU: {3} ({4})\nRAM: {5} / {6} GiB · Recommended ctx: {7}',
  ),
  _DynamicRule(RegExp(r'^(.+) free of (.+) · ZRAM (.+)$'), '{0} free of {1} · ZRAM {2}'),
  _DynamicRule(RegExp(r'^(.+) available of (.+)$'), '{0} available of {1}'),
  _DynamicRule(RegExp(r'^Model process: (.+)$'), 'Model process: {0}'),
  _DynamicRule(RegExp(r'^Thermal headroom: (.+)%$'), 'Thermal headroom: {0}%'),
  _DynamicRule(RegExp(r'^(.+) of (.+) MiB on this device$'), '{0} of {1} MiB on this device'),
  _DynamicRule(RegExp(r'^(.+) · (.+) shards$'), '{0} · {1} shards'),
  _DynamicRule(RegExp(r'^Tarkh server detected \((.+)\)$'), 'Tarkh server detected ({0})'),
  _DynamicRule(RegExp(r'^Connected to (.+)$'), 'Connected to {0}'),
  _DynamicRule(RegExp(r'^Detected: (.+) \((.+) / (.+) GiB free\)$'), 'Detected: {0} ({1} / {2} GiB free)'),
  _DynamicRule(RegExp(r'^My RAM \((.+)\)$'), 'My RAM ({0})'),
  _DynamicRule(RegExp(r'^All \((.+)\)$'), 'All ({0})'),
  _DynamicRule(RegExp(r'^(\d+) models$'), '{0} models'),
  _DynamicRule(RegExp(r'^(\d+) model$'), '{0} model'),
  _DynamicRule(RegExp(r'^Needs (.+) GB\+$'), 'Needs {0} GB+'),
  _DynamicRule(RegExp(r'^Min (.+) GB RAM$'), 'Needs {0} GB+'),
  _DynamicRule(RegExp(r'^Save downloaded \.gguf files into (.+) then tap Rescan\.$'), 'Save downloaded .gguf files into {0} then tap Rescan.'),
  _DynamicRule(RegExp(r'^Camera unavailable \((.+)\)\. Grant camera permission or paste the Tarkh link instead\.$'), 'Camera unavailable ({0}). Grant camera permission or paste the Tarkh link instead.'),
  _DynamicRule(RegExp(r'^1-tap presets \((.+)\)$'), '1-tap presets ({0})'),
  _DynamicRule(RegExp(r'^Listening \((.+)\) · RFCOMM \+ BLE L2CAP$'), 'Listening ({0}) · RFCOMM + BLE L2CAP'),
  _DynamicRule(RegExp(r'^Listening \((.+)\) · RFCOMM$'), 'Listening ({0}) · RFCOMM'),
  _DynamicRule(RegExp(r'^Copy (.+)$'), 'Copy {0}'),
  _DynamicRule(RegExp(r'^Temperature · (.+)$'), 'Temperature · {0}'),
  _DynamicRule(RegExp(r'^~(.+) MB$'), '~{0} MB'),
  _DynamicRule(RegExp(r'^~(.+) GB$'), '~{0} GB'),
  _DynamicRule(RegExp(r'^Context (.+) / (.+)$'), 'Context {0} / {1}'),
  _DynamicRule(RegExp(r'^Install best model · (.+)$'), 'Install best model · {0}'),
  _DynamicRule(RegExp(r'^(.+) GB free$'), '{0} GB free'),
  _DynamicRule(RegExp(r'^Loading (.+)…$'), 'Loading {0}…'),
  _DynamicRule(RegExp(r'^Load (.+)$'), 'Load {0}'),
  _DynamicRule(RegExp(r'^Recommended for (.+)$'), 'Recommended for {0}'),
  _DynamicRule(RegExp(r'^(.+) measurement\(s\) completed\.$'), '{0} measurement(s) completed.'),
  _DynamicRule(RegExp(r'^(.+) KB/s$'), '{0} KB/s'),
  _DynamicRule(RegExp(r'^(.+) MB/s$'), '{0} MB/s'),
  _DynamicRule(RegExp(r'^(.+) paired$'), '{0} paired'),
  _DynamicRule(RegExp(r'^(.+)h (.+)m left$'), '{0}h {1}m left'),
  _DynamicRule(RegExp(r'^(.+)m (.+)s left$'), '{0}m {1}s left'),
  _DynamicRule(RegExp(r'^(.+)m left$'), '{0}m left'),
  _DynamicRule(RegExp(r'^(.+)s left$'), '{0}s left'),
  _DynamicRule(RegExp(r'^1-Tap Bundle \((.+)\)$'), '1-Tap Bundle ({0})'),
  _DynamicRule(RegExp(r'^Active model: (.+)\. Tap to switch\.$'), 'Active model: {0}. Tap to switch.'),
  _DynamicRule(RegExp(r'^Allow (.+) to connect\? Code: (.+)$'), 'Allow {0} to connect? Code: {1}'),
  _DynamicRule(RegExp(r'^Allow (.+) to connect\?$'), 'Allow {0} to connect?'),
  _DynamicRule(RegExp(r'^Base \.TARKH · (.+)$'), 'Base .TARKH · {0}'),
  _DynamicRule(RegExp(r'^Base GGUF · (.+)$'), 'Base GGUF · {0}'),
  _DynamicRule(RegExp(r'^Budget ≤ (.+) GB$'), 'Budget ≤ {0} GB'),
  _DynamicRule(RegExp(r'^Bundle info \((.+) files\)$'), 'Bundle info ({0} files)'),
  _DynamicRule(RegExp(r'^Cleaned (.+) orphan file\(s\) · Freed (.+)$'), 'Cleaned {0} orphan file(s) · Freed {1}'),
  _DynamicRule(RegExp(r'^Code: (.+)$'), 'Code: {0}'),
  _DynamicRule(RegExp(r'^Connect PC \(USB-C\) \((.+)\)$'), 'Connect PC (USB-C) ({0})'),
  _DynamicRule(RegExp(r'^Connected via Bluetooth \((.+)\) to (.+)$'), 'Connected via Bluetooth ({0}) to {1}'),
  _DynamicRule(RegExp(r'^Connection denied for (.+)\.$'), 'Connection denied for {0}.'),
  _DynamicRule(RegExp(r'^Deleted (.+) file\(s\) · Freed (.+)$'), 'Deleted {0} file(s) · Freed {1}'),
  _DynamicRule(RegExp(r'^Download \((.+)\)$'), 'Download ({0})'),
  _DynamicRule(RegExp(r'^Downloaded (.+) \((.+) file\(s\) · (.+)\)$'), 'Downloaded {0} ({1} file(s) · {2})'),
  _DynamicRule(RegExp(r'^File (.+)/(.+) · (.+)$'), 'File {0}/{1} · {2}'),
  _DynamicRule(RegExp(r'^Source: (.+)$'), 'Source: {0}'),
  _DynamicRule(RegExp(r'^Frees ~(.+) plus its saved prompt cache\.$'), 'Frees ~{0} plus its saved prompt cache.'),
  _DynamicRule(RegExp(r'^Longer context remembers more of your chat \(capped at (.+) for stability\)\.$'), 'Longer context remembers more of your chat (capped at {0} for stability).'),
  _DynamicRule(RegExp(r'^Max Safe RAM: (.+)$'), 'Max Safe RAM: {0}'),
  _DynamicRule(RegExp(r'^Not enough storage: need (.+) GiB free \(including 0\.5 GiB safety margin\), (.+) GiB available\.$'), 'Not enough storage: need {0} GiB free (including 0.5 GiB safety margin), {1} GiB available.'),
  _DynamicRule(RegExp(r'^Pair "(.+)" in Android Bluetooth settings first\.$'), 'Pair "{0}" in Android Bluetooth settings first.'),
  _DynamicRule(RegExp(r'^Paired with (.+)\.$'), 'Paired with {0}.'),
  _DynamicRule(RegExp(r'^Received session from (.+) \(saved locally\)\.$'), 'Received session from {0} (saved locally).'),
  _DynamicRule(RegExp(r'^Remote server models · Context (.+)$'), 'Remote server models · Context {0}'),
  _DynamicRule(RegExp(r'^Sent to (.+) · phone hosting ready$'), 'Sent to {0} · phone hosting ready'),
  _DynamicRule(RegExp(r'^Session reclaimed on (.+)\.$'), 'Session reclaimed on {0}.'),
  _DynamicRule(RegExp(r'^Sorted by recently used · Context (.+)$'), 'Sorted by recently used · Context {0}'),
  _DynamicRule(RegExp(r'^Tap to load (.+) \(skipped auto-reload to protect memory\)$'), 'Tap to load {0} (skipped auto-reload to protect memory)'),
  _DynamicRule(RegExp(r'^USB-C :(.+) · 1-Tap Pairing & Bearer Auth$'), 'USB-C :{0} · 1-Tap Pairing & Bearer Auth'),
  _DynamicRule(RegExp(r'^View image (.+)$'), 'View image {0}'),
  _DynamicRule(RegExp(r'^≤ (.+) GB$'), '≤ {0} GB'),
  _DynamicRule(RegExp(r'^(.+) GiB$'), '{0} GiB'),
  _DynamicRule(RegExp(r'^(.+) GB$'), '{0} GB'),
  _DynamicRule(RegExp(r'^(.+) MB$'), '{0} MB'),
];

String? _translateTemplate(String english, Map<String, String> table) {
  for (final rule in _kDynamicRules) {
    final match = rule.pattern.firstMatch(english);
    if (match != null) {
      final tpl = table[rule.templateKey];
      if (tpl == null) return null;
      var out = tpl;
      for (var i = 1; i <= match.groupCount; i++) {
        out = out.replaceAll('{${i - 1}}', match.group(i) ?? '');
      }
      return out;
    }
  }
  return null;
}

extension AppTranslation on BuildContext {
  AppLanguage get appLanguage =>
      AppLanguage.fromLocale(Localizations.localeOf(this));

  String tr(String english, String french) => appLanguage.text(english, french);
}
