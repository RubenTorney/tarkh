import 'app_language.dart';
import 'model_catalog.dart';

/// Human-friendly starter model tiers presented during first-run onboarding
/// (deliberately avoiding technical acronyms like TVQ, PLE, BinKV, or MoE).
enum TarkhStarterTier {
  quickTest(
    catalogId: 'nanbeige_4_3_tarkh_v2',
    fallbackCatalogId: 'qwen3_5_0_8b',
    approxSizeGb: 1.9,
    minRamGb: 4,
  ),
  fastDaily(
    catalogId: 'minicpm5_15b_tarkh_v2_s',
    fallbackCatalogId: 'minicpm5_15b_tarkh_v2',
    approxSizeGb: 3.9,
    minRamGb: 8,
  ),
  proVision(
    catalogId: 'qwen4_35b_tarkh_v2_m',
    fallbackCatalogId: 'qwen4_35b_tarkh_v2',
    approxSizeGb: 13.8,
    minRamGb: 12,
  );

  const TarkhStarterTier({
    required this.catalogId,
    required this.fallbackCatalogId,
    required this.approxSizeGb,
    required this.minRamGb,
  });

  final String catalogId;
  final String fallbackCatalogId;
  final double approxSizeGb;
  final int minRamGb;
}

enum DeviceReadinessLevel { ready, caution, actionNeeded }

class DeviceReadinessReport {
  const DeviceReadinessReport({
    required this.level,
    required this.recommendedTier,
    required this.ramGb,
    required this.freeStorageGb,
    required this.batteryTempC,
    required this.hasInstalledModel,
    required this.headline,
    required this.detail,
  });

  final DeviceReadinessLevel level;
  final TarkhStarterTier recommendedTier;
  final double? ramGb;
  final double? freeStorageGb;
  final double? batteryTempC;
  final bool hasInstalledModel;
  final String headline;
  final String detail;
}

class TarkhFaqItem {
  const TarkhFaqItem({
    required this.id,
    required this.category,
    required this.question,
    required this.answer,
    required this.keywords,
  });

  final String id;
  final String category;
  final String question;
  final String answer;
  final List<String> keywords;

  bool matchesQuery(String rawQuery) {
    final q = rawQuery.trim().toLowerCase();
    if (q.isEmpty) return true;
    if (question.toLowerCase().contains(q)) return true;
    if (answer.toLowerCase().contains(q)) return true;
    if (category.toLowerCase().contains(q)) return true;
    return keywords.any((k) => k.toLowerCase().contains(q));
  }
}

/// Recommends the best beginner tier based on device RAM and available storage.
TarkhStarterTier recommendStarterTier({
  int? totalRamBytes,
  int? freeStorageBytes,
}) {
  final freeGb = freeStorageBytes != null && freeStorageBytes > 0
      ? freeStorageBytes / 1073741824.0
      : null;
  if (totalRamBytes == null || totalRamBytes <= 0) {
    if (freeGb != null && freeGb < 5.0) return TarkhStarterTier.quickTest;
    return TarkhStarterTier.fastDaily;
  }
  final ramTier = RamTier.fromTotalBytes(totalRamBytes);
  return switch (ramTier) {
    RamTier.ram6 => TarkhStarterTier.quickTest,
    RamTier.ram8 => (freeGb != null && freeGb < 5.5)
        ? TarkhStarterTier.quickTest
        : TarkhStarterTier.fastDaily,
    RamTier.ram12 || RamTier.ram24 => (freeGb != null && freeGb < 16.0)
        ? (freeGb < 5.5
              ? TarkhStarterTier.quickTest
              : TarkhStarterTier.fastDaily)
        : TarkhStarterTier.proVision,
  };
}

/// Pure, testable phone readiness evaluator for both Onboarding and Help Center.
DeviceReadinessReport evaluatePhoneReadiness({
  required AppLanguage lang,
  int? totalRamBytes,
  int? freeStorageBytes,
  double? batteryTempC,
  required bool hasInstalledModel,
}) {
  final ramGb = totalRamBytes != null && totalRamBytes > 0
      ? RamTier.nominalDeviceRamGb(totalRamBytes)
      : null;
  final freeGb = freeStorageBytes != null && freeStorageBytes > 0
      ? freeStorageBytes / 1073741824.0
      : null;
  final tier = recommendStarterTier(
    totalRamBytes: totalRamBytes,
    freeStorageBytes: freeStorageBytes,
  );

  if (batteryTempC != null && batteryTempC >= 39.0) {
    return DeviceReadinessReport(
      level: DeviceReadinessLevel.caution,
      recommendedTier: tier,
      ramGb: ramGb,
      freeStorageGb: freeGb,
      batteryTempC: batteryTempC,
      hasInstalledModel: hasInstalledModel,
      headline: TarkhGuideStrings.diagWarmTitle(lang),
      detail: TarkhGuideStrings.diagWarmBody(lang, batteryTempC),
    );
  }
  if (freeGb != null && freeGb < 2.5) {
    return DeviceReadinessReport(
      level: DeviceReadinessLevel.actionNeeded,
      recommendedTier: tier,
      ramGb: ramGb,
      freeStorageGb: freeGb,
      batteryTempC: batteryTempC,
      hasInstalledModel: hasInstalledModel,
      headline: TarkhGuideStrings.diagLowSpaceTitle(lang),
      detail: TarkhGuideStrings.diagLowSpaceBody(lang, freeGb),
    );
  }
  if (!hasInstalledModel) {
    return DeviceReadinessReport(
      level: DeviceReadinessLevel.ready,
      recommendedTier: tier,
      ramGb: ramGb,
      freeStorageGb: freeGb,
      batteryTempC: batteryTempC,
      hasInstalledModel: hasInstalledModel,
      headline: TarkhGuideStrings.diagReadyPickTitle(lang),
      detail: TarkhGuideStrings.diagReadyPickBody(lang, ramGb, freeGb),
    );
  }
  return DeviceReadinessReport(
    level: DeviceReadinessLevel.ready,
    recommendedTier: tier,
    ramGb: ramGb,
    freeStorageGb: freeGb,
    batteryTempC: batteryTempC,
    hasInstalledModel: hasInstalledModel,
    headline: TarkhGuideStrings.diagAllGoodTitle(lang),
    detail: TarkhGuideStrings.diagAllGoodBody(lang, ramGb, freeGb),
  );
}

/// Complete 16-language strings for Tarkh Onboarding, Readiness & Help FAQ.
class TarkhGuideStrings {
  TarkhGuideStrings._();

  static String _pick(AppLanguage lang, Map<AppLanguage, String> map) {
    return map[lang] ?? map[AppLanguage.en]!;
  }

  static String helpTitle(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: 'Help & Guide',
    AppLanguage.fr: 'Aide & Guide',
    AppLanguage.zh: '帮助与指南',
    AppLanguage.zhHant: '說明與指南',
    AppLanguage.ja: 'ヘルプ & ガイド',
    AppLanguage.ko: '도움말 & 가이드',
    AppLanguage.es: 'Ayuda y Guía',
    AppLanguage.pt: 'Ajuda e Guia',
    AppLanguage.ru: 'Помощь и гид',
    AppLanguage.de: 'Hilfe & Anleitung',
    AppLanguage.it: 'Aiuto e Guida',
    AppLanguage.vi: 'Trợ giúp & Hướng dẫn',
    AppLanguage.id: 'Bantuan & Panduan',
    AppLanguage.th: 'ช่วยเหลือ & คู่มือ',
    AppLanguage.hi: 'सहायता और गाइड',
    AppLanguage.ar: 'المساعدة والدليل',
  });

  static String welcomeTitle(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: 'Private AI, right on your phone',
    AppLanguage.fr: 'Votre IA privée, directement sur votre téléphone',
    AppLanguage.zh: '100% 私密本地 AI，就在你的手机上',
    AppLanguage.zhHant: '100% 私密本機 AI，就在你的手機上',
    AppLanguage.ja: '100% プライベートなローカル AI をスマホで',
    AppLanguage.ko: '내 휴대폰에서 바로 실행되는 프라이빗 AI',
    AppLanguage.es: 'IA privada, directamente en tu teléfono',
    AppLanguage.pt: 'IA privada, direto no seu telefone',
    AppLanguage.ru: 'Приватный ИИ прямо на вашем телефоне',
    AppLanguage.de: 'Private KI direkt auf deinem Smartphone',
    AppLanguage.it: 'IA privata, direttamente sul tuo telefono',
    AppLanguage.vi: 'AI riêng tư ngay trên điện thoại của bạn',
    AppLanguage.id: 'AI pribadi langsung di ponsel Anda',
    AppLanguage.th: 'AI ส่วนตัว 100% บนมือถือของคุณ',
    AppLanguage.hi: '100% निजी लोकल AI, सीधे आपके फ़ोन पर',
    AppLanguage.ar: 'ذكاء اصطناعي خاص بالكامل على هاتفك',
  });

  static String welcomeSubtitle(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en:
        'No cloud account, no subscription, no tracking. Everything runs locally and even works in Airplane Mode.',
    AppLanguage.fr:
        'Sans compte cloud, sans abonnement, sans pistage. Tout tourne localement et fonctionne même en mode avion.',
    AppLanguage.zh: '无需云端账号，零订阅，零追踪。全部在本地运行，飞行模式也能正常使用。',
    AppLanguage.zhHant: '無需雲端帳號，零訂閱，零追蹤。全部在本機執行，飛航模式也能使用。',
    AppLanguage.ja: 'クラウド不要・無料・トラッキングなし。機内モードでも完全にオフラインで動作します。',
    AppLanguage.ko: '클라우드 계정, 구독, 추적 없음. 비행기 모드에서도 완전히 오프라인으로 동작합니다.',
    AppLanguage.es:
        'Sin cuenta en la nube, sin suscripción, sin rastreo. Todo corre localmente e incluso funciona en modo avión.',
    AppLanguage.pt:
        'Sem conta na nuvem, sem assinatura, sem rastreamento. Tudo roda localmente, até em modo avião.',
    AppLanguage.ru:
        'Без облачных аккаунтов, подписок и слежки. Все работает локально, даже в режиме полета.',
    AppLanguage.de:
        'Kein Cloud-Konto, kein Abo, kein Tracking. Alles läuft lokal und funktioniert sogar im Flugmodus.',
    AppLanguage.it:
        'Nessun account cloud, nessun abbonamento, nessun tracciamento. Tutto gira in locale, anche in modalità aereo.',
    AppLanguage.vi:
        'Không cần tài khoản đám mây, không thu phí, không theo dõi. Hoạt động hoàn toàn ngoại tuyến cả khi bật chế độ máy bay.',
    AppLanguage.id:
        'Tanpa akun cloud, tanpa langganan, tanpa pelacakan. Berjalan lokal sepenuhnya bahkan saat mode pesawat.',
    AppLanguage.th:
        'ไม่ต้องใช้บัญชีคลาวด์ ไม่มีค่าสมาชิก ไม่มีการติดตาม ทำงานบนเครื่อง 100% แม้เปิดโหมดเครื่องบิน',
    AppLanguage.hi:
        'कोई क्लाउड अकाउंट नहीं, कोई सब्सक्रिप्शन नहीं, कोई ट्रैकिंग नहीं। सब कुछ लोकल चलता है और एयरप्लेन मोड में भी काम करता है।',
    AppLanguage.ar:
        'دون حساب سحابي أو اشتراك أو تتبع. يعمل كل شيء محليًا حتى في وضع الطيران.',
  });

  static String step2Title(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: 'Pick your first AI brain',
    AppLanguage.fr: 'Choisissez votre première IA',
    AppLanguage.zh: '选择你的第一个本地 AI 模型',
    AppLanguage.zhHant: '選擇你的第一個本機 AI 模型',
    AppLanguage.ja: '最初の AI モデルを選択',
    AppLanguage.ko: '첫 번째 AI 모델 선택',
    AppLanguage.es: 'Elige tu primera IA local',
    AppLanguage.pt: 'Escolha sua primeira IA local',
    AppLanguage.ru: 'Выберите первую модель ИИ',
    AppLanguage.de: 'Wähle dein erstes KI-Modell',
    AppLanguage.it: 'Scegli la tua prima IA locale',
    AppLanguage.vi: 'Chọn mô hình AI đầu tiên của bạn',
    AppLanguage.id: 'Pilih model AI pertama Anda',
    AppLanguage.th: 'เลือกโมเดล AI แรกของคุณ',
    AppLanguage.hi: 'अपना पहला AI मॉडल चुनें',
    AppLanguage.ar: 'اختر أول نموذج ذكاء اصطناعي',
  });

  static String step2Subtitle(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en:
        'We already highlighted the best match for your phone memory. Downloads resume automatically even with the screen off.',
    AppLanguage.fr:
        'Nous avons sélectionné le meilleur choix selon la mémoire de votre téléphone. Le téléchargement continue même écran éteint.',
    AppLanguage.zh: '我们已根据手机内存为你标出最佳推荐。锁屏或息屏时下载也会自动断点续传。',
    AppLanguage.zhHant: '我們已依據手機記憶體標出最佳推薦。關閉螢幕時下載也會自動續傳。',
    AppLanguage.ja: '端末のメモリに合わせて最適なモデルを自動推奨しています。画面を消してもダウンロードは継続します。',
    AppLanguage.ko: '기기 메모리에 가장 잘 맞는 모델을 자동 추천했습니다. 화면을 꺼도 다운로드가 이어집니다.',
    AppLanguage.es:
        'Hemos resaltado la mejor opción para la memoria de tu teléfono. Las descargas continúan incluso con la pantalla apagada.',
    AppLanguage.pt:
        'Destacamos a melhor opção para a memória do seu telefone. Os downloads continuam mesmo com a tela desligada.',
    AppLanguage.ru:
        'Мы уже отметили лучший вариант под память вашего телефона. Загрузка продолжается даже при выключенном экране.',
    AppLanguage.de:
        'Wir haben bereits die beste Wahl für deinen Speicher markiert. Downloads laufen auch bei ausgeschaltetem Bildschirm weiter.',
    AppLanguage.it:
        'Abbiamo evidenziato la scelta migliore per la memoria del tuo telefono. Il download continua anche a schermo spento.',
    AppLanguage.vi:
        'Chúng tôi đã đánh dấu lựa chọn phù hợp nhất với RAM máy bạn. Tải xuống vẫn tiếp tục ngay cả khi tắt màn hình.',
    AppLanguage.id:
        'Kami telah menandai pilihan terbaik untuk RAM ponsel Anda. Unduhan tetap berjalan meski layar mati.',
    AppLanguage.th:
        'เราเลือกตัวที่เหมาะกับ RAM เครื่องของคุณไว้ให้แล้ว ดาวน์โหลดต่อได้แม้ปิดหน้าจอ',
    AppLanguage.hi:
        'हमने आपके फ़ोन की RAM के अनुसार सबसे अच्छा विकल्प चुन दिया है। स्क्रीन बंद होने पर भी डाउनलोड जारी रहता है।',
    AppLanguage.ar:
        'لقد حددنا أفضل خيار حسب ذاكرة هاتفك. يستمر التنزيل تلقائيًا حتى عند إغلاق الشاشة.',
  });

  static String step3Title(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: '3 quick tips to get the best experience',
    AppLanguage.fr: '3 astuces rapides pour bien démarrer',
    AppLanguage.zh: '3 个快速上手小贴士',
    AppLanguage.zhHant: '3 個快速上手小撇步',
    AppLanguage.ja: '快適に使うための 3 つのヒント',
    AppLanguage.ko: '더 잘 활용하는 3가지 팁',
    AppLanguage.es: '3 consejos rápidos para empezar bien',
    AppLanguage.pt: '3 dicas rápidas para começar bem',
    AppLanguage.ru: '3 быстрых совета для комфортной работы',
    AppLanguage.de: '3 schnelle Tipps für den besten Start',
    AppLanguage.it: '3 consigli rapidi per iniziare al meglio',
    AppLanguage.vi: '3 mẹo nhanh để sử dụng hiệu quả nhất',
    AppLanguage.id: '3 tips cepat untuk pengalaman terbaik',
    AppLanguage.th: '3 เคล็ดลับสั้นๆ สำหรับเริ่มต้น',
    AppLanguage.hi: 'बेहतर अनुभव के लिए 3 त्वरित सुझाव',
    AppLanguage.ar: '3 نصائح سريعة لأفضل تجربة',
  });

  static String recommendedBadge(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: 'Recommended for your phone',
    AppLanguage.fr: 'Recommandé pour votre téléphone',
    AppLanguage.zh: '推荐给你的手机',
    AppLanguage.zhHant: '推薦給你的手機',
    AppLanguage.ja: 'この端末におすすめ',
    AppLanguage.ko: '내 기기 추천',
    AppLanguage.es: 'Recomendado para tu teléfono',
    AppLanguage.pt: 'Recomendado para seu telefone',
    AppLanguage.ru: 'Рекомендуется для вашего телефона',
    AppLanguage.de: 'Empfohlen für dein Gerät',
    AppLanguage.it: 'Consigliato per il tuo telefono',
    AppLanguage.vi: 'Khuyên dùng cho máy của bạn',
    AppLanguage.id: 'Disarankan untuk ponsel Anda',
    AppLanguage.th: 'แนะนำสำหรับเครื่องของคุณ',
    AppLanguage.hi: 'आपके फ़ोन के लिए अनुशंसित',
    AppLanguage.ar: 'موصى به لهاتفك',
  });

  static String skipLabel(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: 'Skip',
    AppLanguage.fr: 'Passer',
    AppLanguage.zh: '跳过',
    AppLanguage.zhHant: '略過',
    AppLanguage.ja: 'スキップ',
    AppLanguage.ko: '건너뛰기',
    AppLanguage.es: 'Omitir',
    AppLanguage.pt: 'Pular',
    AppLanguage.ru: 'Пропустить',
    AppLanguage.de: 'Überspringen',
    AppLanguage.it: 'Salta',
    AppLanguage.vi: 'Bỏ qua',
    AppLanguage.id: 'Lewati',
    AppLanguage.th: 'ข้าม',
    AppLanguage.hi: 'छोड़ें',
    AppLanguage.ar: 'تخطي',
  });

  static String nextLabel(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: 'Continue',
    AppLanguage.fr: 'Continuer',
    AppLanguage.zh: '继续',
    AppLanguage.zhHant: '繼續',
    AppLanguage.ja: '次へ',
    AppLanguage.ko: '계속',
    AppLanguage.es: 'Continuar',
    AppLanguage.pt: 'Continuar',
    AppLanguage.ru: 'Далее',
    AppLanguage.de: 'Weiter',
    AppLanguage.it: 'Continua',
    AppLanguage.vi: 'Tiếp tục',
    AppLanguage.id: 'Lanjutkan',
    AppLanguage.th: 'ถัดไป',
    AppLanguage.hi: 'आगे बढ़ें',
    AppLanguage.ar: 'متابعة',
  });

  static String backLabel(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: 'Back',
    AppLanguage.fr: 'Retour',
    AppLanguage.zh: '返回',
    AppLanguage.zhHant: '返回',
    AppLanguage.ja: '戻る',
    AppLanguage.ko: '뒤로',
    AppLanguage.es: 'Atrás',
    AppLanguage.pt: 'Voltar',
    AppLanguage.ru: 'Назад',
    AppLanguage.de: 'Zurück',
    AppLanguage.it: 'Indietro',
    AppLanguage.vi: 'Quay lại',
    AppLanguage.id: 'Kembali',
    AppLanguage.th: 'ย้อนกลับ',
    AppLanguage.hi: 'पीछे',
    AppLanguage.ar: 'رجوع',
  });

  static String startChatLabel(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: 'Start chatting',
    AppLanguage.fr: 'Commencer à discuter',
    AppLanguage.zh: '开始对话',
    AppLanguage.zhHant: '開始對話',
    AppLanguage.ja: 'チャットを始める',
    AppLanguage.ko: '채팅 시작하기',
    AppLanguage.es: 'Empezar a chatear',
    AppLanguage.pt: 'Começar a conversar',
    AppLanguage.ru: 'Начать чат',
    AppLanguage.de: 'Chat starten',
    AppLanguage.it: 'Inizia a chattare',
    AppLanguage.vi: 'Bắt đầu trò chuyện',
    AppLanguage.id: 'Mulai mengobrol',
    AppLanguage.th: 'เริ่มแชต',
    AppLanguage.hi: 'चैट शुरू करें',
    AppLanguage.ar: 'ابدأ المحادثة',
  });

  static String searchFaqHint(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: 'Search help (privacy, heating, PC, Pi 5...)',
    AppLanguage.fr: 'Rechercher (vie privée, chauffe, PC, Pi 5...)',
    AppLanguage.zh: '搜索帮助（隐私、发热、电脑、树莓派 5...）',
    AppLanguage.zhHant: '搜尋說明（隱私、發熱、電腦、Pi 5...）',
    AppLanguage.ja: 'ヘルプを検索（プライバシー、発熱、PC、Pi 5...）',
    AppLanguage.ko: '도움말 검색 (개인정보, 발열, PC, Pi 5...)',
    AppLanguage.es: 'Buscar ayuda (privacidad, calor, PC, Pi 5...)',
    AppLanguage.pt: 'Pesquisar ajuda (privacidade, calor, PC, Pi 5...)',
    AppLanguage.ru: 'Поиск по справке (приватность, нагрев, ПК, Pi 5...)',
    AppLanguage.de: 'Hilfe durchsuchen (Datenschutz, Wärme, PC, Pi 5...)',
    AppLanguage.it: 'Cerca aiuto (privacy, calore, PC, Pi 5...)',
    AppLanguage.vi: 'Tìm trợ giúp (riêng tư, nóng máy, PC, Pi 5...)',
    AppLanguage.id: 'Cari bantuan (privasi, panas, PC, Pi 5...)',
    AppLanguage.th: 'ค้นหาคำแนะนำ (ความเป็นส่วนตัว, ความร้อน, PC, Pi 5...)',
    AppLanguage.hi: 'सहायता खोजें (गोपनीयता, गर्मी, PC, Pi 5...)',
    AppLanguage.ar: 'ابحث في المساعدة (الخصوصية، الحرارة، الكمبيوتر، Pi 5...)',
  });

  static String replayTourLabel(AppLanguage lang) => _pick(lang, const {
    AppLanguage.en: 'Replay starter guide',
    AppLanguage.fr: 'Revoir le tutoriel de démarrage',
    AppLanguage.zh: '重新查看新手引导',
    AppLanguage.zhHant: '重看新手導覽',
    AppLanguage.ja: 'スタートガイドをもう一度見る',
    AppLanguage.ko: '시작 가이드 다시 보기',
    AppLanguage.es: 'Repetir guía inicial',
    AppLanguage.pt: 'Rever guia inicial',
    AppLanguage.ru: 'Повторить обучение',
    AppLanguage.de: 'Einführung erneut starten',
    AppLanguage.it: 'Rivedi la guida iniziale',
    AppLanguage.vi: 'Xem lại hướng dẫn bắt đầu',
    AppLanguage.id: 'Ulangi panduan awal',
    AppLanguage.th: 'ดูคู่มือเริ่มต้นอีกครั้ง',
    AppLanguage.hi: 'शुरुआती गाइड फिर से देखें',
    AppLanguage.ar: 'إعادة عرض دليل البداية',
  });

  static String tierTitle(AppLanguage lang, TarkhStarterTier tier) {
    return switch (tier) {
      TarkhStarterTier.quickTest => _pick(lang, const {
        AppLanguage.en: 'Quick Test (~1.9 GB)',
        AppLanguage.fr: 'Découverte Rapide (~1.9 Go)',
        AppLanguage.zh: '轻量快速体验 (~1.9 GB)',
        AppLanguage.zhHant: '輕量快速體驗 (~1.9 GB)',
        AppLanguage.ja: '軽量クイック体験 (~1.9 GB)',
        AppLanguage.ko: '가벼운 빠른 체험 (~1.9 GB)',
        AppLanguage.es: 'Prueba Rápida (~1.9 GB)',
        AppLanguage.pt: 'Teste Rápido (~1.9 GB)',
        AppLanguage.ru: 'Быстрый старт (~1.9 ГБ)',
        AppLanguage.de: 'Schnellstart (~1.9 GB)',
        AppLanguage.it: 'Prova Rapida (~1.9 GB)',
        AppLanguage.vi: 'Dùng thử nhanh (~1.9 GB)',
        AppLanguage.id: 'Uji Cepat (~1.9 GB)',
        AppLanguage.th: 'ทดลองด่วน (~1.9 GB)',
        AppLanguage.hi: 'त्वरित परीक्षण (~1.9 GB)',
        AppLanguage.ar: 'تجربة سريعة (~1.9 GB)',
      }),
      TarkhStarterTier.fastDaily => _pick(lang, const {
        AppLanguage.en: 'Fast Daily Chat (~3.9 GB)',
        AppLanguage.fr: 'Quotidien Ultra-Rapide (~3.9 Go)',
        AppLanguage.zh: '日常高速对话 (~3.9 GB)',
        AppLanguage.zhHant: '日常高速對話 (~3.9 GB)',
        AppLanguage.ja: '日常高速チャット (~3.9 GB)',
        AppLanguage.ko: '일상 초고속 채팅 (~3.9 GB)',
        AppLanguage.es: 'Chat Diario Rápido (~3.9 GB)',
        AppLanguage.pt: 'Chat Diário Rápido (~3.9 GB)',
        AppLanguage.ru: 'Быстрый на каждый день (~3.9 ГБ)',
        AppLanguage.de: 'Schneller Alltag (~3.9 GB)',
        AppLanguage.it: 'Chat Quotidiana Veloce (~3.9 GB)',
        AppLanguage.vi: 'Trò chuyện nhanh hằng ngày (~3.9 GB)',
        AppLanguage.id: 'Obrolan Harian Cepat (~3.9 GB)',
        AppLanguage.th: 'แชตประจำวันความเร็วสูง (~3.9 GB)',
        AppLanguage.hi: 'तेज़ दैनिक चैट (~3.9 GB)',
        AppLanguage.ar: 'دردشة يومية سريعة (~3.9 GB)',
      }),
      TarkhStarterTier.proVision => _pick(lang, const {
        AppLanguage.en: 'Pro Code & Vision (~13.8 GB)',
        AppLanguage.fr: 'Expert Code & Vision (~13.8 Go)',
        AppLanguage.zh: '专业编程与识图 (~13.8 GB)',
        AppLanguage.zhHant: '專業程式與識圖 (~13.8 GB)',
        AppLanguage.ja: 'プロ向けコード & ビジョン (~13.8 GB)',
        AppLanguage.ko: '프로 코딩 & 비전 (~13.8 GB)',
        AppLanguage.es: 'Experto Código y Visión (~13.8 GB)',
        AppLanguage.pt: 'Pro Código e Visão (~13.8 GB)',
        AppLanguage.ru: 'Профи: Код и Зрение (~13.8 ГБ)',
        AppLanguage.de: 'Pro Code & Vision (~13.8 GB)',
        AppLanguage.it: 'Pro Codice e Visione (~13.8 GB)',
        AppLanguage.vi: 'Chuyên sâu Code & Ảnh (~13.8 GB)',
        AppLanguage.id: 'Pro Kode & Visi (~13.8 GB)',
        AppLanguage.th: 'โปร โค้ด & วิเคราะห์ภาพ (~13.8 GB)',
        AppLanguage.hi: 'प्रो कोड और विज़न (~13.8 GB)',
        AppLanguage.ar: 'احترافي للبرمجة والرؤية (~13.8 GB)',
      }),
    };
  }

  static String tierSubtitle(AppLanguage lang, TarkhStarterTier tier) {
    return switch (tier) {
      TarkhStarterTier.quickTest => lang.text(
        'Smallest download. Great for 4-6 GB phones or trying Tarkh in 1 minute on mobile data.',
        'Téléchargement le plus léger. Idéal sur 4-6 Go de RAM ou pour tester Tarkh en 1 minute.',
      ),
      TarkhStarterTier.fastDaily => lang.text(
        'Instant replies for writing, summaries, and daily questions. Ideal for 8 GB+ phones.',
        'Réponses très rapides pour écrire, résumer et discuter. Idéal sur téléphones 8 Go+.',
      ),
      TarkhStarterTier.proVision => lang.text(
        'Flagship 35B reasoning, coding, and offline photo/PDF reading. Best on 12 GB+ phones over Wi-Fi.',
        'Modèle phare 35B pour raisonner, coder et lire photos/PDF hors-ligne. Idéal sur 12 Go+ en Wi-Fi.',
      ),
    };
  }

  static String diagWarmTitle(AppLanguage lang) => lang.text(
    'Phone is warm right now',
    'Votre téléphone est chaud en ce moment',
  );

  static String diagWarmBody(AppLanguage lang, double tempC) => lang.text(
    'Battery is at ${tempC.toStringAsFixed(1)} C. Switch to Eco mode for cooler, steady replies.',
    'Batterie à ${tempC.toStringAsFixed(1)} C. Passez en mode Éco pour garder des réponses fluides et fraîches.',
  );

  static String diagLowSpaceTitle(AppLanguage lang) => lang.text(
    'Low storage space',
    'Espace de stockage faible',
  );

  static String diagLowSpaceBody(AppLanguage lang, double freeGb) => lang.text(
    'Only ${freeGb.toStringAsFixed(1)} GB free. Free up at least 2.5 GB before downloading an AI model.',
    'Seulement ${freeGb.toStringAsFixed(1)} Go libres. Libérez au moins 2.5 Go avant de télécharger un modèle.',
  );

  static String diagReadyPickTitle(AppLanguage lang) => lang.text(
    'Device ready: install your first AI model',
    'Appareil prêt : installez votre premier modèle',
  );

  static String diagReadyPickBody(
    AppLanguage lang,
    double? ramGb,
    double? freeGb,
  ) {
    final ramText = ramGb != null
        ? '${ramGb.round()} ${lang.text('GB RAM', 'Go RAM')}'
        : 'ARM64';
    final diskText = freeGb != null
        ? '${freeGb.toStringAsFixed(1)} ${lang.text('GB free', 'Go libres')}'
        : '';
    final summary = diskText.isEmpty ? ramText : '$ramText · $diskText';
    return lang.text(
      '$summary detected. Pick a starter model to begin chatting 100% offline.',
      '$summary détectés. Choisissez un modèle de démarrage pour discuter 100% hors-ligne.',
    );
  }

  static String diagAllGoodTitle(AppLanguage lang) => lang.text(
    'Everything looks healthy',
    'Tout est prêt et en bon état',
  );

  static String diagAllGoodBody(
    AppLanguage lang,
    double? ramGb,
    double? freeGb,
  ) {
    final parts = <String>[
      if (ramGb != null) '${ramGb.round()} ${lang.text('GB RAM', 'Go RAM')}',
      if (freeGb != null)
        '${freeGb.toStringAsFixed(1)} ${lang.text('GB free', 'Go libres')}',
    ];
    final prefix = parts.isEmpty ? '' : '${parts.join(' · ')} · ';
    return lang.text(
      '${prefix}Local AI model installed and ready for offline chat.',
      '${prefix}Modèle IA local installé et prêt pour le chat hors-ligne.',
    );
  }

  static String aiTransparencyNote(AppLanguage lang) => lang.text(
    'Tarkh runs open-source AI models 100% locally on your device. AI answers can sometimes be inaccurate: double-check important facts.',
    'Tarkh exécute des modèles IA open-source 100% localement sur votre appareil. Vérifiez toujours les informations importantes.',
  );

  static List<TarkhFaqItem> faqItems(AppLanguage lang) {
    return [
      TarkhFaqItem(
        id: 'privacy_airplane',
        category: lang.text('Privacy', 'Vie privée'),
        question: lang.text(
          'Is Tarkh really 100% private? How can I verify?',
          'Tarkh est-il vraiment 100% privé ? Comment le vérifier ?',
        ),
        answer: lang.text(
          'Yes. Once a model is downloaded, turn on Airplane Mode and send a message: Tarkh answers locally using your phone processor with zero cloud servers and zero tracking. Internet is only used when downloading models or if you explicitly enable Web Search.',
          'Oui. Une fois un modèle téléchargé, activez le mode avion et envoyez un message : Tarkh répond directement sur votre téléphone, sans serveur cloud ni pistage. Internet ne sert qu’au téléchargement des modèles ou si vous activez volontairement la Recherche Web.',
        ),
        keywords: const ['privacy', 'offline', 'airplane', 'avion', 'cloud', 'data'],
      ),
      TarkhFaqItem(
        id: 'which_model',
        category: lang.text('Models', 'Modèles'),
        question: lang.text(
          'Which AI model should I pick for my phone?',
          'Quel modèle choisir pour mon téléphone ?',
        ),
        answer: lang.text(
          '4-6 GB RAM: Quick Test (Nanbeige4.3-3B, ~1.9 GB). 8 GB RAM: Fast Daily Chat (MiniCPM5-15B-S, ~3.9 GB). 12 GB+ RAM: Pro Code & Vision (Qwen4-35B-M, ~8 GB + companion files). Tarkh automatically highlights the safest match for your memory.',
          '4-6 Go RAM : Découverte Rapide (Nanbeige4.3-3B, ~1.9 Go). 8 Go RAM : Quotidien Rapide (MiniCPM5-15B-S, ~3.9 Go). 12 Go+ RAM : Expert Code & Vision (Qwen4-35B-M, ~8 Go + compagnons). Tarkh met automatiquement en avant le modèle adapté à votre mémoire.',
        ),
        keywords: const ['ram', 'model', 'qwen', 'minicpm', 'size', 'tier', 'mémoire'],
      ),
      TarkhFaqItem(
        id: 'downloads_size',
        category: lang.text('Downloads', 'Téléchargements'),
        question: lang.text(
          'Why are downloads several gigabytes, and can I lock my screen?',
          'Pourquoi les modèles pèsent-ils plusieurs gigaoctets, et puis-je verrouiller l’écran ?',
        ),
        answer: lang.text(
          'Because the entire AI brain lives on your phone instead of a datacenter! Downloads run in a protected background service with automatic resume, so you can lock your screen or switch apps without losing progress.',
          'Parce que tout le cerveau de l’IA est stocké sur votre téléphone au lieu d’un datacenter ! Les téléchargements tournent en service protégé avec reprise automatique : vous pouvez verrouiller l’écran sans perdre la progression.',
        ),
        keywords: const ['download', 'wifi', 'gb', 'size', 'screen', 'resume', 'télécharger'],
      ),
      TarkhFaqItem(
        id: 'heating_profiles',
        category: lang.text('Performance', 'Performance'),
        question: lang.text(
          'My phone gets warm during long sessions. What should I do?',
          'Mon téléphone chauffe pendant une longue session, que faire ?',
        ),
        answer: lang.text(
          'Open Settings and switch the power profile from Max/Balanced to Eco. Eco mode runs on efficient cores to keep battery temperature low while staying fast enough to read comfortably.',
          'Ouvrez les Réglages et passez le profil d’énergie sur Éco. Le mode Éco utilise les cœurs efficaces pour garder une batterie fraîche tout en restant fluide à la lecture.',
        ),
        keywords: const ['heat', 'hot', 'battery', 'eco', 'thermal', 'chauffe', 'batterie'],
      ),
      TarkhFaqItem(
        id: 'photos_docs',
        category: lang.text('Features', 'Fonctions'),
        question: lang.text(
          'Can Tarkh read my photos, PDFs, or export Word/Excel/PowerPoint files?',
          'Tarkh peut-il lire mes photos/PDF ou exporter en Word, Excel et PowerPoint ?',
        ),
        answer: lang.text(
          'Yes! Tap the attachment icon in the composer to add photos (with Qwen4 Vision), PDFs, Word, Excel, PowerPoint, CSV, or code files. Tap Export on any reply to preview and save .docx, .xlsx, .pptx, .pdf, or Markdown offline.',
          'Oui ! Touchez le trombone pour joindre des photos (avec Qwen4 Vision), PDF, Word, Excel, PowerPoint, CSV ou fichiers de code. Touchez Exporter sur une réponse pour prévisualiser et enregistrer en .docx, .xlsx, .pptx, .pdf ou Markdown hors-ligne.',
        ),
        keywords: const ['photo', 'image', 'pdf', 'docx', 'xlsx', 'pptx', 'vision', 'export'],
      ),
      TarkhFaqItem(
        id: 'connect_pc',
        category: lang.text('PC & Agents', 'PC & Agents'),
        question: lang.text(
          'How do I use my phone AI from my PC, Mac, or OpenCode?',
          'Comment utiliser l’IA de mon téléphone depuis mon PC, Mac ou OpenCode ?',
        ),
        answer: lang.text(
          'Plug your phone in with USB-C, tap Connect PC (USB-C) in Tarkh, and scan the QR code shown by Tarkh Desktop or tarkh-bridge. No manual token copy-paste is needed, and every request stays local on your desk.',
          'Branchez le téléphone en USB-C, touchez Connecter un PC (USB-C) dans Tarkh et scannez le QR code affiché par Tarkh Desktop ou tarkh-bridge. Aucun copier-coller de jeton requis, tout reste local.',
        ),
        keywords: const ['pc', 'mac', 'usb', 'qr', 'desktop', 'opencode', 'api'],
      ),
      TarkhFaqItem(
        id: 'raspberry_tarkhos',
        category: lang.text('Raspberry Pi 5', 'Raspberry Pi 5'),
        question: lang.text(
          'Can I run Tarkh on a Raspberry Pi 5 or TarkhOS?',
          'Puis-je faire tourner Tarkh sur un Raspberry Pi 5 ou TarkhOS ?',
        ),
        answer: lang.text(
          'Yes! Tarkh runs natively on Raspberry Pi 5 (8 GB and 16 GB). For peak bare-metal speed without touching your Stock Raspberry Pi OS, install TarkhOS v0.2 (anti-brick tryboot multiboot) with guided setup and a 6-language AI console.',
          'Oui ! Tarkh tourne nativement sur Raspberry Pi 5 (8 Go et 16 Go). Pour un débit maximal sans jamais modifier votre Raspberry Pi OS classique, installez TarkhOS v0.2 (multiboot tryboot anti-brick) avec installateur guidé et console IA 6 langues.',
        ),
        keywords: const ['raspberry', 'pi 5', 'tarkhos', 'tryboot', 'linux', 'lan'],
      ),
      TarkhFaqItem(
        id: 'storage_cleanup',
        category: lang.text('Storage', 'Stockage'),
        question: lang.text(
          'How do I delete a model or free up phone memory?',
          'Comment supprimer un modèle ou libérer de la mémoire ?',
        ),
        answer: lang.text(
          'Open Models -> Installed to delete any unused model file cleanly, or tap Purge RAM right from the Diagnostic card above before loading a large 35B model on a 12 GB phone.',
          'Ouvrez Modèles -> Installés pour supprimer proprement un modèle inutilisé, ou utilisez le bouton Purger la RAM ci-dessus avant de charger un modèle 35B sur un téléphone 12 Go.',
        ),
        keywords: const ['delete', 'storage', 'space', 'ram', 'purge', 'supprimer', 'espace'],
      ),
      TarkhFaqItem(
        id: 'play_policy_ai',
        category: lang.text('Safety & License', 'Sécurité & Licence'),
        question: lang.text(
          'Where can I read the Privacy Policy or report an AI output issue?',
          'Où lire la politique de confidentialité ou signaler un problème ?',
        ),
        answer: lang.text(
          'Tarkh is open-source (by Ruben Torney, rubentorney.com) and collects zero personal data or chat logs. Use the Report a problem button below anytime to report bugs or unexpected AI responses.',
          'Tarkh est open-source (par Ruben Torney, rubentorney.com) et ne collecte aucune donnée personnelle ni historique de chat. Utilisez le bouton Signaler un problème ci-dessous pour remonter un bug ou une réponse inattendue.',
        ),
        keywords: const ['policy', 'privacy', 'report', 'bug', 'play', 'license', 'signaler'],
      ),
    ];
  }
}
