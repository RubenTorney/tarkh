import 'dart:convert';

import 'app_update_info.dart';

/// Immutable release entry displayed in the offline-first In-App Patch Log.
class ReleasePatchEntry {
  const ReleasePatchEntry({
    required this.version,
    required this.date,
    required this.title,
    this.titleFr,
    required this.highlights,
    this.highlightsFr,
    required this.releaseUrl,
    this.isFromNetwork = false,
  });

  final String version;
  final String date;
  final String title;
  final String? titleFr;
  final List<String> highlights;
  final List<String>? highlightsFr;
  final String releaseUrl;
  final bool isFromNetwork;

  /// Returns the localized release title (French when available, else English).
  String localizedTitle({required bool isFrench}) =>
      isFrench && titleFr != null && titleFr!.trim().isNotEmpty
          ? titleFr!
          : title;

  /// Returns localized highlight bullets (French when available, else English).
  List<String> localizedHighlights({required bool isFrench}) =>
      isFrench && highlightsFr != null && highlightsFr!.isNotEmpty
          ? highlightsFr!
          : highlights;

  /// Canonical display tag prefixed with `v` (e.g. `v2.4.0`).
  String get versionTag =>
      version.startsWith('v') || version.startsWith('V')
          ? 'v${version.substring(1)}'
          : 'v$version';

  /// Normalized semantic version without leading `v` or build metadata.
  String get normalizedVersion =>
      parseVersion(version)?.normalized ??
      version.trim().replaceFirst(RegExp(r'^[vV]'), '');

  /// Returns `true` when this entry matches [installedVersion] by SemVer core.
  bool isSameVersionAs(String installedVersion) {
    final a = parseVersion(version);
    final b = parseVersion(installedVersion);
    if (a != null && b != null) return a.compareTo(b) == 0;
    final cleanInstalled = installedVersion
        .trim()
        .replaceFirst(RegExp(r'^[vV]'), '');
    return normalizedVersion.isNotEmpty && normalizedVersion == cleanInstalled;
  }

  /// Returns `true` when this release is strictly newer than [installedVersion].
  bool isNewerThan(String installedVersion) =>
      isNewerVersion(version, installedVersion);

  Map<String, Object?> toJson() => {
    'version': versionTag,
    'date': date,
    'title': title,
    'highlights': highlights,
    'releaseUrl': releaseUrl,
    'isFromNetwork': isFromNetwork,
  };

  static ReleasePatchEntry? fromCacheJson(Map<String, dynamic> json) {
    final rawVersion = (json['version'] as String?)?.trim() ?? '';
    final parsed = parseVersion(rawVersion);
    if (parsed == null) return null;
    final rawDate = (json['date'] as String?)?.trim() ?? '';
    final rawTitle = _sanitizePlainText((json['title'] as String?) ?? '');
    final rawUrl = (json['releaseUrl'] as String?)?.trim() ?? '';
    final safeUrl = isTrustedTarkhReleaseUrl(rawUrl)
        ? rawUrl
        : 'https://github.com/RubenTorney/tarkh/releases/tag/${parsed.displayTag}';
    final rawHighlights = json['highlights'];
    final cleanedHighlights = <String>[];
    if (rawHighlights is List) {
      for (final item in rawHighlights) {
        if (item is! String) continue;
        final cleaned = _sanitizePlainText(item);
        if (cleaned.isNotEmpty) cleanedHighlights.add(cleaned);
      }
    }
    return ReleasePatchEntry(
      version: parsed.displayTag,
      date: rawDate,
      title: rawTitle.isNotEmpty ? rawTitle : 'Tarkh ${parsed.displayTag}',
      highlights: List<String>.unmodifiable(cleanedHighlights),
      releaseUrl: safeUrl,
      isFromNetwork: json['isFromNetwork'] == true,
    );
  }
}

/// Curated offline-first release history covering Tarkh `v2.5.5` down to `v1.0.0`.
const List<ReleasePatchEntry> kBundledTarkhChangelog = <ReleasePatchEntry>[
  ReleasePatchEntry(
    version: 'v2.5.5',
    date: '2027-01-02',
    title:
        'Manual Download Source Selector (Auto / Hugging Face / hf-mirror / ModelScope) (#76)',
    titleFr:
        'Sélecteur manuel de source de téléchargement (Auto / Hugging Face / hf-mirror / ModelScope) (#76)',
    highlights: <String>[
      'Manual Download Source Selector (Issue #76): choose Auto, Hugging Face, hf-mirror, or ModelScope directly in Settings, Model Library, Onboarding, or download retry sheets across all 16 languages.',
      'Native Android Mirror Resolver & Failover: routes model weights, dynamic catalog sync, Whisper/Sherpa STT, Supertonic TTS, and Vision/Voice assets through the chosen source with ordered fallback, resumable HTTP Range downloads, and strict SHA-256 verification.',
      'Regression Protection: 13 Flutter widget/unit tests and 16 Android Kotlin tests covering source persistence, URL rewriting, mirror failover, and RTL UI layout.',
    ],
    highlightsFr: <String>[
      'Sélecteur manuel de source de téléchargement (Issue #76) : choisissez Auto, Hugging Face, hf-mirror ou ModelScope directement depuis les Réglages, la Bibliothèque de modèles, l\'Onboarding ou les fenêtres de relance dans les 16 langues.',
      'Résolveur de miroirs Android natif et bascule automatique : achemine les poids de modèles, la synchronisation du catalogue dynamique, Whisper/Sherpa STT, Supertonic TTS et les ressources Vision/Voix via la source choisie avec chaîne de repli ordonnée, reprise HTTP Range et vérification SHA-256 stricte.',
      'Protection anti-régression : 13 tests unitaires/widgets Flutter et 16 tests Kotlin Android couvrant la persistance de source, la réécriture d\'URL, le basculement miroir et la mise en page RTL.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.5.5',
  ),
  ReleasePatchEntry(
    version: 'v2.5.4',
    date: '2027-01-02',
    title:
        'Android Microphone Permission Collision Fix & SpeechRecognizer Error 9 Fallback (#73)',
    titleFr:
        'Correctif collision permission micro Android et bascule SpeechRecognizer erreur 9 (#73)',
    highlights: <String>[
      'Android Activity Request-Code Registry (Issue #73): resolves a collision where VOICE_PERM_REQUEST and BT_PERM_REQUEST both used request code 5202 in MainActivity, which caused Android microphone permission callbacks on Xiaomi HyperOS and Android 16 devices to be misrouted to the Bluetooth handler so tapping the mic button stayed silent.',
      'SpeechRecognizer Error 9 (ERROR_INSUFFICIENT_PERMISSIONS) Automatic Fallback: distinguishes denied runtime RECORD_AUDIO, OEM AppOps restrictions (OPSTR_RECORD_AUDIO), and OEM speech-service rejection (Error 9) by automatically cascading from on-device to system-default and explicit voice-recognition services instead of failing immediately.',
      '1-Tap App Settings Recovery & Permanent Anti-Regression Guards: surfaces an actionable Settings button in voice permission toasts, adds a 15-second stale-pending recovery guard, and locks in 50 Kotlin JUnit tests plus a static CI scan forbidding raw request-code integers outside AndroidRequestCodes.kt.',
    ],
    highlightsFr: <String>[
      'Registre unique des codes de requête Android (Issue #73) : corrige une collision où VOICE_PERM_REQUEST et BT_PERM_REQUEST utilisaient tous deux le code 5202 dans MainActivity, ce qui redirigeait la réponse de permission micro vers le gestionnaire Bluetooth sur Xiaomi HyperOS et Android 16.',
      'Bascule automatique SpeechRecognizer erreur 9 (ERROR_INSUFFICIENT_PERMISSIONS) : distingue un refus RECORD_AUDIO, une restriction OEM AppOps (OPSTR_RECORD_AUDIO) et un rejet du service vocal (erreur 9) en basculant automatiquement vers les services vocaux système et explicites disponibles.',
      'Accès Réglages en un clic et garde-fous anti-régression permanents : ajoute un bouton Réglages direct dans les alertes permission micro, une sécurité anti-blocage de 15 s et 50 tests unitaires Kotlin ainsi qu\'un contrôle statique CI interdisant tout code brut hors AndroidRequestCodes.kt.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.5.4',
  ),
  ReleasePatchEntry(
    version: 'v2.5.3',
    date: '2027-01-02',
    title:
        'Universal Multi-SoC Auto-Adaptation, ARM Mali & Exynos Vulkan Prefill Unlock & Hard Thinking Budget',
    titleFr:
        'Auto-adaptation matérielle multi-SoC, Préfill Vulkan ARM Mali et Exynos et Budget de réflexion dur',
    highlights: <String>[
      'Universal ARM64 CPU Microarchitecture Classifier (All-Big-Core & Big.LITTLE): parses /proc/cpuinfo CPU part IDs in both quanta_core and Android EngineProcess to unlock all 8 Big cores on MediaTek Dimensity 8400/9300/9400, Snapdragon 8 Elite (2+6), and Snapdragon 8s Gen 4 (previously capped at 2-4 threads), with zero-stall adaptive 7T prefill/ViT and 6T decode threading plus Fast Cool Eco on every flagship SoC.',
      'ARM Mali, Immortalis & Samsung Exynos Xclipse Hybrid Vulkan Prefill Unlock: fixes an offset-128 weight encoding bug in the mobile UMA canary and the non-saturating DP4A capability probe, adds explicit compute-to-host cache barriers for Mali sliced L2, and runs a live Plain8 + TVQ2-DP4A 0-ULP canary before enabling vendor-balanced Hybrid Vulkan Prefill (keeping safe CPU fallback on broken drivers).',
      'OEM-Aware RAM & QuantaExpertPool Auto-Tuning + 8K BinKV-Q4: accounts for Xiaomi HyperOS/MIUI, OPPO ColorOS/OnePlus OxygenOS, Samsung One UI, and AOSP lmkd reclaim behavior so 9 GiB models on 12 GB phones cleanly activate QuantaExpertPool at 15K context instead of thrashing UFS mmap, and enables adaptive BinKV-Q4 starting at 8K context.',
      'Hard Thinking Budget (Auto / 512 / 1K / 2K / 4K / 8K / Unlimited): enforces a clean </think> transition in quanta_core once reasoning hits the cap so models never burn 100% of max_tokens inside <think>, with Auto reserving at least 25% of max_tokens for the final answer.',
      'Community Diagnostics & Laptop PL2 Polish (#65, #71): raises Intel/AMD laptop Max-mode thermal ceiling to 96 C without false thread shedding during 15s PL2 turbo bursts, protects live multimodal KV caches from system-only /v1/kv/prewarm resets, and adds distinct [tarkh-minicpmo5] / [minicpmo5-vision] log tags.',
      'Live Mode Native-Vision Gating & Seamless Mid-Chat Model Switching: restricts Live Vision and Screen Share to native-vision models (Qwen4-35B and MiniCPM-o 5.5; non-native models keep Vision in Classic Chat only), automatically strips historical image_url frames when switching to a text-only model mid-chat, keeps position-0 Live system prompts invariant to prevent cache=0 re-prefills, and silences TTS on error banners.',
    ],
    highlightsFr: <String>[
      'Classifieur microarchitecture CPU ARM64 universel (All-Big-Core et Big.LITTLE) : lit les identifiants CPU part dans /proc/cpuinfo côté quanta_core et Android EngineProcess pour débloquer les 8 gros cœurs sur MediaTek Dimensity 8400/9300/9400, Snapdragon 8 Elite (2+6) et Snapdragon 8s Gen 4 (auparavant bridés à 2-4 threads), avec threading adaptatif 7T prefill/ViT et 6T decode sans blocage ainsi que le profil Éco rapide sur tous les flagships.',
      'Déblocage du préfill hybride Vulkan sur ARM Mali, Immortalis et Samsung Exynos Xclipse : corrige un bug d\'encodage offset-128 dans le canary UMA mobile et la sonde DP4A non saturante, ajoute les barrières mémoire explicites pour le cache L2 Mali et vérifie en direct Plain8 + TVQ2-DP4A avant d\'activer le préfill hybride Vulkan équilibré par GPU (repli CPU automatique si le pilote est défectueux).',
      'Adaptation RAM OEM QuantaExpertPool et BinKV-Q4 dès 8K : adapte le calcul de marge RAM aux politiques lmkd de Xiaomi HyperOS/MIUI, OPPO ColorOS/OnePlus, Samsung One UI et AOSP pour activer proprement QuantaExpertPool sur les modèles 9 Gio dès 15K de contexte, et active BinKV-Q4 adaptatif dès 8K.',
      'Budget de réflexion dur (Auto / 512 / 1K / 2K / 4K / 8K / Illimité) : force une fermeture propre </think> dans quanta_core dès que le plafond est atteint afin qu\'un modèle ne consomme jamais tout max_tokens en réflexion (Auto réserve au moins 25 % pour la réponse finale).',
      'Polissage PC portable et diagnostics communautaires (#65, #71) : relève le seuil thermique PC portable en mode Max à 96 C sans retrait de cœurs durant les pics PL2 Intel/AMD, protège le cache KV multimodal contre un /v1/kv/prewarm système seul et affiche des tags distincts [tarkh-minicpmo5] / [minicpmo5-vision].',
      'Mode Live réservé aux modèles vision natifs et bascule de modèle fluide : limite la Vision Live et le partage d\'écran aux modèles vision natifs (Qwen4-35B et MiniCPM-o 5.5, les autres modèles gardent la vision dans le chat classique), retire automatiquement les images historiques image_url lors d\'un passage vers un modèle texte en cours de discussion, garde le prompt système Live invariant contre les resets cache=0 et évite toute lecture vocale des erreurs.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.5.3',
  ),
  ReleasePatchEntry(
    version: 'v2.5.2',
    date: '2027-01-01',
    title:
        'Android Live Screen Share, Screen-to-Web Search, Calibrated Barge-In, Native Windows quanta_core & Issue #65 Fixes',
    titleFr:
        'Partage d\'écran Live Android, Recherche Web depuis l\'écran, Barge-In calibré, quanta_core Windows natif et Correctifs #65',
    highlights: <String>[
      'Android Live Screen Share & Floating Overlay: share your Android screen live into voice conversations with a compact draggable subtitle pill, 1-tap return to Tarkh, automatic screen-change ViT pre-encoding, HD OCR escalation, and 100% KV/ViT cache preservation across Voice <-> Screen Share toggles.',
      'Voice Screen-to-Web Search & Live Clickable Sources: ask Tarkh to search the web about anything on your screen or camera with KV-prefix-preserving visual query extraction and live clickable source pills in Voice, Video, and the floating Screen Share overlay.',
      'Self-Calibrating Loudspeaker Barge-In & Echo Guard: live speaker-to-mic acoustic calibration, 350 ms zero-CPU spike rejection, question-safe echo filtering, and clean pivot/correction handoffs so you can interrupt and steer responses naturally without stuck mics.',
      'Issue #65 & #62 Community Fixes: 0-ULP DeltaNet checkpoint rollback when cancelling background photo prewarm (eliminating multi-turn cache=0 wipes), invariant position-0 system prompts, in-place Continue after <think> truncation with reasoning_content, Repeat/Presence penalty sliders with automatic Qwen4 anti-loop defaults, and a new Test Report issue template.',
      'Native Windows x86_64 quanta_core Engine: added zero-dependency Win32 compatibility layer (win_compat.hpp), native Windows C++20 build & unit-test CI, and automatic quanta_core-windows-x86_64.exe discovery in Tarkh Desktop.',
    ],
    highlightsFr: <String>[
      'Partage d\'écran Live Android et surcouche flottante : partagez votre écran en direct dans les discussions vocales avec bandeau sous-titres déplaçable, retour 1-tap dans Tarkh, pré-encodage ViT automatique des changements d\'écran, escalade OCR HD et conservation 100 % du cache KV/ViT entre Voix et Partage d\'écran.',
      'Recherche Web depuis l\'écran et sources cliquables en direct : demandez à la voix une recherche web sur ce qui apparaît à l\'écran ou à la caméra sans casser le cache KV, avec boutons de sources cliquables en Voix, Vidéo et surcouche flottante.',
      'Barge-In haut-parleur auto-calibré et filtre d\'écho : calibration acoustique en direct, rejet 0-CPU en 350 ms des pics haut-parleur, filtrage d\'écho préservant les questions utilisateur et pivots vocaux propres sans blocage micro.',
      'Correctifs communautaires (#65 et #62) : rollback DeltaNet 0-ULP lors de l\'annulation d\'un prewarm photo (fin des resets cache=0 multi-tours), system prompt invariant en position 0, reprise Continue en place après troncature <think> via reasoning_content, sliders Repeat/Presence penalty avec mode Auto anti-boucle sur Qwen4 et nouveau template Test Report.',
      'Moteur natif Windows x86_64 quanta_core : couche Win32 sans dépendance (win_compat.hpp), build et tests unitaires C++20 natifs Windows en CI et détection automatique de quanta_core-windows-x86_64.exe dans Tarkh Desktop.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.5.2',
  ),
  ReleasePatchEntry(
    version: 'v2.5.1',
    date: '2027-01-01',
    title:
        'MiniCPM-o 5.5 HQ v2-L & v2-XL, Android SIGSEGV (139) Fixes & Steady Multi-Thread Stability',
    titleFr:
        'MiniCPM-o 5.5 HQ v2-L & v2-XL, Correctifs Android SIGSEGV (139) et Stabilité Multi-Threads',
    highlights: <String>[
      'Fixed Android SIGSEGV (139) on MiniCPM-o 5.5 and Qwen4-35B (Issues #65, #66): added full K4V4 key serialization/deserialization and kKvFlagK4V4 header validation in direct-RAM .kvcache save and cold restore (0-ULP verified).',
      'Fixed Android SIGSEGV (139) on long-context MiniCPM5-15B and HyperOS/Qualcomm dynamic thread transitions (Issue #67): replaced split ThreadPool generation atomics with a single 64-bit atomic job descriptor (disarmed before return), reset core_ctl windows on burst start to prevent false 5->3 thread drops, and re-pinned thread 0 to the prime core.',
      'Strict GPU Limit = 0% Bypass & Accurate Crash Diagnostics (Issue #66): GPU limit 0% (QUANTA_GPU_CAP_PCT=0 / TARKH_NO_VK=1) now skips Vulkan completely on all 4 engines, runtime crash dialogs inspect post-startup logs only, and an async-signal-safe [tarkh-crash] handler prints exact fault addresses and PCs.',
      'MiniCPM-o 5.5 HQ v2-L (13.93 GiB, 80.17% Tier-2, p=0.74 vs Q8_0) & v2-XL (22.66 GiB, 97.87% Top-1, 100% Vision OCR): added to the Ed25519-signed catalog across Mobile and Desktop, preserving full K=8 routing on HQ tiers plus DSpark Pareto k=3 / pmin=0.55 defaults across CLI and --bench-report.',
      'iOS & Cross-Platform Alignment: fixes Swift AVCaptureOutput camera connection label on iOS and aligns C-ABI / Desktop / Raspberry Pi 5 / Linux release binaries to v2.5.1.',
    ],
    highlightsFr: <String>[
      'Correctif Android SIGSEGV (139) sur MiniCPM-o 5.5 et Qwen4-35B (Issues #65, #66) : prise en charge complète K4V4 (kv.k4 et flag kKvFlagK4V4) dans la sauvegarde et la restauration disque .kvcache en RAM directe (vérifié 0-ULP).',
      'Correctif Android SIGSEGV (139) sur MiniCPM5-15B long contexte et transitions dynamiques HyperOS/Qualcomm (Issue #67) : remplacement des atomiques séparés du ThreadPool par un unique descripteur atomique 64 bits désarmé avant retour, remise à zéro de la fenêtre core_ctl pour éviter les faux bridages 5->3 threads et ré-épinglage immédiat du thread 0 sur cœur Prime.',
      'Respect strict du plafond GPU 0 % et diagnostics de crash précis (Issue #66) : GPU 0 % (QUANTA_GPU_CAP_PCT=0 / TARKH_NO_VK=1) court-circuite complètement Vulkan sur les 4 moteurs, les erreurs runtime filtrent les logs post-démarrage et un handler [tarkh-crash] signale adresse et PC exacts.',
      'MiniCPM-o 5.5 HQ v2-L (13,93 Gio, 80,17 % Tier-2, p=0,74 vs Q8_0) et v2-XL (22,66 Gio, 97,87 % Top-1, 100 % Vision OCR) : ajoutés au catalogue signé Ed25519 (Mobile et Desktop) avec routage complet K=8 préservé sur les tiers HQ et DSpark Pareto k=3 / pmin=0,55 aligné sur CLI et --bench-report.',
      'Alignement iOS et multi-plateformes : correctif caméra Swift iOS et alignement des binaires C-ABI, Desktop, Raspberry Pi 5 et Linux en v2.5.1.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.5.1',
  ),
  ReleasePatchEntry(
    version: 'v2.5.0',
    date: '2026-12-31',
    title:
        'MiniCPM-o 5.5 Live Vision & Voice, Tarkh Dot Mascot, Supertonic 3 & Whisper STT',
    titleFr:
        'MiniCPM-o 5.5 Vision Live & Voix, Mascotte Tarkh Dot, Supertonic 3 & Whisper STT',
    highlights: <String>[
      'MiniCPM-o 5.5 (7.59 GiB v2-S + Q8_0-Pad32 Vision + Official DSpark-Q4 k=3): zero-loss flagship (p=1.000 Tier-2 parity at k=6) with native omni control token KV masking (100% Turn-2+ KV cache hits), 629 ms Live Video TTFT (25.4 t/s), 223 ms live ViT, 271 ms Barge-In, 238 ms Voice TTFT, and 4/4 exact HD-OCR on Galaxy S24 Ultra.',
      'Instant Photo Prewarm & 4Q-Tiled Flash-ViT: preemptible background open-media KV prewarm cuts photo TTFT up to 6.7x while you type or speak, paired with 4-Query Tiled INT8+FP16 Flash-ViT MHA and B=128 L2/L3 cache-tiled ViT GEMM (2.05x faster HD Vision on ARM64 Pi 5).',
      'Tarkh Dot Live Voice Mascot, Seamless Live Camera <-> Voice & Inline Media Feed: redesigned ceramic/obsidian Tarkh Dot companion, 1-tap return from Live Camera to Live Voice without cutting the call (< Voice pill, camera-off dock button, or Android Back while keeping warm vision cache), inline sent-photo & live-frame thumbnails with zoom in Live Voice, 10 offline Supertonic 3 Studio Voices (44.1 kHz, tighter 30-char Chunk #0 for -34% synth latency), and 16-language offline Whisper STT with fixed dictation listener handoff.',
      'Opt-In Uncensored Live TSTEER01 Toggle (OFF by default): reversible .steer sidecars (81-163 KiB, strictly unchecked by default on launch) across supported MoE models.',
      'Cross-Device Hardware Resilience & Memory Fixes: automatic Bluetooth SPP reconnect after sleep, Android Thermal API fallback + live device temperature readout, MediaTek/Mali big.LITTLE safeguards, dirty-RAM expert eviction fix on short turns, and MiniCPM5 exact FP16 / MFlashKV-Q8 KV protection.',
    ],
    highlightsFr: <String>[
      'MiniCPM-o 5.5 (7,59 Gio v2-S + Vision Q8_0-Pad32 + DSpark-Q4 k=3 officiel) : flagship sans perte (parité Tier-2 p=1,000 à k=6) avec masquage natif des tokens omni (100 % hits cache KV dès le tour 2), 629 ms TTFT Vidéo Live (25,4 t/s), 223 ms ViT, 271 ms Barge-In, 238 ms Voix et 4/4 HD-OCR exact sur Galaxy S24 Ultra.',
      'Préchauffage Photo Instantané et Flash-ViT 4Q : pré-encodage et pré-remplissage KV préemptible en arrière-plan pendant que vous écrivez ou parlez (jusqu\'à 6,7x plus rapide au premier token), combiné à Flash-ViT MHA 4Q INT8+FP16 et au tuilage cache B=128 (2,05x plus rapide en Vision HD sur ARM64 Pi 5).',
      'Mascotte Tarkh Dot, Transition Caméra Live <-> Voix sans coupure et Médias en direct : nouvelle mascotte Tarkh Dot, retour instantané de la Caméra Live vers le vocal sans couper l\'appel (pilule < Voix, caméra barrée ou Retour Android en gardant le cache vision chaud), miniatures des photos et captures en direct dans la conversation live (clic pour zoomer), 10 voix neurales Supertonic 3 (44,1 kHz, -34 % latence premier bloc) et dictée Whisper 16 langues hors ligne avec correctif micro chat.',
      'Toggle TSTEER01 en direct (OFF par défaut) : sidecars .steer réversibles (81 à 163 Kio, strictement désactivés par défaut au démarrage) sur les modèles MoE compatibles.',
      'Résilience matérielle Android et correctifs mémoire : reconnexion Bluetooth SPP automatique après veille, fallback Android Thermal API + température en direct, détection sécurisée MediaTek/Mali, suppression des évictions flash sur tours courts et correctif MiniCPM5 FP16 / MFlashKV-Q8.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.5.0',
  ),
  ReleasePatchEntry(
    version: 'v2.4.3',
    date: '2026-12-27',
    title:
        'K4V4 + Adaptive BinKV-Q4, RAM-Aware MFlashKV v3.2, Beginner Onboarding & Google Play Ready',
    titleFr:
        'K4V4 + BinKV-Q4 Adaptatif, MFlashKV v3.2 Auto-RAM, Onboarding Néophyte et Prêt Google Play',
    highlights: <String>[
      'Zero-Opt-In Native K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic: cuts KV RAM by -28.1% to -28.3% (50.6 MiB on Qwen4-35B, 71.8 MiB on MiniCPM5-15B) with 3/3 exact needle recall and 100% SHA-256 bit-exact outputs across Galaxy S24 Ultra and Raspberry Pi 5.',
      'RAM-Aware Zero-Write SSD Hot-Pool Auto-Sizing: stays strictly lean (~60-112 MiB) on 6-12 GB phones and 8 GB Pi 5 to protect Android kswapd / iOS Jetsam, while automatically scaling lazy RAM hot pools up to 512 MiB (16 GB Pi 5 / Mac: >64K Qwen4 & >32K MiniCPM5 with 0 bytes written to SSD) and 1024 MiB on 24+ GB desktops (>128K zero-write).',
      'ARM64 4D-VQ & Full AVX2 Kernels + PowerGovernor Mode 8: 0-ULP ARM64 4D-VQ L1-Deq B>=4, AVX2 vectorized DeltaNet/FlashAttn, Stock Pi 5 auto-cooling, and automatic TarkhOS v0.2 tarkhos-thermd coordination.',
      'Beginner Onboarding, 16-Language Help/FAQ & UI Polish: 3-step guided welcome wizard, searchable ? Help & FAQ across all 16 locales on Mobile and Desktop, fixed Markdown ordered lists (1, 2, 3, 4 instead of 1, 1, 1, 1), and strict LTR code blocks inside Arabic RTL chats.',
      'Google Play Store Readiness: dedicated play vs github Android product flavors (stripping self-install and battery exemption permissions on Google Play), full 16 KiB ELF page alignment (0x4000) on all native libraries, and published Privacy Policy.',
    ],
    highlightsFr: <String>[
      'K4V4 natif + BinKV-Q4 adaptatif + MFlashKV-Edge v3.2 Elastic par défaut : réduit la RAM KV de -28,1% à -28,3% (50,6 Mio sur Qwen4-35B, 71,8 Mio sur MiniCPM5-15B) avec rappel exact 3/3 et sorties SHA-256 bit-exactes sur Galaxy S24 Ultra et Raspberry Pi 5.',
      'Auto-dimensionnement RAM zéro écriture SSD : reste strictement sobre (~60-112 Mio) sur téléphones 6-12 Go et Pi 5 8 Go (protection Android kswapd / iOS Jetsam), et adapte automatiquement le pool RAM paresseux jusqu\'à 512 Mio sur Pi 5 / Mac 16 Go (>64K Qwen4 et >32K MiniCPM5 sans écrire un octet sur SSD) et 1024 Mio sur PC 24+ Go (>128K zéro écriture).',
      'Kernels ARM64 4D-VQ et AVX2 + PowerGovernor Mode 8 : ARM64 4D-VQ 0-ULP, AVX2 vectorisé, auto-refroidissement Pi 5 Stock OS et coordination automatique avec tarkhos-thermd sous TarkhOS v0.2.',
      'Onboarding néophyte, Aide/FAQ 16 langues et correctifs UI : guide de démarrage en 3 étapes, aide ? avec recherche dans les 16 langues (Mobile et Desktop), listes Markdown numérotées 1, 2, 3, 4 corrigées et blocs de code strictement LTR en arabe RTL.',
      'Prêt pour Google Play Store : flavours Android play et github dédiés, alignement ELF 16 Kio (0x4000) vérifié sur toutes les bibliothèques natives et politique de confidentialité publiée.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.4.3',
  ),
  ReleasePatchEntry(
    version: 'v2.4.2',
    date: '2026-12-26',
    title:
        'MiniCPM5 FP16+BinKV Fix, OpenAI Stop Sequences & Universal Prefill Cancel',
    titleFr:
        'Correctif MiniCPM5 FP16+BinKV, Séquences Stop OpenAI et Annulation Préfill Universelle',
    highlights: <String>[
      'MiniCPM5-15B FP16 KV + BinKV Long-Context Fix (PR #51): removes a duplicate finalize_attn_head_gate() call in the FP16 GQA-4 BinKV path that corrupted prompts past 544 tokens on 16+ GB Linux, Raspberry Pi 5, macOS, and Desktop defaults (verified exact needle recall through 9.7K + 227x Turn-2 KV hit and new Gate 11 unit test).',
      'Full OpenAI Stop Sequence Support (PR #51): adds stream-safe StopSequenceMatcher (string or array of up to 16 stops, 0-byte holdback for 1-byte stops, UTF-8 boundary-safe holdback for multi-byte stops, clean EOF flush, and exact finish_reason="stop") across /v1/chat/completions (SSE + non-stream) and /completion.',
      'Layer-Level Prefill Cancel on Qwen4 & Inkling-2 + Explicit --kv-sparse-k 0 (PR #51): ports layer-boundary TCP FIN abort with clean DeltaNet / ShortConv-SWA state reset (Qwen4 recovery 12.79s -> 0.90-1.44s on Pi 5, Inkling-2 2.36s) and ensures explicit --kv-sparse-k 0 is no longer overridden by auto-BinKV at >=16K.',
    ],
    highlightsFr: <String>[
      'Correctif long-contexte MiniCPM5-15B FP16 KV + BinKV (PR #51) : supprime un double appel à finalize_attn_head_gate() dans le chemin FP16 GQA-4 BinKV qui corrompait les prompts au-delà de 544 tokens par défaut sur Linux 16+ Go, Raspberry Pi 5, macOS et Desktop (rappel exact vérifié jusqu\'à 9,7K + hit KV Tour 2 227x et nouveau Gate 11).',
      'Support complet des séquences stop OpenAI (PR #51) : ajoute StopSequenceMatcher streaming-safe (chaîne ou tableau jusqu\'à 16 séquences, rétention 0 octet sur 1 octet, découpe UTF-8 propre, flush EOF sans perte et finish_reason="stop" exact) sur /v1/chat/completions (SSE + non-stream) et /completion.',
      'Annulation préfill couche par couche sur Qwen4 et Inkling-2 + respect de --kv-sparse-k 0 (PR #51) : porte l\'annulation TCP FIN avec réinitialisation propre des états DeltaNet / ShortConv-SWA (reprise Qwen4 12,79s -> 0,90-1,44s sur Pi 5, Inkling-2 2,36s) et garantit que --kv-sparse-k 0 reste dense à >=16K.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.4.2',
  ),
  ReleasePatchEntry(
    version: 'v2.4.1',
    date: '2026-12-24',
    title:
        'Lossless T>0 SpecInfer-Tree, Android Core-Ctl & Auto-Thread Boost, DSH 20K Cancel/KV & In-App Logs',
    titleFr:
        'SpecInfer-Tree T>0 sans perte, Boost Android Core-Ctl & Threads Auto, Annulation/KV DSH 20K et Journaux In-App',
    highlights: <String>[
      'Lossless T>0 SpecInfer-Tree, NEON Sampler & Android Scheduler Fix (PR #47, thanks @dpthinker-ai): adds live scaling_max_freq pinning, SELinux-proof sched_getcpu() core_ctl pause detection, throttled sched_yield(), ADPF 1 ms target, 11x faster NEON logit scan, and lossless T>0 multi-branch SpecInfer-Tree (+25.7% Qwen4 T=0.6 decode on Galaxy S24 Ultra, 19.15 -> 24.07 tok/s, +9.8 pts acceptance; +22.8% mean_len on SM8750).',
      'Android Auto(0) Decode Threads & Opt-In Vulkan GPU Decode Toggle (PR #46, thanks @dpthinker-ai): restores true Auto (0) decode thread detection and adds an Expert Mode toggle for experimental --vk-decode with automatic CPU fallback.',
      'Long-Context DSH / pi-ai Prefill Cancel, Dead-Retry Eviction & Sink-Ring DSpark KV (PR #48, thanks @hiandy168): layer-level MiniCPM5 prefill abort (56x faster post-disconnect recovery on S24 Ultra, 6.7x-10x on Pi 5), <=100 ms queued TCP FIN retry eviction, MiniCPM5 persistent system+tools & partial-abort .kvcache (209x faster Turn 3 disk hit), and sink-preserving 16+1,024 DSpark KV ring (5.1 MiB fixed vs 160-640 MiB, 3.0x faster draft, +25.8% to +46.8% long-context decode).',
      'Android In-App Engine Logs & Community Thanks (PR #48, #36, #14): adds Settings -> Engine Logs (500-line live --log-progress viewer with automatic API-key redaction and 1-click Copy Logs) plus automatic log attachment in Report a Bug. Big thanks to @dpthinker-ai, @hiandy168, and @gomszab!',
    ],
    highlightsFr: <String>[
      'SpecInfer-Tree T>0 sans perte, sampler NEON et ordonnanceur Android (PR #47, merci @dpthinker-ai) : pinning sur scaling_max_freq live, détecteur core_ctl via sched_getcpu(), yield tempéré, cible ADPF 1 ms, scan NEON 11x plus rapide et arbre SpecInfer-Tree T>0 sans perte (+25,7 % décode Qwen4 à T=0,6 sur Galaxy S24 Ultra, 19,15 -> 24,07 tok/s, +9,8 pts d\'acceptation ; +22,8 % mean_len sur SM8750).',
      'Threads Auto(0) Android et option Vulkan GPU Decode (PR #46, merci @dpthinker-ai) : rétablit le mode Auto (0) pour les threads de décodage et ajoute l\'option experte --vk-decode avec repli CPU automatique.',
      'Annulation préfill DSH / pi-ai, éviction des retries morts et anneau KV DSpark à sinks (PR #48, merci @hiandy168) : annulation couche par couche sur MiniCPM5 (reprise 56x plus rapide sur S24 Ultra, 6,7x-10x sur Pi 5), éviction TCP FIN en file en <=100 ms, checkpoint disque .kvcache système+outils et partiel (Tour 3 209x plus rapide), et anneau KV DSpark 16+1 024 (5,1 Mio fixes au lieu de 160-640 Mio, draft 3,0x plus rapide, +25,8 % à +46,8 % en décode long contexte).',
      'Journaux moteur in-app sur Android et remerciements communauté (PR #48, #36, #14) : ajoute Paramètres -> Engine Logs (visionneuse 500 lignes --log-progress avec masquage automatique de clé API et copie en 1 clic) et pièce jointe automatique dans Signaler un bug. Un grand merci à @dpthinker-ai, @hiandy168 et @gomszab !',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1',
  ),
  ReleasePatchEntry(
    version: 'v2.4.0',
    date: '2026-12-23',
    title:
        'Tarkh-Spec v4, Prexon v9 & DSpark-Q4 Drafters, Fast Cool Eco & Strict OpenAI SSE',
    titleFr:
        'Tarkh-Spec v4, Drafters Prexon v9 & DSpark-Q4, Mode Éco Rapide et SSE OpenAI Strict',
    highlights: <String>[
      'Tarkh-Spec v4 Engine & New Record Drafters: Qwen4-35B Prexon v9 + TarkhSel Q4 drop-in drafter (+6.6% tok/s & +10.0% acceptance on Galaxy S24 Ultra, 15.6-15.9 tok/s / +17.3% 5-domain sweep on Raspberry Pi 5); MiniCPM5-15B DSpark-Q4 Hot-16K (DSPK0001, 262 MiB, 41.2 tok/s EN mean on S24 Ultra, 22.5 tok/s EN code on Pi 5, automatic SpecGuard); MoE-CaDDTree, SMMLA cost model, SAM B<=24, and Inkling-2 +16.1% math speedup on Pi 5 (LoopSpec-v2 opt-in).',
      'Fast Cool Eco Mode (4T A720): pins Eco mode to non-prime big cores on 8-core mobile SoCs without heavy sleep throttling (30.8-35.2 tok/s on MiniCPM5 and 28.0-31.0 tok/s on Qwen4 at +0.0 C delta on S24 Ultra).',
      'Strict DSH / pi-ai OpenAI SSE & Tool-Calling Compatibility + PC/Pi LAN Mode (#36, PR #40): unified chatcmpl-* chunk IDs, opening delta.role, stream_options.include_usage, live tool_calls streaming, plus optional --lan / Bearer token gateway on Desktop & Raspberry Pi.',
      'Community Polish (#14, #41, PR #44): --bench-report waits for expert preload, Inkling-2 CLI <|im_end|> stop-token, 1,000-line Desktop log ring, and dynamic version in bug report titles.',
    ],
    highlightsFr: <String>[
      'Moteur Tarkh-Spec v4 et nouveaux drafters records : Qwen4-35B Prexon v9 + TarkhSel Q4 (+6,6 % tok/s et +10,0 % d\'acceptation sur Galaxy S24 Ultra, 15,6-15,9 tok/s / +17,3 % sur 5 domaines sur Raspberry Pi 5) ; MiniCPM5-15B DSpark-Q4 Hot-16K (DSPK0001, 262 Mio, moyenne EN 41,2 tok/s sur S24 Ultra, 22,5 tok/s code EN sur Pi 5, SpecGuard automatique) ; MoE-CaDDTree, modèle de coût SMMLA, SAM B<=24 et +16,1 % en maths pour Inkling-2 sur Pi 5 (LoopSpec-v2 optionnel).',
      'Mode Éco Rapide et Froid (4T A720) : épingle le mode Éco sur les grands cœurs non-prime des SoC mobiles 8 cœurs sans bridage veille lourd (30,8-35,2 tok/s sur MiniCPM5 et 28,0-31,0 tok/s sur Qwen4 à +0,0 C sur S24 Ultra).',
      'Compatibilité SSE OpenAI et Tool-Calling DSH / pi-ai stricte + Mode LAN PC/Pi (#36, PR #40) : IDs chatcmpl-* unifiés, delta.role initial, stream_options.include_usage, streaming tool_calls en direct et passerelle --lan / jeton Bearer optionnelle sur Desktop et Raspberry Pi.',
      'Améliorations communautaires (#14, #41, PR #44) : attente du préchargement des experts dans --bench-report, jeton d\'arrêt <|im_end|> pour Inkling-2 CLI, journal Desktop étendu à 1 000 lignes et version dynamique dans les titres de rapports de bug.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.4.0',
  ),
  ReleasePatchEntry(
    version: 'v2.3.0',
    date: '2026-12-21',
    title:
        'Optional Wi-Fi/LAN API, In-App Update Checker, Patch Log & Desktop Telemetry',
    highlights: <String>[
      'Optional Wi-Fi / LAN OpenAI-compatible mobile API (off by default on 127.0.0.1, 0.0.0.0 bind, live IPv4, mandatory SHA-256 Bearer auth, optional IP/CIDR allowlist, #36 / #37).',
      'In-app Update Checker on Mobile & Desktop with direct GitHub Releases check, SHA256SUMS.txt APK verification, and 1-tap Android install (#38).',
      'In-app Release History / Patch Log (offline-first + live GitHub Releases refresh).',
      'Desktop UX & CLI telemetry: live console tok/s progress (--log-progress), auto post-download benchmarks, local benchmarks/ logs folder, and per-model avg tok/s badges (#14 / #38).',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.3.0',
  ),
  ReleasePatchEntry(
    version: 'v2.2.2',
    date: '2026-12-18',
    title: 'VPN Fake-IP & TUN Proxy Download Fix (#32)',
    highlights: <String>[
      'Android & Desktop model downloads work cleanly behind VPN / TUN Fake-IP DNS pools while preserving SSRF and private-IP security.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.2.2',
  ),
  ReleasePatchEntry(
    version: 'v2.2.1',
    date: '2026-12-17',
    title:
        'MiniCPM5 3.75x Boost, Document Studio, In-App Browser & Laptop Thermal Guard',
    highlights: <String>[
      'MFlashKV-Edge priority fix and Hybrid Adreno 750 Vulkan prefill for MiniCPM5.',
      'Native Document Studio (.docx, .xlsx, .pptx, .pdf) and clickable monochrome In-App Browser.',
      'Strict 16-language lock, continuous voice dictation, and zero-root laptop thermal guard.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.2.1',
  ),
  ReleasePatchEntry(
    version: 'v2.2.0',
    date: '2026-12-16',
    title: 'Tarkh-Spec v3.2 Lossless Engine, MFlashKV-Edge v3 & DFlash-2 v2.5',
    highlights: <String>[
      'Cross-model L1-Deq 4x4 SDOT / 4x8 SMMLA kernels with pure-NEON Radix-4 FWHT.',
      'MFlashKV-Edge v3 ultra-long context and on-policy DFlash-2 v2.5 speculative drafting.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.2.0',
  ),
  ReleasePatchEntry(
    version: 'v2.1.4',
    date: '2026-12-15',
    title:
        'Lossless Pi 5 SDOT Boost, Stable S24 Ultra Live Speed & Dedicated API Hub',
    highlights: <String>[
      'Lossless Raspberry Pi 5 SDOT speedups and sustained S24 Ultra stability.',
      'Dedicated API Hub tab for local mobile inference integration.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.1.4',
  ),
  ReleasePatchEntry(
    version: 'v2.1.3',
    date: '2026-12-14',
    title: '20x Faster Pi Agent, Zero-Copy QR Pairing & Hardware Doctor',
    highlights: <String>[
      '--doctor hardware diagnostics and zero-copy QR pairing.',
      'Omarchy/Hyprland Share Benchmark fix and laptop thermal refinements.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.1.3',
  ),
  ReleasePatchEntry(
    version: 'v2.1.2',
    date: '2026-12-14',
    title: 'Signed Dynamic Catalog & Turnkey Bundles',
    highlights: <String>[
      'Ed25519 signed dynamic model catalog and turnkey 1-click model bundles.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.1.2',
  ),
  ReleasePatchEntry(
    version: 'v2.1.1',
    date: '2026-12-14',
    title: 'Qwen4-35B v2.1 Gallery Bundles & Android Diagnostics',
    highlights: <String>[
      'Updated Qwen4-35B DFlash-2 v2.1 gallery bundles and Android diagnostic cockpit.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.1.1',
  ),
  ReleasePatchEntry(
    version: 'v2.1.0',
    date: '2026-12-14',
    title: '2x Mobile Multi-Context Speedup & Direct iOS/macOS/Pi 5 Releases',
    highlights: <String>[
      'Unified engine speedups across contexts and direct Apple Silicon / Raspberry Pi 5 release deliverables.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.1.0',
  ),
  ReleasePatchEntry(
    version: 'v2.0.1',
    date: '2026-12-13',
    title: 'Laptop & No-dGPU Patch',
    highlights: <String>[
      'Auto physical-core SMT deduplication and x86 laptop thermal thresholds.',
      'Automatic drafter discovery and 1-click Auto-Tune.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.0.1',
  ),
  ReleasePatchEntry(
    version: 'v2.0.0',
    date: '2026-12-13',
    title: 'Native .tarkh Format, 256K MFlashKV-Edge v2 & Tarkh Desktop',
    highlights: <String>[
      'Native TARKH001 container and 1-click model bundles.',
      '256K mobile context with MFlashKV-Edge v2 and Tarkh Desktop companion app.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v2.0.0',
  ),
  ReleasePatchEntry(
    version: 'v1.3.1',
    date: '2026-12-10',
    title: '16 Languages & 19.68 MB Compact APK',
    highlights: <String>[
      'Full 16-language localization and lossless Zopfli APK compression.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v1.3.1',
  ),
  ReleasePatchEntry(
    version: 'v1.3.0',
    date: '2026-12-09',
    title: 'Raspberry Pi 5 v6.3, USB-C Web Gallery, Rust Desktop & Qwen4 Vision',
    highlights: <String>[
      'Zero-dependency Rust Desktop app, USB-C Web Gallery, Qwen4 Vision, and Pi 5 engine.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v1.3.0',
  ),
  ReleasePatchEntry(
    version: 'v1.2.0',
    date: '2026-12-07',
    title: '3 Native Mobile Engines, RAM Priority Mode & Swiss-Monochrome UI',
    highlights: <String>[
      'Native quanta_core engines for Qwen4-35B, MiniCPM5-15B, and Inkling-2-Mini.',
      'RAM Priority locking and Swiss-Monochrome design system.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v1.2.0',
  ),
  ReleasePatchEntry(
    version: 'v1.1.0',
    date: '2026-12-06',
    title: 'Wave 9 Qwen4-35B-A3B Mobile Engine',
    highlights: <String>[
      'Pre-packed Q4PACK4R weights, ARM64 i8mm DFlash-2 drafter, and 0.06s cold boot.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v1.1.0',
  ),
  ReleasePatchEntry(
    version: 'v1.0.0',
    date: '2026-12-01',
    title: 'On-Device Mobile AI & USB-C Compute Engine',
    highlights: <String>[
      'Initial offline mobile AI release with 1-tap USB-C Compute Server for OpenCode, Claude Code, and VS Code.',
    ],
    releaseUrl: 'https://github.com/RubenTorney/tarkh/releases/tag/v1.0.0',
  ),
];

/// Parses the JSON array from `GET /repos/RubenTorney/tarkh/releases` into clean
/// [ReleasePatchEntry] items (stripping markdown images, HTML, tables, and
/// em-dashes) ordered newest-first by SemVer.
List<ReleasePatchEntry> parseGitHubReleasesListJson(String jsonBody) {
  final Object? decoded;
  try {
    decoded = jsonDecode(jsonBody);
  } catch (_) {
    return const <ReleasePatchEntry>[];
  }
  if (decoded is! List) return const <ReleasePatchEntry>[];

  final parsedEntries = <ReleasePatchEntry>[];
  final seenVersions = <String>{};

  for (final rawItem in decoded) {
    if (rawItem is! Map) continue;
    if (rawItem['draft'] == true || rawItem['prerelease'] == true) continue;

    final rawTag = (rawItem['tag_name'] as String?)?.trim() ?? '';
    final rawName = (rawItem['name'] as String?)?.trim() ?? '';
    final semver = parseVersion(rawTag) ?? parseVersion(rawName);
    if (semver == null) continue;
    if (!seenVersions.add(semver.normalized)) continue;

    final publishedRaw =
        (rawItem['published_at'] as String?) ??
        (rawItem['created_at'] as String?) ??
        '';
    final date = _formatIsoDate(DateTime.tryParse(publishedRaw));

    final rawUrl = (rawItem['html_url'] as String?)?.trim() ?? '';
    final releaseUrl = isTrustedTarkhReleaseUrl(rawUrl)
        ? rawUrl
        : 'https://github.com/RubenTorney/tarkh/releases/tag/${semver.displayTag}';

    final title = _cleanReleaseTitle(rawName, semver);
    final body = (rawItem['body'] as String?) ?? '';
    final highlights = _extractConciseHighlights(body);

    parsedEntries.add(
      ReleasePatchEntry(
        version: semver.displayTag,
        date: date,
        title: title,
        highlights: List<String>.unmodifiable(highlights),
        releaseUrl: releaseUrl,
        isFromNetwork: true,
      ),
    );
  }

  parsedEntries.sort(_compareEntriesDescending);
  return List<ReleasePatchEntry>.unmodifiable(parsedEntries);
}

/// Merges live GitHub release entries with [bundled] offline release history.
///
/// Newer remote tags (such as `v2.3.1+` or any tag not present in [bundled])
/// are included from [liveEntries] with `isFromNetwork == true`, while curated
/// [bundled] entries are retained for offline resilience and historical clarity.
List<ReleasePatchEntry> mergeReleaseHistory(
  List<ReleasePatchEntry> liveEntries, {
  List<ReleasePatchEntry> bundled = kBundledTarkhChangelog,
}) {
  final byVersion = <String, ReleasePatchEntry>{};
  for (final entry in bundled) {
    byVersion[entry.normalizedVersion] = entry;
  }
  for (final live in liveEntries) {
    final key = live.normalizedVersion;
    if (key.isEmpty) continue;
    if (!byVersion.containsKey(key)) {
      byVersion[key] = live;
    }
  }
  final merged = byVersion.values.toList()..sort(_compareEntriesDescending);
  return List<ReleasePatchEntry>.unmodifiable(merged);
}

int _compareEntriesDescending(ReleasePatchEntry a, ReleasePatchEntry b) {
  final aVer = parseVersion(a.version);
  final bVer = parseVersion(b.version);
  if (aVer != null && bVer != null) {
    final cmp = bVer.compareTo(aVer);
    if (cmp != 0) return cmp;
  }
  return b.date.compareTo(a.date);
}

String _formatIsoDate(DateTime? dt) {
  if (dt == null) return '';
  final utc = dt.toUtc();
  final y = utc.year.toString().padLeft(4, '0');
  final m = utc.month.toString().padLeft(2, '0');
  final d = utc.day.toString().padLeft(2, '0');
  return '$y-$m-$d';
}

String _cleanReleaseTitle(String rawName, SemanticVersion semver) {
  var title = _sanitizePlainText(rawName);
  if (title.isEmpty) return 'Tarkh ${semver.displayTag}';
  final escapedNorm = RegExp.escape(semver.normalized);
  title = title.replaceFirst(
    RegExp(
      r'^(?:Tarkh\s+)?[vV]?' + escapedNorm + r'(?:\s*[:|\-]\s*|\s+)',
      caseSensitive: false,
    ),
    '',
  );
  title = title.replaceFirst(RegExp(r'^[:|\-\s]+'), '').trim();
  return title.isNotEmpty ? title : 'Tarkh ${semver.displayTag}';
}

List<String> _extractConciseHighlights(
  String body, {
  int maxBullets = 6,
  int maxCharsPerBullet = 220,
}) {
  if (body.trim().isEmpty) return const <String>[];

  // Remove HTML comments before scanning lines.
  final withoutComments = body.replaceAll(
    RegExp(r'<!--[\s\S]*?-->', multiLine: true),
    '',
  );

  final bullets = <String>[];
  final fallbackLines = <String>[];
  final seen = <String>{};
  var inCodeBlock = false;

  for (final rawLine in const LineSplitter().convert(withoutComments)) {
    final trimmed = rawLine.trim();
    if (trimmed.startsWith('```') || trimmed.startsWith('~~~')) {
      inCodeBlock = !inCodeBlock;
      continue;
    }
    if (inCodeBlock || trimmed.isEmpty) continue;

    // Skip markdown tables, horizontal rules, reference links, and standalone HTML tags.
    if (trimmed.startsWith('|') ||
        RegExp(r'^[\s|:\-]+$').hasMatch(trimmed) ||
        RegExp(r'^(\-{3,}|\*{3,}|_{3,})$').hasMatch(trimmed) ||
        RegExp(r'^\[[^\]]+\]:\s+\S+').hasMatch(trimmed) ||
        trimmed.startsWith('![') ||
        RegExp(
          r'^</?(?:img|table|thead|tbody|tr|td|th|details|summary|div|p|br|hr|picture|source|a)\b',
          caseSensitive: false,
        ).hasMatch(trimmed)) {
      continue;
    }

    // Skip headings.
    if (RegExp(r'^#{1,6}\s+').hasMatch(trimmed)) continue;

    final bulletMatch = RegExp(
      r'^(?:[-*+\u2022]|\d+\.)\s+(.+)$',
    ).firstMatch(trimmed);
    if (bulletMatch != null) {
      final cleaned = _truncateLine(
        _sanitizePlainText(bulletMatch.group(1)!),
        maxCharsPerBullet,
      );
      if (cleaned.isNotEmpty && seen.add(cleaned.toLowerCase())) {
        bullets.add(cleaned);
        if (bullets.length >= maxBullets) break;
      }
      continue;
    }

    if (fallbackLines.length < 4) {
      final cleaned = _truncateLine(
        _sanitizePlainText(trimmed),
        maxCharsPerBullet,
      );
      if (cleaned.isNotEmpty) {
        fallbackLines.add(cleaned);
      }
    }
  }

  if (bullets.isNotEmpty) return bullets;
  return fallbackLines;
}

String _sanitizePlainText(String raw) {
  var text = raw;
  // Remove linked markdown images [![alt](img)](link) and markdown images ![alt](img).
  text = text.replaceAll(
    RegExp(r'\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)'),
    '',
  );
  text = text.replaceAll(RegExp(r'!\[[^\]]*\]\([^)]*\)'), '');
  // Convert markdown links [label](url) to label.
  text = text.replaceAllMapped(
    RegExp(r'\[([^\]]+)\]\([^)]*\)'),
    (m) => m.group(1) ?? '',
  );
  // Strip inline HTML tags.
  text = text.replaceAll(RegExp(r'<[^>]+>'), ' ');
  // Strip markdown emphasis and inline code wrappers.
  text = text
      .replaceAll('**', '')
      .replaceAll('__', '')
      .replaceAll('`', '')
      .replaceAll('\u2014', ' - ')
      .replaceAll('\u2013', '-');
  // Collapse whitespace.
  text = text.replaceAll(RegExp(r'\s+'), ' ').trim();
  return text;
}

String _truncateLine(String text, int maxChars) {
  if (text.length <= maxChars) return text;
  return '${text.substring(0, maxChars - 3).trimRight()}...';
}
