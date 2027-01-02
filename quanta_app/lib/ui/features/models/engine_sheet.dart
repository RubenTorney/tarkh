import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/apple_engine_ffi.dart';
import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/chat_settings.dart';
import '../../../domain/models/download_source.dart';
import '../../../domain/models/lan_access_config.dart';
import '../../../domain/models/model_catalog.dart';
import '../../../domain/models/peer_pairing.dart';
import '../../core/qr_code_view.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../../widgets/tarkh_toast.dart';
import '../chat/chat_view_model.dart';
import 'app_update_sheet.dart';
import 'model_library_sheet.dart';
import 'qr_scan_page.dart';
import 'server_guard.dart';

/// Top-level tabs of Tarkh's unified Swiss-Monochrome AI Engine Hub.
enum EngineHubTab { models, share, api, advanced }

enum _ModelsSubTab { installed, library }

enum _ShareRole { host, client }

enum _HostTransport { usb, wifi, bluetooth }

class EngineSheet extends StatefulWidget {
  const EngineSheet({
    super.key,
    required this.viewModel,
    this.initialTab,
    this.openCatalogSpotlight,
  });

  final ChatViewModel viewModel;
  final EngineHubTab? initialTab;
  final CatalogSpotlightFilter? openCatalogSpotlight;

  @override
  State<EngineSheet> createState() => _EngineSheetState();
}

class _EngineSheetState extends State<EngineSheet> {
  ChatViewModel get _vm => widget.viewModel;
  bool get _expertMode => _vm.settings.expertMode;
  late EngineHubTab _hubTab = widget.openCatalogSpotlight != null
      ? EngineHubTab.models
      : (widget.initialTab ??
          (_vm.showLocalLibrary && _vm.settings.useEmbedded
              ? EngineHubTab.models
              : EngineHubTab.share));
  late _ModelsSubTab _modelsSubTab = widget.openCatalogSpotlight != null
      ? _ModelsSubTab.library
      : _ModelsSubTab.installed;
  late _ShareRole _shareRole =
      _vm.settings.useEmbedded ? _ShareRole.host : _ShareRole.client;
  _HostTransport _hostTransport = _HostTransport.usb;
  bool _togglingBt = false;
  bool _togglingWifi = false;
  bool _applyingLanConfig = false;
  bool _mutatingLanToken = false;
  bool _showLanToken = false;
  String? _lanConfigValidationError;
  bool _requestingDiscoverable = false;
  bool _showApiKey = false;
  bool _rotatingKey = false;
  String? _pendingRotatedKey;

  late final _lanPortCtrl = TextEditingController(
    text: _vm.remoteBridge.effectiveLanPort.toString(),
  );
  late final _lanAllowlistCtrl = TextEditingController(
    text: _vm.remoteBridge.lanAllowlist,
  );
  bool _lanFieldsDirty = false;

  late final _endpoint = TextEditingController(
    text: _vm.settings.endpoint.isNotEmpty
        ? _vm.settings.endpoint
        : 'http://${_vm.settings.host == '::1' ? '[::1]' : _vm.settings.host}:${_vm.settings.port}/v1',
  );
  late final _key = TextEditingController(text: _vm.settings.apiKey);
  late final _model = TextEditingController(
    text: _vm.settings.model == 'local' ? '' : _vm.settings.model,
  );
  final _modelSearch = TextEditingController();
  String _modelQuery = '';
  ModelTierFilter _installedTierFilter = ModelTierFilter.all;

  // Tarkh-to-Tarkh Peer Client discovery state (Bluetooth)
  bool _scanningBt = false;
  bool _connectingBt = false;
  bool _btScannedOnce = false;
  BluetoothPeersListing _btPeers = const BluetoothPeersListing();
  String? _peerNotice;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        _vm.refreshMemory();
        _vm.refreshLocalModels();
        _vm.refreshPeerTunnel();
        if (_vm.nativeAvailable) {
          unawaited(
            _vm.bridgeStatus().then((st) {
              if (!mounted || _lanFieldsDirty) return;
              _lanPortCtrl.text = st.effectiveLanPort.toString();
              _lanAllowlistCtrl.text = st.lanAllowlist;
            }),
          );
        }
      }
    });
  }

  @override
  void dispose() {
    _lanPortCtrl.dispose();
    _lanAllowlistCtrl.dispose();
    _endpoint.dispose();
    _key.dispose();
    _model.dispose();
    _modelSearch.dispose();
    super.dispose();
  }

  List<LocalModel> _pairedBundleEntries(
    LocalModel model,
    List<LocalModel> allFiles,
  ) {
    final lower = model.displayName.toLowerCase();
    final companions = allFiles.where((f) => f.isCompanion).toList();
    final projectors = allFiles.where((f) => f.isProjector).toList();
    final paired = <LocalModel>[];

    if (lower.contains('qwen4') ||
        lower.contains('qwen-4') ||
        lower.contains('qwen_4')) {
      paired.addAll(
        companions.where((c) {
          final cn = c.name.toLowerCase();
          return cn.contains('qwen4') ||
              cn.contains('qwen-4') ||
              cn.contains('qwen_4');
        }),
      );
      paired.addAll(
        projectors.where((p) {
          final pn = p.name.toLowerCase();
          return pn.contains('qwen4') ||
              pn.contains('qwen-4') ||
              pn.contains('qwen_4');
        }),
      );
    } else if (lower.contains('minicpm5') ||
        lower.contains('minicpm-5') ||
        lower.contains('minicpm_5')) {
      paired.addAll(
        companions.where((c) {
          final cn = c.name.toLowerCase();
          return cn.contains('prefetch') ||
              cn.contains('minicpm5') ||
              cn.contains('dspark');
        }),
      );
    } else if (lower.contains('nanbeige')) {
      paired.addAll(
        companions.where((c) => c.name.toLowerCase().contains('nanbeige')),
      );
    } else if (lower.contains('inkling')) {
      paired.addAll(
        companions.where((c) {
          final cn = c.name.toLowerCase();
          return cn.contains('inkling') ||
              (cn.endsWith('.bin') &&
                  (cn.contains('eagle3') || cn.contains('hot16k')));
        }),
      );
    } else if (model.supportsLocalVision && model.directory.isNotEmpty) {
      paired.addAll(
        projectors.where((p) => p.directory == model.directory),
      );
    }
    return paired;
  }

  String _companionKindLabel(BuildContext context, LocalModel item) {
    final lower = item.name.toLowerCase();
    if (item.isProjector) return context.tr('Vision', 'Vision');
    if (lower.endsWith('.steer')) return context.tr('Uncensored', 'Non censuré');
    if (lower.contains('ple')) return 'PLE';
    if (lower.contains('mtp')) return 'MTP';
    if (lower.contains('dspark') || lower.endsWith('.dspk')) return 'DSpark-Q4';
    if (lower.contains('dflash2')) return 'DFlash2';
    if (lower.contains('eagle3') || lower.contains('hot16k')) return 'EAGLE-3';
    if (lower.contains('selfspec')) return 'Self-Spec';
    if (lower.contains('prefetch')) {
      return context.tr('Prefetch 2L', 'Préchargeur 2L');
    }
    return context.tr('Pack', 'Pack');
  }

  String? _drafterBadgeForPaired(List<LocalModel> paired) {
    for (final item in paired) {
      if (item.isProjector) continue;
      final lower = item.name.toLowerCase();
      if (lower.contains('dspark') || lower.endsWith('.dspk')) {
        return 'DSpark-Q4';
      }
      if (lower.contains('dflash2') || lower.contains('df2')) return 'DFLASH-2';
      if (lower.contains('eagle3') || lower.contains('hot16k')) {
        return 'EAGLE-3';
      }
      if (RegExp(r'(^|[^a-z])mtp([^a-z]|$)').hasMatch(lower)) return 'MTP';
      if (lower.contains('selfspec')) return 'SELF-SPEC';
      if (lower.contains('prefetch')) return 'PREFETCH-2L';
    }
    return null;
  }

  String? _matchedCatalogIdFor(LocalModel local) {
    for (final item in ModelCatalog.all) {
      if (item.matchInstalled([local]) != null) return item.id;
    }
    return null;
  }

  String? _pairedCompanionLabel(
    BuildContext context,
    LocalModel model,
    List<LocalModel> paired,
  ) {
    if (paired.isEmpty) return null;
    final parts = paired
        .take(2)
        .map((p) {
          final kind = _companionKindLabel(context, p);
          final size = p.bytes > 0 ? _formatBytesLabel(p.bytes) : null;
          return size != null ? '$kind · $size' : kind;
        })
        .toList();
    if (paired.length > 2) {
      parts.add('+${paired.length - 2} ${context.tr('more', 'autres')}');
    }
    return parts.join(' · ');
  }

  String _formatBytesLabel(int bytes) {
    final lang = _vm.settings.language;
    if (bytes >= 1024 * 1024 * 1024) {
      return '${(bytes / (1024 * 1024 * 1024)).toStringAsFixed(2)} ${lang.text('GiB', 'Gio')}';
    }
    if (bytes >= 1024 * 1024) {
      return '${(bytes / (1024 * 1024)).toStringAsFixed(1)} ${lang.text('MiB', 'Mio')}';
    }
    return '${(bytes / 1024).round()} ${lang.text('KiB', 'Kio')}';
  }

  Future<void> _showBundleInfo(
    LocalModel model,
    List<LocalModel> paired,
  ) async {
    final lang = _vm.settings.language;
    final totalBytes =
        model.bytes + paired.fold<int>(0, (sum, item) => sum + item.bytes);
    final storageLabel = model.isFromFolder
        ? context.tr('Zero-Copy USB Folder', 'Dossier USB (0 copie)')
        : context.tr('Internal App Storage', 'Stockage interne de l’app');
    await showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(context.tr('Model bundle info', 'Détails du pack modèle')),
        content: SingleChildScrollView(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                model.displayName,
                style: const TextStyle(fontWeight: FontWeight.w700),
              ),
              if (model.pathCaption case final cap?) ...[
                const SizedBox(height: 2),
                Text(
                  cap,
                  style: Theme.of(ctx).textTheme.bodySmall?.copyWith(
                    fontFamily: 'monospace',
                    fontSize: 12,
                  ),
                ),
              ],
              const SizedBox(height: 6),
              Text(
                '${context.tr('Storage', 'Stockage')}: $storageLabel',
                style: Theme.of(ctx).textTheme.bodySmall,
              ),
              Text(
                '${context.tr('Base GGUF', 'GGUF Base')}: ${model.sizeLabel(lang)}',
                style: Theme.of(ctx).textTheme.bodySmall?.copyWith(
                  fontFamily: 'monospace',
                ),
              ),
              if (paired.isNotEmpty) ...[
                const SizedBox(height: 10),
                Text(
                  context.tr('Paired companions', 'Compagnons associés'),
                  style: const TextStyle(
                    fontWeight: FontWeight.w600,
                    fontSize: 12.5,
                  ),
                ),
                const SizedBox(height: 4),
                for (final comp in paired)
                  Padding(
                    padding: const EdgeInsets.only(bottom: 4),
                    child: Text(
                      '• ${_companionKindLabel(ctx, comp)}: ${comp.name} (${comp.sizeLabel(lang)})',
                      style: Theme.of(ctx).textTheme.bodySmall?.copyWith(
                        fontFamily: 'monospace',
                        fontSize: 12,
                      ),
                    ),
                  ),
              ] else ...[
                const SizedBox(height: 8),
                Text(
                  context.tr(
                    'No drafter or vision companion paired yet.',
                    'Aucun drafter ou projecteur vision associé.',
                  ),
                  style: Theme.of(ctx).textTheme.bodySmall,
                ),
              ],
              const Divider(height: 16),
              Text(
                '${context.tr('Total bundle size', 'Taille totale du pack')}: ${_formatBytesLabel(totalBytes)}',
                style: const TextStyle(
                  fontFamily: 'monospace',
                  fontWeight: FontWeight.w700,
                  fontSize: 12,
                ),
              ),
            ],
          ),
        ),
        actions: [
          FilledButton(
            onPressed: () => Navigator.pop(ctx),
            child: Text(context.tr('Close', 'Fermer')),
          ),
        ],
      ),
    );
  }

  Future<void> _deleteBundle(
    LocalModel file,
    List<LocalModel> paired,
  ) async {
    final totalBytes =
        file.bytes + paired.fold<int>(0, (sum, item) => sum + item.bytes);
    final accepted = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(
          context.tr('Delete full bundle?', 'Supprimer le pack complet ?'),
        ),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              file.displayName,
              style: const TextStyle(fontWeight: FontWeight.w600),
            ),
            if (paired.isNotEmpty) ...[
              const SizedBox(height: 6),
              for (final p in paired)
                Text(
                  '+ ${p.name}',
                  style: Theme.of(ctx).textTheme.bodySmall?.copyWith(
                    fontFamily: 'monospace',
                    fontSize: 12,
                  ),
                ),
            ],
            const SizedBox(height: 8),
            Text(
              context.tr(
                'Frees ~${_formatBytesLabel(totalBytes)} plus its saved prompt cache.',
                'Libère ~${_formatBytesLabel(totalBytes)} ainsi que son cache de prompt.',
              ),
              style: Theme.of(ctx).textTheme.bodySmall,
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: Text(context.tr('Cancel', 'Annuler')),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: Text(context.tr('Delete bundle', 'Supprimer le pack')),
          ),
        ],
      ),
    );
    if (accepted != true || !mounted) return;
    final res = await _vm.deleteBundle(file);
    if (!mounted || res == null) return;
    showTarkhToast(
      context,
      context.tr(
        'Deleted ${res.deletedCount} file(s) · Freed ${_formatBytesLabel(res.freedBytes)}',
        '${res.deletedCount} fichier(s) supprimé(s) · ${_formatBytesLabel(res.freedBytes)} libérés',
      ),
    );
  }

  Future<void> _cleanupOrphans() async {
    final res = await _vm.cleanupOrphans();
    if (!mounted || res == null) return;
    showTarkhToast(
      context,
      res.removedCount > 0
          ? context.tr(
              'Cleaned ${res.removedCount} orphan file(s) · Freed ${_formatBytesLabel(res.freedBytes)}',
              '${res.removedCount} fichier(s) orphelin(s) nettoyé(s) · ${_formatBytesLabel(res.freedBytes)} libérés',
            )
          : context.tr(
              'Library is clean — no orphan or partial files found.',
              'Bibliothèque propre — aucun fichier orphelin ou incomplet.',
            ),
    );
  }

  Future<void> _downloadCatalogBundle(CatalogModel model) async {
    final res = await _vm.downloadCatalogBundle(model);
    if (!mounted || res == null) return;
    if (res.ok) {
      showTarkhToast(
        context,
        context.tr(
          'Downloaded ${model.name} (${res.downloadedCount} file(s) · ${_formatBytesLabel(res.totalBytes)})',
          '${model.name} téléchargé (${res.downloadedCount} fichier(s) · ${_formatBytesLabel(res.totalBytes)})',
        ),
      );
    }
  }

  Future<void> _purgeRam() async {
    final res = await _vm.purgeRam();
    if (!mounted) return;
    if (res == null) {
      showTarkhToast(
        context,
        context.tr(
          'RAM purge unavailable on this device.',
          'Purge RAM indisponible sur cet appareil.',
        ),
        isError: true,
      );
      return;
    }
    final freedMib = (res.freedBytes / (1024 * 1024)).round();
    final availGib = (res.afterBytes / 1073741824).toStringAsFixed(2);
    showTarkhToast(
      context,
      freedMib > 0
          ? context.tr(
              'Freed +$freedMib MiB · $availGib GiB RAM available (${res.killedCount} bg apps trimmed)',
              '+$freedMib Mio libérés · $availGib Gio RAM dispo (${res.killedCount} apps arrière-plan)',
            )
          : context.tr(
              'Background apps trimmed · $availGib GiB RAM available',
              'Arrière-plan purgé · $availGib Gio RAM disponible',
            ),
    );
  }

  Future<void> _import() async {
    final files = await _vm.importModels();
    final models = files
        .where((file) => !file.isProjector && !file.isCompanion)
        .toList();
    final companions = files.where((file) => file.isCompanion).toList();
    if (companions.isNotEmpty && mounted) {
      final names = companions.map((f) => f.name).join(', ');
      showTarkhToast(
        context,
        context.tr(
          'Imported drafter: $names (auto-paired on next load)',
          'Drafter importé : $names (associé au prochain chargement)',
        ),
      );
    }
    if (models.length == 1 && mounted && _vm.settings.useEmbedded) {
      await _vm.loadModel(models.single);
    }
  }

  Future<void> _chooseProjector(LocalModel model) async {
    final selected = await showDialog<String>(
      context: context,
      builder: (context) => SimpleDialog(
        title: Text(context.tr('Vision projector', 'Projecteur de vision')),
        children: [
          SimpleDialogOption(
            onPressed: () => Navigator.pop(context, 'auto'),
            child: Text(
              context.tr('Choose automatically', 'Choisir automatiquement'),
            ),
          ),
          SimpleDialogOption(
            onPressed: () => Navigator.pop(context, ''),
            child: Text(
              context.tr('Load as text only', 'Charger en texte seul'),
            ),
          ),
          for (final file in _vm.localFiles.where((file) => file.isProjector))
            SimpleDialogOption(
              onPressed: () => Navigator.pop(context, file.id),
              child: Text(file.name),
            ),
        ],
      ),
    );
    if (selected != null && mounted) {
      await _vm.loadModel(
        model,
        projectorId: selected == 'auto' ? null : selected,
      );
    }
  }

  Future<void> _delete(LocalModel file) async {
    final accepted = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text(
          context.tr(
            'Remove from the library?',
            'Retirer de la bibliothèque ?',
          ),
        ),
        content: Text(file.displayName),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: Text(context.tr('Cancel', 'Annuler')),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: Text(context.tr('Remove the copy', 'Retirer la copie')),
          ),
        ],
      ),
    );
    if (accepted == true && mounted) await _vm.deleteModel(file);
  }

  void _connect({String? model}) {
    FocusScope.of(context).unfocus();
    _vm.updateSettings(
      _vm.settings.copyWith(
        useEmbedded: false,
        endpoint: _endpoint.text.trim(),
        apiKey: _key.text.trim(),
        model: model ?? _model.text.trim(),
      ),
    );
    _vm.refreshModel();
  }

  Future<void> _scanBtPeers() async {
    if (_scanningBt) return;
    setState(() {
      _scanningBt = true;
      _peerNotice = null;
    });
    try {
      final res = await _vm.listBluetoothPeers();
      if (!mounted) return;
      setState(() {
        _btPeers = res;
        _btScannedOnce = true;
      });
    } finally {
      if (mounted) setState(() => _scanningBt = false);
    }
  }

  Future<void> _connectBtPeer(PairedBluetoothPeer peer, {int psm = 0}) async {
    if (_connectingBt) return;
    FocusScope.of(context).unfocus();
    setState(() {
      _connectingBt = true;
      _peerNotice = null;
    });
    try {
      final st = await _vm.connectBluetoothPeer(
        address: peer.address,
        transport: peer.transport == 'ble_l2cap' ? 'ble_l2cap' : 'auto',
        psm: psm,
        apiKey: _key.text.trim(),
        model: _model.text.trim(),
      );
      if (!mounted) return;
      if (st.connected && st.endpoint != null) {
        _endpoint.text = st.endpoint!;
        setState(() {
          _peerNotice = _key.text.trim().isEmpty
              ? context.tr(
                  'Bluetooth tunnel open (${st.peerName ?? peer.name})! Paste the server API key below and tap Connect.',
                  'Tunnel Bluetooth ouvert (${st.peerName ?? peer.name}) ! Collez la clé API du serveur ci-dessous puis touchez Connecter.',
                )
              : context.tr(
                  'Connected via Bluetooth (${st.transport == "ble_l2cap" ? "BLE L2CAP" : "RFCOMM"}) to ${st.peerName ?? peer.name}',
                  'Connecté en Bluetooth (${st.transport == "ble_l2cap" ? "BLE L2CAP" : "RFCOMM"}) à ${st.peerName ?? peer.name}',
                );
        });
      }
    } finally {
      if (mounted) setState(() => _connectingBt = false);
    }
  }

  Future<void> _scanQrCode() async {
    final parsed = await Navigator.of(context).push<TarkhPeerPairing>(
      MaterialPageRoute(
        fullscreenDialog: true,
        builder: (_) => const QrScanPage(),
      ),
    );
    if (parsed == null || !mounted) return;
    await _applyPairing(parsed);
  }

  Future<void> _pastePairingLink() async {
    final clip = await Clipboard.getData(Clipboard.kTextPlain);
    final raw = clip?.text?.trim() ?? '';
    final parsed = TarkhPeerPairing.tryParse(raw);
    if (!mounted) return;
    if (parsed == null) {
      showTarkhToast(
        context,
        context.tr(
          'Copy a tarkh://pair link (or http:// IP) from the server device first.',
          'Copiez d’abord un lien tarkh://pair (ou une adresse http://) depuis l’appareil serveur.',
        ),
        isError: true,
      );
      return;
    }
    await _applyPairing(parsed);
  }

  Future<void> _applyPairing(TarkhPeerPairing parsed) async {
    if (parsed.apiKey.isNotEmpty) _key.text = parsed.apiKey;
    if (parsed.model.isNotEmpty) _model.text = parsed.model;

    if (parsed.hasWifi) {
      _endpoint.text = parsed.wifiEndpoint!;
      setState(() {
        _peerNotice = context.tr(
          'Synced peer ${parsed.deviceName.isNotEmpty ? parsed.deviceName : parsed.wifiEndpoint!}',
          'Pair synchronisé : ${parsed.deviceName.isNotEmpty ? parsed.deviceName : parsed.wifiEndpoint!}',
        );
      });
      _connect(model: parsed.model);
      return;
    }

    if (parsed.hasBluetooth) {
      setState(() {
        _peerNotice = context.tr(
          'Key synced for ${parsed.btName ?? "Tarkh phone"}. Connecting over Bluetooth…',
          'Clé synchronisée pour ${parsed.btName ?? "le téléphone Tarkh"}. Connexion Bluetooth…',
        );
      });
      await _scanBtPeers();
      if (!mounted) return;
      final match = _btPeers.peers.where((p) {
        if (parsed.btAddress != null &&
            p.address.toUpperCase() == parsed.btAddress!.toUpperCase()) {
          return true;
        }
        if (parsed.btName != null &&
            p.name.toLowerCase() == parsed.btName!.toLowerCase()) {
          return true;
        }
        return false;
      }).firstOrNull;
      if (match != null) {
        await _connectBtPeer(match, psm: parsed.btBlePsm);
      } else if (mounted) {
        setState(() {
          _peerNotice = context.tr(
            'API key loaded for ${parsed.btName ?? "Tarkh phone"}. Tap it below once paired in Bluetooth.',
            'Clé API chargée pour ${parsed.btName ?? "le téléphone Tarkh"}. Touchez-le ci-dessous une fois jumelé en Bluetooth.',
          );
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return DraggableScrollableSheet(
      expand: false,
      initialChildSize: 0.84,
      minChildSize: 0.48,
      maxChildSize: 0.96,
      builder: (context, scrollController) => SafeArea(
        top: false,
        child: ListenableBuilder(
          listenable: _vm,
          builder: (context, _) {
            return ListView(
              controller: scrollController,
              physics: const BouncingScrollPhysics(
                parent: AlwaysScrollableScrollPhysics(),
              ),
              padding: EdgeInsets.fromLTRB(
                16,
                4,
                16,
                24 + MediaQuery.viewInsetsOf(context).bottom,
              ),
              children: [
                QuantaSheetHeader(
                  title: context.tr('AI Engine', 'Moteur IA'),
                  closeTooltip: context.tr(
                    'Close models',
                    'Fermer les modèles',
                  ),
                ),
                const SizedBox(height: 10),
                if (_vm.showLocalLibrary) ...[
                  _hubSegmentedBar(context),
                  const SizedBox(height: 14),
                ],
                AnimatedSwitcher(
                  duration: QuantaMotion.medium,
                  switchInCurve: QuantaMotion.spring,
                  switchOutCurve: Curves.easeInCubic,
                  transitionBuilder: (child, anim) => FadeTransition(
                    opacity: anim,
                    child: SlideTransition(
                      position: Tween<Offset>(
                        begin: const Offset(0, 0.015),
                        end: Offset.zero,
                      ).animate(anim),
                      child: child,
                    ),
                  ),
                  child: Column(
                    key: ValueKey(
                      _vm.showLocalLibrary ? _hubTab : EngineHubTab.share,
                    ),
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: !_vm.showLocalLibrary
                        ? _shareClientPane(context)
                        : switch (_hubTab) {
                            EngineHubTab.models => _modelsTab(context),
                            EngineHubTab.share => _shareTab(context),
                            EngineHubTab.api => _apiTab(context),
                            EngineHubTab.advanced => _advancedTab(context),
                          },
                  ),
                ),
                if (_vm.engineError case final error?
                    when !(_vm.showLocalLibrary &&
                        _hubTab == EngineHubTab.models &&
                        _vm.uiError?.kind == UiErrorKind.share))
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 12),
                    child: SelectableText(
                      error,
                      style: TextStyle(
                        color: Theme.of(context).colorScheme.error,
                      ),
                    ),
                  ),
              ],
            );
          },
        ),
      ),
    );
  }

  Widget _hubSegmentedBar(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    final accent = qc?.okBright ?? theme.colorScheme.primary;
    final isSharing =
        _vm.remoteBridge.wifiEnabled ||
        _vm.remoteBridge.btEnabled ||
        _vm.remoteBridge.pairedClientsCount > 0 ||
        _vm.peerTunnel.connected;
    return Container(
      padding: const EdgeInsets.all(3),
      decoration: BoxDecoration(
        color: qc?.surfaceMuted ?? theme.colorScheme.surfaceContainer,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: qc?.border ?? theme.dividerColor,
        ),
      ),
      child: Row(
        children: [
          _pillTab(
            key: const Key('hub_tab_models'),
            label: context.tr('Models', 'Modèles'),
            selected: _hubTab == EngineHubTab.models,
            isDark: isDark,
            onTap: () {
              HapticFeedback.selectionClick();
              setState(() => _hubTab = EngineHubTab.models);
            },
          ),
          _pillTab(
            key: const Key('hub_tab_share'),
            label: context.tr('Connect', 'PC'),
            selected: _hubTab == EngineHubTab.share,
            isDark: isDark,
            dotColor: isSharing ? accent : null,
            onTap: () {
              HapticFeedback.selectionClick();
              setState(() => _hubTab = EngineHubTab.share);
              if (_vm.nativeAvailable) _vm.bridgeStatus();
            },
          ),
          _pillTab(
            key: const Key('hub_tab_api'),
            label: 'API',
            selected: _hubTab == EngineHubTab.api,
            isDark: isDark,
            dotColor: _vm.usbSession != null ? accent : null,
            onTap: () {
              HapticFeedback.selectionClick();
              setState(() => _hubTab = EngineHubTab.api);
              if (_vm.nativeAvailable) _vm.bridgeStatus();
            },
          ),
          _pillTab(
            key: const Key('hub_tab_advanced'),
            label: context.tr('Advanced', 'Avancé'),
            selected: _hubTab == EngineHubTab.advanced,
            isDark: isDark,
            dotColor: _vm.hasAvailableAppUpdate ? accent : null,
            onTap: () {
              HapticFeedback.selectionClick();
              setState(() => _hubTab = EngineHubTab.advanced);
              _vm.refreshMemory();
            },
          ),
        ],
      ),
    );
  }

  Widget _pillTab({
    required Key key,
    required String label,
    required bool selected,
    required bool isDark,
    Color? dotColor,
    required VoidCallback onTap,
  }) => Expanded(
    child: Semantics(
      button: true,
      selected: selected,
      toggled: selected,
      label: label,
      child: InkWell(
        key: key,
        borderRadius: BorderRadius.circular(9),
        onTap: onTap,
        child: AnimatedContainer(
          duration: QuantaMotion.fast,
          padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 6),
          decoration: BoxDecoration(
            color: selected
                ? Theme.of(context).colorScheme.surfaceContainerLowest
                : Colors.transparent,
            borderRadius: BorderRadius.circular(9),
            boxShadow: selected && !isDark
                ? [
                    BoxShadow(
                      color: Colors.black.withValues(alpha: 0.06),
                      blurRadius: 4,
                      offset: const Offset(0, 1),
                    ),
                  ]
                : null,
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              if (dotColor != null) ...[
                Container(
                  width: 6,
                  height: 6,
                  decoration: BoxDecoration(
                    color: dotColor,
                    shape: BoxShape.circle,
                  ),
                ),
                const SizedBox(width: 5),
              ],
              Flexible(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 13,
                    fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    ),
  );

  List<Widget> _modelsTab(BuildContext context) {
    if (!_vm.nativeAvailable) {
      return [
        Text(
          context.tr(
            'The embedded engine is available in the Android ARM64 APK.',
            'Le moteur embarqué est disponible dans l’APK Android ARM64.',
          ),
        ),
      ];
    }
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    final accent = qc?.okBright ?? theme.colorScheme.primary;
    final busy =
        _vm.isLoading ||
        _vm.isImporting ||
        _vm.isBenchmarking ||
        _vm.bundleOpBusy;
    final active = _vm.localModel;
    final allModels = _vm.localFiles
        .where((file) => !file.isProjector && !file.isCompanion)
        .toList();
    final mq = _modelQuery.trim().toLowerCase();
    final lang = context.appLanguage;
    final installedEntries = allModels.map((file) {
      final paired = _pairedBundleEntries(file, _vm.localFiles);
      final drafter = _drafterBadgeForPaired(paired);
      final tier = file.tier(
        hasDrafter: paired.any((p) => !p.isProjector),
      );
      final catId = _matchedCatalogIdFor(file);
      final starred = _vm.isFavoriteModel(file.id, linkedKey: catId);
      return (
        file: file,
        paired: paired,
        drafter: drafter,
        tier: tier,
        catalogId: catId,
        starred: starred,
      );
    }).toList();
    final favInstalledCount = installedEntries.where((e) => e.starred).length;
    final filteredEntries = installedEntries.where((e) {
      if (_installedTierFilter == ModelTierFilter.favorites) {
        if (!e.starred) return false;
      } else if (!_installedTierFilter.matchesTier(e.tier)) {
        return false;
      }
      if (mq.isEmpty) return true;
      final hay =
          '${e.file.displayName} ${e.file.name} ${e.file.fileName} ${e.file.parentDir} ${e.file.formatExtension} ${e.drafter ?? ''}'
              .toLowerCase();
      return hay.contains(mq);
    }).toList()
      ..sort((a, b) {
        final tc = a.tier.sortOrder.compareTo(b.tier.sortOrder);
        if (tc != 0) return tc;
        return a.file.displayName.toLowerCase().compareTo(
          b.file.displayName.toLowerCase(),
        );
      });
    final pinnedFavorites =
        filteredEntries.where((e) => e.starred).toList();
    final remainingEntries =
        filteredEntries.where((e) => !e.starred).toList();
    final progress = _vm.importProgress;
    final dirs = _vm.modelDirectories;

    return [
      // Sub-toggle: Installed | Catalog (or RAM Library in Expert mode)
      Container(
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          color: qc?.surfaceMuted ?? theme.colorScheme.surfaceContainer,
          borderRadius: BorderRadius.circular(10),
        ),
        child: Row(
          children: [
            _pillTab(
              key: const Key('models_subtab_installed'),
              label: context.tr(
                'Installed (${allModels.length})',
                'Installés (${allModels.length})',
              ),
              selected: _modelsSubTab == _ModelsSubTab.installed,
              isDark: isDark,
              onTap: () =>
                  setState(() => _modelsSubTab = _ModelsSubTab.installed),
            ),
            _pillTab(
              key: const Key('models_subtab_library'),
              label: _expertMode
                  ? context.tr('RAM Library', 'Bibliothèque RAM')
                  : context.tr('Catalog', 'Catalogue'),
              selected: _modelsSubTab == _ModelsSubTab.library,
              isDark: isDark,
              onTap: () =>
                  setState(() => _modelsSubTab = _ModelsSubTab.library),
            ),
          ],
        ),
      ),
      const SizedBox(height: 12),
      if (_modelsSubTab == _ModelsSubTab.library)
        ModelLibrarySheet(
          embedded: true,
          initialSpotlight: widget.openCatalogSpotlight,
          memory: _vm.memory,
          storageStats: _vm.storageStats,
          installedModels: _vm.localFiles,
          favoriteModelIds: _vm.favoriteModels,
          onToggleFavorite: _vm.toggleFavoriteModel,
          onOpenUrl: _vm.openUrl,
          onDownloadBundle: _downloadCatalogBundle,
          bundleDownloadProgress: _vm.bundleDownloadProgress,
          onCancelBundleDownload: _vm.cancelBundleDownload,
          downloadSource: _vm.settings.downloadSource,
          onDownloadSourceChanged: (src) => _vm.updateSettings(
            _vm.settings.copyWith(downloadSource: src),
          ),
          onLoadInstalled: (m) async {
            if (!_vm.settings.useEmbedded) {
              _vm.updateSettings(_vm.settings.copyWith(useEmbedded: true));
            }
            await _vm.loadModel(m);
          },
          dropFolder: dirs?.dropFolder,
          busy: busy,
        )
      else ...[
        if (_vm.isLoading ||
            (_vm.settings.useEmbedded &&
                _vm.connectionState == EngineConnectionState.connected))
          Container(
            margin: const EdgeInsets.only(bottom: 10),
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: qc?.cardSurface ?? theme.colorScheme.surfaceContainerLow,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: accent.withValues(alpha: 0.45)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  children: [
                    if (_vm.isLoading)
                      const SizedBox.square(
                        dimension: 18,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      )
                    else
                      Container(
                        width: 8,
                        height: 8,
                        decoration: BoxDecoration(
                          color: accent,
                          shape: BoxShape.circle,
                        ),
                      ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            _vm.announcedModel,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(fontWeight: FontWeight.w700),
                          ),
                          if (!_vm.isLoading)
                            Text(
                              _vm.supportsVision == true
                                  ? context.tr(
                                      'Active · Vision (${_vm.projector ?? 'built in'})',
                                      'Actif · Vision (${_vm.projector ?? 'intégrée'})',
                                    )
                                  : context.tr(
                                      'Active · Ready on device',
                                      'Actif · Prêt en local',
                                    ),
                              style: theme.textTheme.bodySmall?.copyWith(
                                color: theme.colorScheme.onSurfaceVariant,
                              ),
                            ),
                        ],
                      ),
                    ),
                    IconButton(
                      tooltip: _vm.isLoading
                          ? context.tr('Cancel loading', 'Annuler le chargement')
                          : context.tr('Unload model', 'Décharger le modèle'),
                      onPressed: () async {
                        if (!_vm.isLoading && _vm.hasActiveServerToProtect) {
                          final confirmed = await confirmStopServerDialog(
                            context,
                            _vm,
                          );
                          if (!confirmed) return;
                        }
                        await _vm.unloadModel();
                      },
                      icon: const Icon(Icons.stop_circle_outlined),
                    ),
                  ],
                ),
                if (!_vm.isLoading) ...[
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      Expanded(
                        child: FilledButton(
                          onPressed: () => Navigator.pop(context),
                          child: Text(
                            context.tr('Open chat', 'Ouvrir le chat'),
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                      OutlinedButton.icon(
                        onPressed: () => setState(() {
                          _hubTab = EngineHubTab.share;
                          _shareRole = _ShareRole.host;
                        }),
                        icon: const Icon(Icons.usb_rounded, size: 17),
                        label: Text(
                          context.tr('Connect PC', 'Connecter PC'),
                        ),
                      ),
                    ],
                  ),
                  if (_vm.supportsVision != true &&
                      _vm.missingVisionCompanion != null) ...[
                    const SizedBox(height: 8),
                    Builder(
                      builder: (context) {
                        final comp = _vm.missingVisionCompanion!;
                        final dl = _vm.isDownloadingVision
                            ? _vm.bundleDownloadProgress
                            : null;
                        if (dl != null) {
                          return Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              ClipRRect(
                                borderRadius: BorderRadius.circular(99),
                                child: LinearProgressIndicator(
                                  value: dl.overallFraction > 0
                                      ? dl.overallFraction.clamp(0.0, 1.0)
                                      : null,
                                  minHeight: 4,
                                ),
                              ),
                              const SizedBox(height: 4),
                              Row(
                                children: [
                                  Expanded(
                                    child: Text(
                                      () {
                                        final src =
                                            DownloadSource.formatActiveSource(
                                              dl.activeSource,
                                              context.appLanguage,
                                            );
                                        final srcPart =
                                            src.isNotEmpty ? ' · $src' : '';
                                        return '${context.tr('Downloading Vision module', 'Téléchargement Vision')} · ${(dl.overallFraction * 100).round()}%$srcPart';
                                      }(),
                                      style: theme.textTheme.bodySmall,
                                    ),
                                  ),
                                  TextButton(
                                    onPressed: () =>
                                        unawaited(_vm.cancelBundleDownload()),
                                    child: Text(
                                      context.tr('Cancel', 'Annuler'),
                                    ),
                                  ),
                                ],
                              ),
                            ],
                          );
                        }
                        return OutlinedButton.icon(
                          key: const Key('active_download_vision_btn'),
                          onPressed: _vm.isDownloadingBundle
                              ? null
                              : () => unawaited(_vm.downloadVisionModule()),
                          icon: const Icon(Icons.visibility_outlined, size: 17),
                          label: Text(
                            context.tr(
                              'Download Vision module (${comp.sizeLabelFor(_vm.settings.language)})',
                              'Télécharger le module Vision (${comp.sizeLabelFor(_vm.settings.language)})',
                            ),
                          ),
                        );
                      },
                    ),
                  ],
                ],
              ],
            ),
          ),

        // Slim live RAM gauge card (Mockup 1)
        _compactRamCard(context, accent),
        const SizedBox(height: 10),

        if (allModels.length >= 3) ...[
          TextField(
            controller: _modelSearch,
            decoration: InputDecoration(
              prefixIcon: const Icon(Icons.search_rounded, size: 19),
              suffixIcon: _modelQuery.isNotEmpty
                  ? IconButton(
                      icon: const Icon(Icons.clear_rounded, size: 17),
                      onPressed: () {
                        _modelSearch.clear();
                        setState(() => _modelQuery = '');
                      },
                    )
                  : null,
              hintText: context.tr(
                'Filter ${allModels.length} models…',
                'Filtrer ${allModels.length} modèles…',
              ),
              isDense: true,
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
              ),
            ),
            onChanged: (v) => setState(() => _modelQuery = v),
          ),
          const SizedBox(height: 8),
        ],

        if (_vm.isImporting) ...[
          LinearProgressIndicator(
            value: progress?.total == null
                ? null
                : (progress!.bytes / progress.total!).clamp(0.0, 1.0),
          ),
          Row(
            children: [
              Expanded(
                child: Text(
                  progress?.name ??
                      context.tr('Selecting files…', 'Sélection des fichiers…'),
                  maxLines: 2,
                ),
              ),
              if (progress != null)
                TextButton(
                  onPressed: _vm.cancelImport,
                  child: Text(context.tr('Cancel', 'Annuler')),
                ),
            ],
          ),
          const SizedBox(height: 8),
        ] else if (allModels.isEmpty) ...[
          Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest.withValues(
                alpha: 0.3,
              ),
              borderRadius: BorderRadius.circular(12),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  context.tr(
                    'No local GGUF model yet.',
                    'Aucun modèle GGUF installé.',
                  ),
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
                const SizedBox(height: 4),
                Text(
                  _expertMode
                      ? context.tr(
                          'Import a .gguf file or browse our RAM Library to pick a fast model matched to your phone.',
                          'Importez un fichier .gguf ou ouvrez la Bibliothèque RAM pour choisir un modèle rapide adapté à votre appareil.',
                        )
                      : context.tr(
                          'Import a model file or browse the catalog to pick a fast model for your phone.',
                          'Importez un fichier modèle ou ouvrez le catalogue pour choisir un modèle adapté à votre téléphone.',
                        ),
                  style: theme.textTheme.bodySmall,
                ),
                const SizedBox(height: 8),
                FilledButton.tonalIcon(
                  onPressed: () =>
                      setState(() => _modelsSubTab = _ModelsSubTab.library),
                  icon: const Icon(
                    Icons.auto_awesome_mosaic_outlined,
                    size: 17,
                  ),
                  label: Text(
                    _expertMode
                        ? context.tr(
                            'Browse RAM Library',
                            'Ouvrir la Bibliothèque RAM',
                          )
                        : context.tr(
                            'Browse model catalog',
                            'Ouvrir le catalogue',
                          ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 10),
        ] else ...[
          ModelTierFilterStrip(
            selected: _installedTierFilter,
            favoriteCount: favInstalledCount,
            keyPrefix: 'installed_tier_chip',
            onChanged: (next) => setState(() => _installedTierFilter = next),
          ),
          const SizedBox(height: 8),
          if (filteredEntries.isEmpty)
            Container(
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest.withValues(
                  alpha: 0.25,
                ),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(
                  color: theme.dividerColor.withValues(alpha: 0.6),
                ),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    _installedTierFilter == ModelTierFilter.favorites
                        ? context.tr(
                            'No favorite models yet. Tap ☆ on any model to pin it here.',
                            'Aucun modèle favori. Touchez ☆ sur un modèle pour l’épingler ici.',
                          )
                        : context.tr(
                            'No models match these filters.',
                            'Aucun modèle ne correspond à ces filtres.',
                          ),
                    style: theme.textTheme.bodySmall,
                  ),
                  const SizedBox(height: 4),
                  TextButton(
                    style: TextButton.styleFrom(
                      padding: EdgeInsets.zero,
                      visualDensity: VisualDensity.compact,
                    ),
                    onPressed: () => setState(() {
                      _installedTierFilter = ModelTierFilter.all;
                      _modelQuery = '';
                      _modelSearch.clear();
                    }),
                    child: Text(context.tr('Reset filters', 'Réinitialiser')),
                  ),
                ],
              ),
            )
          else ...[
            if (pinnedFavorites.isNotEmpty) ...[
              ModelTierSectionHeader(
                key: const Key('installed_tier_header_favorites'),
                title: context.tr('★ FAVORITES', '★ FAVORIS'),
                count: pinnedFavorites.length,
                isFavorites: true,
              ),
              const SizedBox(height: 6),
              for (final entry in pinnedFavorites) ...[
                _modelTile(
                  entry.file,
                  busy,
                  active?.id == entry.file.id &&
                      (_vm.isLoading ||
                          _vm.connectionState ==
                              EngineConnectionState.connected),
                  entry.paired,
                  tier: entry.tier,
                  drafterLabel: entry.drafter,
                  starred: entry.starred,
                  catalogId: entry.catalogId,
                ),
                const SizedBox(height: 8),
              ],
            ],
            if (_installedTierFilter != ModelTierFilter.favorites)
              for (final tier in ModelTier.values) ...[
                if (remainingEntries.any((e) => e.tier == tier)) ...[
                  ModelTierSectionHeader(
                    key: Key('installed_tier_header_${tier.name}'),
                    title: tier.sectionHeader(lang),
                    count:
                        remainingEntries.where((e) => e.tier == tier).length,
                    tier: tier,
                  ),
                  const SizedBox(height: 6),
                  for (final entry
                      in remainingEntries.where((e) => e.tier == tier)) ...[
                    _modelTile(
                      entry.file,
                      busy,
                      active?.id == entry.file.id &&
                          (_vm.isLoading ||
                              _vm.connectionState ==
                                  EngineConnectionState.connected),
                      entry.paired,
                      tier: entry.tier,
                      drafterLabel: entry.drafter,
                      starred: entry.starred,
                      catalogId: entry.catalogId,
                    ),
                    const SizedBox(height: 8),
                  ],
                ],
              ],
          ],
          const SizedBox(height: 4),
        ],

        // Clean bottom Import / Cleanup / Rescan CTA
        Row(
          children: [
            Expanded(
              child: FilledButton.icon(
                onPressed: busy ? null : _import,
                icon: const Icon(Icons.file_open_outlined, size: 18),
                label: Text(
                  context.tr('Import GGUF / .pack', 'Importer GGUF / .pack'),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ),
            const SizedBox(width: 6),
            IconButton.filledTonal(
              key: const Key('clean_orphans_btn'),
              tooltip: context.tr(
                'Clean orphan & partial files',
                'Nettoyer les fichiers orphelins',
              ),
              onPressed: busy ? null : _cleanupOrphans,
              icon: const Icon(Icons.cleaning_services_outlined, size: 19),
            ),
            const SizedBox(width: 4),
            IconButton.filledTonal(
              tooltip: context.tr(
                'Rescan model folders',
                'Rescanner les dossiers',
              ),
              onPressed: busy ? null : _vm.refreshLocalModels,
              icon: const Icon(Icons.refresh_rounded),
            ),
          ],
        ),
      ],
    ];
  }

  Widget _compactRamCard(BuildContext context, Color accent) {
    final theme = Theme.of(context);
    final mem = _vm.memory;
    final hasMem = mem != null && mem.total > 0;
    final tier = hasMem ? RamTier.fromTotalBytes(mem.total) : null;
    final freeGib = hasMem ? (mem.available / 1073741824.0) : null;
    final lang = context.appLanguage;
    return Container(
      padding: const EdgeInsets.all(11),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: 0.32,
        ),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: theme.dividerColor.withValues(alpha: 0.6)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          LayoutBuilder(
            builder: (ctx, constraints) => Wrap(
              spacing: 8,
              runSpacing: 4,
              alignment: WrapAlignment.spaceBetween,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                ConstrainedBox(
                  constraints: BoxConstraints(maxWidth: constraints.maxWidth),
                  child: Text(
                    hasMem && tier != null
                        ? context.tr(
                            '${tier.labelEn} · ${freeGib!.toStringAsFixed(1)} GiB free',
                            '${tier.labelFr} · ${freeGib.toStringAsFixed(1)} Gio libres',
                          )
                        : context.tr('Device RAM', 'Mémoire appareil'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontWeight: FontWeight.w600,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                ),
                if (tier != null)
                  ConstrainedBox(
                    constraints: BoxConstraints(maxWidth: constraints.maxWidth),
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 2,
                      ),
                      decoration: BoxDecoration(
                        color: accent.withValues(alpha: 0.14),
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Text(
                        lang.text(
                          'Budget ≤ ${tier.safeModelBudgetGb.toStringAsFixed(1)} GB',
                          'Budget ≤ ${tier.safeModelBudgetGb.toStringAsFixed(1)} Go',
                        ),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 12,
                          fontWeight: FontWeight.w700,
                          color: accent,
                        ),
                      ),
                    ),
                  ),
              ],
            ),
          ),
          if (hasMem) ...[
            const SizedBox(height: 6),
            ClipRRect(
              borderRadius: BorderRadius.circular(4),
              child: LinearProgressIndicator(
                minHeight: 5,
                value: ((mem.total - mem.available) / mem.total).clamp(0.0, 1.0),
                color: accent,
                backgroundColor: theme.colorScheme.outlineVariant.withValues(
                  alpha: 0.35,
                ),
              ),
            ),
          ],
          if (_vm.storageStats case final st? when st.availableBytes > 0) ...[
            const SizedBox(height: 7),
            Row(
              key: const Key('installed_storage_gauge'),
              children: [
                Icon(
                  Icons.storage_rounded,
                  size: 13.5,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: 5),
                Expanded(
                  child: Text(
                    formatStorageFreeGb(st.availableBytes, lang),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                      color: theme.colorScheme.onSurfaceVariant,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }

  List<Widget> _shareTab(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    return [
      // 2-role switcher: Connect PC (USB-C) | Connect to Server
      Container(
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          color: qc?.surfaceMuted ?? theme.colorScheme.surfaceContainer,
          borderRadius: BorderRadius.circular(10),
        ),
        child: Row(
          children: [
            _pillTab(
              key: const Key('share_role_host'),
              label: context.tr('Connect PC (USB-C)', 'Connecter PC (USB-C)'),
              selected: _shareRole == _ShareRole.host,
              isDark: isDark,
              onTap: () => setState(() => _shareRole = _ShareRole.host),
            ),
            _pillTab(
              key: const Key('share_role_client'),
              label: context.tr('Connect', 'Se connecter'),
              selected: _shareRole == _ShareRole.client,
              isDark: isDark,
              onTap: () => setState(() => _shareRole = _ShareRole.client),
            ),
          ],
        ),
      ),
      const SizedBox(height: 12),
      if (_shareRole == _ShareRole.host)
        ..._shareHostPane(context)
      else
        ..._shareClientPane(context),
    ];
  }

  Future<void> _toggleHostBluetooth(bool enabled) async {
    if (_togglingBt) return;
    setState(() => _togglingBt = true);
    try {
      await _vm.setBluetoothBridge(enabled);
    } finally {
      if (mounted) setState(() => _togglingBt = false);
    }
  }

  ({int port, String allowlist})? _validateLanFields() {
    final parsedPort = LanAccessPolicy.parsePort(_lanPortCtrl.text);
    if (parsedPort == null) {
      setState(() {
        _lanConfigValidationError = context.tr(
          'Enter a valid port between 1024 and 65535.',
          'Saisissez un port valide entre 1024 et 65535.',
        );
      });
      return null;
    }
    final parsedAllowlist = LanIpAllowlist.parse(_lanAllowlistCtrl.text);
    if (!parsedAllowlist.isValid) {
      setState(() {
        _lanConfigValidationError = context.tr(
          'Invalid IP/CIDR entry: ${parsedAllowlist.invalidEntries.join(', ')}',
          'Entrée IP/CIDR invalide : ${parsedAllowlist.invalidEntries.join(', ')}',
        );
      });
      return null;
    }
    if (_lanConfigValidationError != null) {
      setState(() => _lanConfigValidationError = null);
    }
    return (port: parsedPort, allowlist: parsedAllowlist.normalizedRaw);
  }

  Future<void> _toggleHostWifi(bool enabled) async {
    if (_togglingWifi) return;
    if (enabled) {
      final valid = _validateLanFields();
      if (valid == null) return;
      final confirmed = await confirmEnableWifiLanDialog(
        context,
        port: valid.port,
        lanIp: _vm.remoteBridge.lanIp,
      );
      if (!confirmed || !mounted) return;
      setState(() => _togglingWifi = true);
      try {
        final st = await _vm.setWifiBridge(
          true,
          port: valid.port,
          allowlist: valid.allowlist,
        );
        if (!mounted) return;
        if (st.wifiEnabled) {
          _lanFieldsDirty = false;
          _lanPortCtrl.text = st.effectiveLanPort.toString();
          _lanAllowlistCtrl.text = st.lanAllowlist;
          showTarkhToast(
            context,
            st.wifiEndpoint != null
                ? context.tr(
                    'Wi-Fi / LAN active at ${st.wifiEndpoint}',
                    'Wi-Fi / LAN actif sur ${st.wifiEndpoint}',
                  )
                : context.tr(
                    'Wi-Fi / LAN listening on 0.0.0.0:${st.effectiveLanPort}',
                    'Wi-Fi / LAN en écoute sur 0.0.0.0:${st.effectiveLanPort}',
                  ),
          );
        }
      } finally {
        if (mounted) setState(() => _togglingWifi = false);
      }
      return;
    }

    setState(() => _togglingWifi = true);
    try {
      await _vm.setWifiBridge(false);
      if (!mounted) return;
      showTarkhToast(
        context,
        context.tr(
          'Wi-Fi / LAN disabled (127.0.0.1 loopback only).',
          'Wi-Fi / LAN désactivé (boucle locale 127.0.0.1 uniquement).',
        ),
      );
    } finally {
      if (mounted) setState(() => _togglingWifi = false);
    }
  }

  Future<void> _applyLanConfig() async {
    if (_applyingLanConfig) return;
    FocusScope.of(context).unfocus();
    final valid = _validateLanFields();
    if (valid == null) return;
    setState(() => _applyingLanConfig = true);
    try {
      final st = await _vm.updateLanConfig(
        port: valid.port,
        allowlist: valid.allowlist,
      );
      if (!mounted) return;
      if (st.wifiError == null) {
        _lanFieldsDirty = false;
        _lanPortCtrl.text = st.effectiveLanPort.toString();
        _lanAllowlistCtrl.text = st.lanAllowlist;
        showTarkhToast(
          context,
          st.wifiEnabled
              ? context.tr(
                  'LAN settings applied on 0.0.0.0:${st.effectiveLanPort}.',
                  'Paramètres LAN appliqués sur 0.0.0.0:${st.effectiveLanPort}.',
                )
              : context.tr(
                  'LAN settings saved for next enable.',
                  'Paramètres LAN enregistrés.',
                ),
        );
      }
    } finally {
      if (mounted) setState(() => _applyingLanConfig = false);
    }
  }

  Future<void> _generateLanToken({required bool rotate}) async {
    if (_mutatingLanToken) return;
    setState(() => _mutatingLanToken = true);
    try {
      final token = await _vm.generateLanToken(rotate: rotate);
      if (!mounted) return;
      if (token != null) {
        showTarkhToast(
          context,
          rotate
              ? context.tr(
                  'LAN token rotated. Previous LAN tokens revoked.',
                  'Jeton LAN renouvelé. Les anciens jetons LAN sont révoqués.',
                )
              : context.tr(
                  'New LAN Bearer token generated.',
                  'Nouveau jeton Bearer LAN généré.',
                ),
        );
      }
    } finally {
      if (mounted) setState(() => _mutatingLanToken = false);
    }
  }

  Future<void> _revokeLanTokens() async {
    if (_mutatingLanToken) return;
    setState(() => _mutatingLanToken = true);
    try {
      await _vm.revokeLanTokens();
      if (!mounted) return;
      showTarkhToast(
        context,
        context.tr(
          'LAN tokens revoked. Local loopback stays active.',
          'Jetons LAN révoqués. La boucle locale reste active.',
        ),
      );
    } finally {
      if (mounted) setState(() => _mutatingLanToken = false);
    }
  }

  Future<void> _requestBtDiscoverable() async {
    if (_requestingDiscoverable) return;
    setState(() => _requestingDiscoverable = true);
    try {
      final ok = await _vm.requestBluetoothDiscoverable(durationSeconds: 120);
      if (!mounted) return;
      if (ok) {
        showTarkhToast(
          context,
          context.tr(
            'Phone visible to PCs via Bluetooth for 120s — pair it in PC Bluetooth settings now.',
            'Téléphone visible par votre PC en Bluetooth pendant 120 s — appairez-le depuis le PC.',
          ),
          duration: const Duration(milliseconds: 3500),
        );
      }
    } finally {
      if (mounted) setState(() => _requestingDiscoverable = false);
    }
  }

  Future<void> _rotateHostKey() async {
    if (_rotatingKey) return;
    setState(() => _rotatingKey = true);
    try {
      final fresh = await _vm.rotateUsbApiKey();
      if (fresh != null && mounted) {
        setState(() => _pendingRotatedKey = fresh);
        final activeModel = _vm.localModel;
        showTarkhToast(
          context,
          context.tr(
            'New API key saved. Current key stays active until model reload.',
            'Nouvelle clé enregistrée. La clé actuelle reste active jusqu’au rechargement.',
          ),
          actionLabel: activeModel == null
              ? null
              : context.tr('Reload now', 'Recharger'),
          onAction: activeModel == null
              ? null
              : () {
                  _vm.loadModel(activeModel);
                },
        );
      }
    } finally {
      if (mounted) setState(() => _rotatingKey = false);
    }
  }

  String _formatPairedTimestamp(
    BuildContext context, {
    required int createdAtMs,
    required int lastUsedAtMs,
  }) {
    final ts = lastUsedAtMs > 0 ? lastUsedAtMs : createdAtMs;
    if (ts <= 0) return '';
    final dt = DateTime.fromMillisecondsSinceEpoch(ts);
    final hh = dt.hour.toString().padLeft(2, '0');
    final mm = dt.minute.toString().padLeft(2, '0');
    final stamp = '${dt.month.toString().padLeft(2, '0')}/${dt.day.toString().padLeft(2, '0')} $hh:$mm';
    if (lastUsedAtMs > createdAtMs && lastUsedAtMs > 0) {
      return context.tr('Last used $stamp', 'Dernière utilisation $stamp');
    }
    return context.tr('Paired $stamp', 'Appairé le $stamp');
  }

  void _copySnack(String label, String value) {
    Clipboard.setData(ClipboardData(text: value));
    showTarkhToast(
      context,
      context.tr('$label copied', '$label copié'),
    );
  }

  List<Widget> _shareHostPane(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    final accent = qc?.okBright ?? theme.colorScheme.primary;
    final cardBg = qc?.cardSurface ?? theme.colorScheme.surfaceContainerLow;
    final session = _vm.usbSession;
    final bridge = _vm.remoteBridge;
    final pendingPair = _vm.pendingPairingRequest;

    if (session == null) {
      return [
        Container(
          padding: const EdgeInsets.all(14),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerHighest.withValues(
              alpha: 0.35,
            ),
            borderRadius: BorderRadius.circular(14),
            border: Border.all(
              color: theme.dividerColor.withValues(alpha: 0.6),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                context.tr(
                  'Load a local model first to connect your PC',
                  'Chargez un modèle local pour connecter votre PC',
                ),
                style: const TextStyle(fontWeight: FontWeight.w700),
              ),
              const SizedBox(height: 4),
              Text(
                context.tr(
                  'Once a model is running, connect your PC over USB-C with 1-Tap Pairing, opt-in Wi-Fi / LAN, or Bluetooth.',
                  'Une fois un modèle actif, connectez votre PC en USB-C (appairage 1-tap), Wi-Fi / LAN optionnel ou Bluetooth.',
                ),
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: 10),
              FilledButton.icon(
                onPressed: () => setState(() => _hubTab = EngineHubTab.models),
                icon: const Icon(Icons.memory_rounded, size: 17),
                label: Text(context.tr('Choose a model', 'Choisir un modèle')),
              ),
            ],
          ),
        ),
        if (bridge.pairedClientsCount > 0) ...[
          const SizedBox(height: 10),
          OutlinedButton.icon(
            key: const Key('engine_revoke_paired_pcs_button'),
            style: OutlinedButton.styleFrom(
              foregroundColor: theme.colorScheme.error,
            ),
            onPressed: _vm.revokePairedClients,
            icon: const Icon(Icons.link_off_rounded, size: 17),
            label: Text(
              context.tr('Revoke paired PCs', 'Révoquer les PC appairés'),
            ),
          ),
        ],
      ];
    }

    final usbPort = bridge.usbPort > 0 ? bridge.usbPort : session.port;
    final key = session.key;
    final adbCmd = 'adb -d forward tcp:8080 tcp:$usbPort';
    final pairOpenCodeCmd = usbPort == 8080
        ? 'python3 tarkh-bridge.py --usb --pair-opencode'
        : 'python3 tarkh-bridge.py --usb --phone-port $usbPort --pair-opencode';
    final usbWatchCmd =
        'python3 bin/tarkh-bridge.py --usb --phone-port $usbPort --port 8080';
    const localWebUiUrl = 'http://127.0.0.1:8080/';
    const btCmd = 'python3 bin/tarkh-bridge.py --bt auto --port 8080';
    const serialCmd = 'python3 bin/tarkh-bridge.py --serial auto --port 8080';
    final btPairingQr = TarkhPeerPairing(
      deviceName: bridge.btDeviceName ?? 'Tarkh',
      model: 'quanta-local',
      btName: bridge.btDeviceName,
      btBlePsm: bridge.btBlePsm,
      apiKey: key,
    ).encode();

    return [
      if (pendingPair != null) ...[
        Semantics(
          liveRegion: true,
          child: Container(
            margin: const EdgeInsets.only(bottom: 10),
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: cardBg,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: accent, width: 1.5),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  context.tr(
                    'Allow ${pendingPair.clientName} to connect? Code: ${pendingPair.displayCode}',
                    'Autoriser ${pendingPair.clientName} à se connecter ? Code : ${pendingPair.displayCode}',
                  ),
                  style: const TextStyle(fontWeight: FontWeight.w700),
                ),
                const SizedBox(height: 8),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    FilledButton.icon(
                      key: const Key('engine_pair_allow_btn'),
                      onPressed: () => _vm.respondToPairingRequest(
                        true,
                        requestId: pendingPair.requestId,
                        code: pendingPair.code.isNotEmpty
                            ? pendingPair.code
                            : pendingPair.displayCode,
                      ),
                      icon: const Icon(Icons.check_rounded, size: 17),
                      label: Text(context.tr('Allow', 'Autoriser')),
                    ),
                    OutlinedButton.icon(
                      key: const Key('engine_pair_deny_btn'),
                      onPressed: () => _vm.respondToPairingRequest(
                        false,
                        requestId: pendingPair.requestId,
                      ),
                      icon: const Icon(Icons.close_rounded, size: 17),
                      label: Text(context.tr('Deny', 'Refuser')),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ],

      // Hero status card
      Container(
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: cardBg,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: accent.withValues(alpha: 0.45)),
        ),
        child: Row(
          children: [
            Container(
              width: 9,
              height: 9,
              decoration: BoxDecoration(color: accent, shape: BoxShape.circle),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    context.tr(
                      'Server ready · ${_vm.announcedModel}',
                      'Serveur prêt · ${_vm.announcedModel}',
                    ),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(fontWeight: FontWeight.w700),
                  ),
                  Text(
                    bridge.wifiEnabled
                        ? context.tr(
                            'LAN 0.0.0.0:${bridge.effectiveLanPort} · ${bridge.wifiHost ?? bridge.lanIp ?? 'waiting IP'} · ${bridge.wifiClients} live',
                            'LAN 0.0.0.0:${bridge.effectiveLanPort} · ${bridge.wifiHost ?? bridge.lanIp ?? 'IP en attente'} · ${bridge.wifiClients} actif(s)',
                          )
                        : context.tr(
                            'USB-C :$usbPort · 1-Tap Pairing & Bearer Auth',
                            'USB-C :$usbPort · Appairage 1-tap & jeton Bearer',
                          ),
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontFamily: 'monospace',
                      fontSize: 12,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
      const SizedBox(height: 10),

      // 3-transport pill: USB-C | Wi-Fi / LAN | Bluetooth (USB-C default, LAN opt-in OFF)
      Container(
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          color: qc?.surfaceMuted ?? theme.colorScheme.surfaceContainer,
          borderRadius: BorderRadius.circular(10),
        ),
        child: Row(
          children: [
            _pillTab(
              key: const Key('host_transport_usb'),
              label: 'USB-C',
              selected: _hostTransport == _HostTransport.usb,
              isDark: isDark,
              dotColor: accent,
              onTap: () => setState(() => _hostTransport = _HostTransport.usb),
            ),
            _pillTab(
              key: const Key('host_transport_wifi'),
              label: 'Wi-Fi / LAN',
              selected: _hostTransport == _HostTransport.wifi,
              isDark: isDark,
              dotColor: bridge.wifiEnabled ? accent : null,
              onTap: () {
                setState(() => _hostTransport = _HostTransport.wifi);
                if (_vm.nativeAvailable) unawaited(_vm.bridgeStatus());
              },
            ),
            _pillTab(
              key: const Key('host_transport_bt'),
              label: 'Bluetooth',
              selected: _hostTransport == _HostTransport.bluetooth,
              isDark: isDark,
              dotColor: bridge.btEnabled ? accent : null,
              onTap: () =>
                  setState(() => _hostTransport = _HostTransport.bluetooth),
            ),
          ],
        ),
      ),
      const SizedBox(height: 10),

      if (_hostTransport == _HostTransport.wifi) ...[
        ..._wifiLanPanel(
          context,
          switchKey: const Key('host_wifi_switch'),
          cardBg: cardBg,
          accent: accent,
        ),
      ] else if (_hostTransport == _HostTransport.usb) ...[
        Material(
          color: cardBg,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
            side: BorderSide(
              color: theme.dividerColor.withValues(alpha: 0.65),
            ),
          ),
          clipBehavior: Clip.antiAlias,
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  children: [
                    Icon(Icons.verified_user_outlined, size: 18, color: accent),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        context.tr(
                          '1-Tap USB-C Pairing',
                          'Appairage USB-C en 1 tap',
                        ),
                        style: const TextStyle(fontWeight: FontWeight.w700),
                      ),
                    ),
                    Text(
                      context.tr(
                        '${bridge.pairedClientsCount} paired',
                        '${bridge.pairedClientsCount} appairé(s)',
                      ),
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                        color: bridge.pairedClientsCount > 0
                            ? accent
                            : theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                Text(
                  context.tr(
                    'Plug USB-C and open Tarkh Desktop or run the 1-line OpenCode auto-pair command. Tap Allow on the 6-digit prompt to issue a dedicated per-PC token.',
                    'Branchez le câble USB-C et ouvrez Tarkh Desktop ou lancez la commande d’appairage OpenCode. Touchez Autoriser sur le code à 6 chiffres pour délivrer un jeton dédié par PC.',
                  ),
                  style: theme.textTheme.bodySmall,
                ),
                const SizedBox(height: 8),
                SwitchListTile.adaptive(
                  key: const Key('engine_keep_awake_switch'),
                  dense: true,
                  contentPadding: EdgeInsets.zero,
                  value: _vm.keepScreenAwakeForServer,
                  onChanged: (v) => _vm.setKeepScreenAwakeForServer(v),
                  title: Text(
                    context.tr(
                      'Keep screen awake (full speed)',
                      'Garder l’écran actif (pleine vitesse)',
                    ),
                    style: const TextStyle(
                      fontSize: 13,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  subtitle: Text(
                    context.tr(
                      'Prevents Android from throttling big CPU cores while serving USB-C / OpenCode.',
                      'Empêche Android de brider les gros cœurs CPU pendant le partage USB-C / OpenCode.',
                    ),
                    style: theme.textTheme.bodySmall,
                  ),
                ),
                const SizedBox(height: 6),
                SelectableText(
                  pairOpenCodeCmd,
                  style: const TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 6),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    FilledButton.tonalIcon(
                      key: const Key('host_copy_opencode_pair_cmd'),
                      onPressed: () => _copySnack(
                        context.tr('OpenCode auto-pair', 'Appairage OpenCode'),
                        pairOpenCodeCmd,
                      ),
                      icon: const Icon(Icons.terminal_rounded, size: 16),
                      label: Text(
                        context.tr(
                          'Copy OpenCode auto-pair',
                          'Copier appairage OpenCode',
                        ),
                      ),
                    ),
                  ],
                ),
                if (bridge.pairedClients.isNotEmpty) ...[
                  const SizedBox(height: 8),
                  for (final pc in bridge.pairedClients)
                    Padding(
                      padding: const EdgeInsets.only(bottom: 6),
                      child: Row(
                        children: [
                          Icon(Icons.laptop_mac_rounded, size: 16, color: accent),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  pc.clientName,
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: const TextStyle(
                                    fontSize: 13,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                                if (pc.lastUsedAtMs > 0 || pc.createdAtMs > 0)
                                  Text(
                                    _formatPairedTimestamp(
                                      context,
                                      createdAtMs: pc.createdAtMs,
                                      lastUsedAtMs: pc.lastUsedAtMs,
                                    ),
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      fontSize: 12,
                                      color: theme.colorScheme.onSurfaceVariant,
                                    ),
                                  ),
                              ],
                            ),
                          ),
                          const SizedBox(width: 6),
                          TextButton(
                            key: Key('engine_revoke_pc_${pc.id}'),
                            style: TextButton.styleFrom(
                              foregroundColor: theme.colorScheme.error,
                              visualDensity: VisualDensity.compact,
                            ),
                            onPressed: () async {
                              await _vm.revokePairedClient(
                                pc.id,
                                clientName: pc.clientName,
                              );
                              if (!context.mounted) return;
                              showTarkhToast(
                                context,
                                context.tr(
                                  'Revoked ${pc.clientName}.',
                                  '${pc.clientName} révoqué.',
                                ),
                              );
                            },
                            child: Text(context.tr('Revoke', 'Révoquer')),
                          ),
                        ],
                      ),
                    ),
                ],
                const SizedBox(height: 10),
                OutlinedButton.icon(
                  key: const Key('engine_revoke_paired_pcs_button'),
                  style: OutlinedButton.styleFrom(
                    foregroundColor: theme.colorScheme.error,
                  ),
                  onPressed: bridge.pairedClientsCount == 0
                      ? null
                      : () async {
                          await _vm.revokePairedClients();
                          if (!context.mounted) return;
                          showTarkhToast(
                            context,
                            context.tr(
                              'All paired PCs have been revoked.',
                              'Tous les PC appairés ont été révoqués.',
                            ),
                          );
                        },
                  icon: const Icon(Icons.link_off_rounded, size: 17),
                  label: Text(
                    context.tr('Revoke all', 'Tout révoquer'),
                  ),
                ),
                const Divider(height: 18),
                Text(
                  context.tr(
                    '1-command USB-C tunnel (Web UI + OpenAI API):',
                    'Tunnel USB-C en 1 commande (Web UI + API OpenAI) :',
                  ),
                  style: theme.textTheme.bodySmall,
                ),
                const SizedBox(height: 6),
                SelectableText(
                  adbCmd,
                  style: const TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 8),
                Row(
                  children: [
                    Expanded(
                      child: FilledButton.icon(
                        key: const Key('host_copy_adb_cmd'),
                        onPressed: () => _copySnack('ADB forward', adbCmd),
                        icon: const Icon(Icons.copy_rounded, size: 17),
                        label: Text(
                          context.tr('Copy ADB command', 'Copier commande ADB'),
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                ListTile(
                  dense: true,
                  contentPadding: EdgeInsets.zero,
                  leading: Icon(Icons.language_rounded, size: 19, color: accent),
                  title: Text(
                    context.tr('Zero-install PC Web UI', 'Web UI PC (0-install)'),
                    style: const TextStyle(
                      fontSize: 13,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  subtitle: const SelectableText(
                    localWebUiUrl,
                    style: TextStyle(fontFamily: 'monospace', fontSize: 12),
                  ),
                  trailing: IconButton(
                    key: const Key('host_copy_usb_webui'),
                    tooltip: context.tr('Copy Web UI URL', 'Copier URL Web UI'),
                    icon: const Icon(Icons.copy_outlined, size: 18),
                    onPressed: () => _copySnack('Web UI URL', localWebUiUrl),
                  ),
                ),
                const Divider(height: 14),
                Text(
                  context.tr(
                    'Auto-reconnect watchdog (optional):',
                    'Pont auto-reconnecté (optionnel) :',
                  ),
                  style: theme.textTheme.bodySmall,
                ),
                const SizedBox(height: 4),
                SelectableText(
                  usbWatchCmd,
                  style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
                ),
                const SizedBox(height: 8),
                OutlinedButton.icon(
                  key: const Key('host_copy_usb_cmd'),
                  onPressed: () => _copySnack(
                    context.tr('USB bridge command', 'Commande pont USB'),
                    usbWatchCmd,
                  ),
                  icon: const Icon(Icons.copy_rounded, size: 16),
                  label: Text(
                    context.tr('Copy watchdog command', 'Copier commande watchdog'),
                  ),
                ),
              ],
            ),
          ),
        ),
      ] else ...[
        Material(
          color: cardBg,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
            side: BorderSide(
              color: bridge.btEnabled
                  ? accent.withValues(alpha: 0.45)
                  : theme.dividerColor.withValues(alpha: 0.65),
            ),
          ),
          clipBehavior: Clip.antiAlias,
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
            child: SwitchListTile.adaptive(
              key: const Key('host_bt_switch'),
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: Text(
                context.tr('Bluetooth Bridge', 'Pont Bluetooth'),
                style: const TextStyle(fontWeight: FontWeight.w700),
              ),
              subtitle: Text(
                bridge.btEnabled
                    ? (bridge.btPeerName != null
                        ? context.tr(
                            'Connected: ${bridge.btPeerName}',
                            'Connecté : ${bridge.btPeerName}',
                          )
                        : context.tr(
                            'Classic SPP + BLE ready · Visible to PC & Tablet',
                            'SPP Classique + BLE prêt · PC & Tablette',
                          ))
                    : context.tr(
                        'Low-battery Classic SPP + BLE · Direct device link',
                        'SPP Classique + BLE basse conso · Liaison directe',
                      ),
                style: theme.textTheme.bodySmall,
              ),
              value: bridge.btEnabled,
              onChanged: _togglingBt ? null : _toggleHostBluetooth,
            ),
          ),
        ),
        const SizedBox(height: 8),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: [
            FilledButton.tonalIcon(
              key: const Key('host_bt_discoverable_btn'),
              onPressed: _requestingDiscoverable ? null : _requestBtDiscoverable,
              icon: const Icon(Icons.bluetooth_searching_rounded, size: 17),
              label: Text(
                context.tr(
                  'Make visible (Pair PC)',
                  'Rendre visible (Appairer PC)',
                ),
              ),
            ),
            if (bridge.btSupported && !bridge.btAdapterOn)
              OutlinedButton.icon(
                key: const Key('host_bt_enable_btn'),
                onPressed: _vm.requestEnableBluetooth,
                icon: const Icon(Icons.bluetooth_rounded, size: 16),
                label: Text(
                  context.tr('Turn on Bluetooth', 'Activer Bluetooth'),
                ),
              ),
          ],
        ),
        if (bridge.btError != null) ...[
          const SizedBox(height: 6),
          Row(
            children: [
              Expanded(
                child: Text(
                  bridge.btError!,
                  style: TextStyle(
                    color: theme.colorScheme.error,
                    fontSize: 12,
                  ),
                ),
              ),
              TextButton(
                onPressed: _vm.openBluetoothSettings,
                child: Text(context.tr('Settings', 'Réglages')),
              ),
            ],
          ),
        ],
        const SizedBox(height: 8),
        Container(
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: cardBg,
            borderRadius: BorderRadius.circular(14),
            border: Border.all(
              color: theme.dividerColor.withValues(alpha: 0.65),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                context.tr(
                  '1. Tap "Make visible (Pair PC)" & pair in PC Bluetooth settings.\n'
                  '2. Turn ON Bluetooth Bridge above.\n'
                  '3. Run the PC bridge, then open http://127.0.0.1:8080/ (Web UI) or /v1 (API):',
                  '1. Touchez « Rendre visible (Appairer PC) » et appairez sur le PC.\n'
                  '2. Activez le Pont Bluetooth ci-dessus.\n'
                  '3. Lancez le pont PC, puis ouvrez http://127.0.0.1:8080/ (Web UI) ou /v1 (API) :',
                ),
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: 8),
              const SelectableText(
                '$btCmd\n# Windows / macOS:\n$serialCmd',
                style: TextStyle(fontFamily: 'monospace', fontSize: 12),
              ),
              const SizedBox(height: 10),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  FilledButton.icon(
                    key: const Key('host_copy_pc_cmd'),
                    onPressed: () => _copySnack(
                      context.tr('Linux BT command', 'Commande BT Linux'),
                      btCmd,
                    ),
                    icon: const Icon(Icons.copy_rounded, size: 17),
                    label: Text(
                      context.tr('Copy Linux cmd', 'Copier cmd Linux'),
                    ),
                  ),
                  FilledButton.tonalIcon(
                    key: const Key('host_copy_serial_cmd'),
                    onPressed: () => _copySnack(
                      context.tr('Win/Mac serial command', 'Commande Win/Mac'),
                      serialCmd,
                    ),
                    icon: const Icon(Icons.usb_rounded, size: 16),
                    label: Text(
                      context.tr('Win / macOS', 'Win / macOS'),
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
        if (bridge.btEnabled) ...[
          const SizedBox(height: 10),
          Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: cardBg,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(
                color: theme.dividerColor.withValues(alpha: 0.7),
              ),
            ),
            child: Column(
              children: [
                QrCodeView(data: btPairingQr, size: 156),
                const SizedBox(height: 8),
                Text(
                  context.tr(
                    'Scan from a Tarkh tablet or second phone',
                    'Scanner depuis une tablette Tarkh',
                  ),
                  textAlign: TextAlign.center,
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
            ),
          ),
        ],
      ],

      const SizedBox(height: 10),
      OutlinedButton.icon(
        key: const Key('host_open_api_tab_btn'),
        onPressed: () {
          HapticFeedback.selectionClick();
          setState(() => _hubTab = EngineHubTab.api);
        },
        icon: const Icon(Icons.api_rounded, size: 17),
        label: Text(
          context.tr(
            'API tab · Bearer key, Hermes, Pi, OpenCode, curl',
            'Onglet API · Clé Bearer, Hermes, Pi, OpenCode, curl',
          ),
        ),
      ),
    ];
  }

  /// Swiss-Monochrome Wi-Fi / LAN access panel shared between Connect PC and API tabs.
  List<Widget> _wifiLanPanel(
    BuildContext context, {
    required Key switchKey,
    required Color cardBg,
    required Color accent,
  }) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final warnColor = qc?.warn ?? theme.colorScheme.error;
    final bridge = _vm.remoteBridge;
    final lanIp = bridge.wifiHost ?? bridge.lanIp;
    final effectivePort = bridge.effectiveLanPort;
    final lanBaseUrl = lanIp != null && lanIp.isNotEmpty
        ? 'http://$lanIp:$effectivePort/v1'
        : null;
    final activeLanToken = _vm.activeLanToken;
    final curlCmd = LanAccessPolicy.buildCurlExample(
      baseUrl: lanBaseUrl ?? 'http://<phone-lan-ip>:$effectivePort/v1',
      bearerToken: activeLanToken ?? '<YOUR_LAN_TOKEN>',
    );
    final lanTokens = bridge.pairedClients.where((p) => p.isLanToken).toList();
    final totalAllowedTokens = bridge.pairedClientsCount;
    final thermalStatus = _vm.memory?.thermalStatus ?? 0;

    return [
      // 1. Opt-in LAN toggle + bind status card
      Material(
        color: cardBg,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: BorderSide(
            color: bridge.wifiEnabled
                ? accent.withValues(alpha: 0.50)
                : theme.dividerColor.withValues(alpha: 0.65),
          ),
        ),
        clipBehavior: Clip.antiAlias,
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              SwitchListTile.adaptive(
                key: switchKey,
                dense: true,
                contentPadding: EdgeInsets.zero,
                title: Text(
                  context.tr(
                    'Allow Wi-Fi / LAN access',
                    'Autoriser l’accès Wi-Fi / LAN',
                  ),
                  style: const TextStyle(fontWeight: FontWeight.w700),
                ),
                subtitle: Text(
                  bridge.wifiEnabled
                      ? context.tr(
                          'Bound to ${bridge.wifiBindHost}:$effectivePort · Bearer token required',
                          'Écoute sur ${bridge.wifiBindHost}:$effectivePort · Jeton Bearer requis',
                        )
                      : context.tr(
                          'Off by default (127.0.0.1 loopback only). Enable for same-network LAN tools.',
                          'Désactivé par défaut (127.0.0.1 uniquement). Activez pour vos outils sur le LAN.',
                        ),
                  style: theme.textTheme.bodySmall,
                ),
                value: bridge.wifiEnabled,
                onChanged: _togglingWifi ? null : _toggleHostWifi,
              ),
              if (bridge.wifiError != null) ...[
                const SizedBox(height: 6),
                Text(
                  bridge.wifiError!,
                  key: const Key('wifi_lan_error_text'),
                  style: TextStyle(
                    color: theme.colorScheme.error,
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
              if (bridge.wifiEnabled) ...[
                const SizedBox(height: 8),
                // Explicit LAN security banner
                Container(
                  key: const Key('wifi_lan_security_banner'),
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: warnColor.withValues(alpha: 0.08),
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(
                      color: warnColor.withValues(alpha: 0.35),
                    ),
                  ),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Icon(Icons.shield_outlined, size: 16, color: warnColor),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          context.tr(
                            'LAN access is active over plain HTTP. Other devices on this Wi-Fi network can reach :$effectivePort if they have a valid Bearer token (and pass any IP allowlist). Do not expose directly to the public internet without HTTPS or a reverse proxy.',
                            'Accès LAN actif en HTTP local. Les appareils de ce réseau Wi-Fi peuvent joindre :$effectivePort avec un jeton Bearer valide (et selon la liste blanche IP). Ne jamais exposer sur Internet sans HTTPS ou proxy inverse.',
                          ),
                          style: theme.textTheme.bodySmall?.copyWith(
                            fontSize: 12,
                            height: 1.35,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ],
              const Divider(height: 18),
              // Live LAN IPv4 + Endpoint + Telemetry
              Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          context.tr(
                            'LAN OpenAI Base URL',
                            'Adresse API OpenAI LAN',
                          ),
                          style: const TextStyle(
                            fontSize: 12.5,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        const SizedBox(height: 2),
                        SelectableText(
                          key: const Key('wifi_lan_base_url_text'),
                          lanBaseUrl ??
                              context.tr(
                                'No Wi-Fi / LAN IPv4 detected (connect to Wi-Fi or Hotspot)',
                                'Aucune IPv4 Wi-Fi / LAN détectée (connectez le Wi-Fi ou partage)',
                              ),
                          style: TextStyle(
                            fontFamily: lanBaseUrl != null ? 'monospace' : null,
                            fontSize: 12,
                            fontWeight: lanBaseUrl != null
                                ? FontWeight.w600
                                : FontWeight.w400,
                            color: lanBaseUrl != null
                                ? theme.colorScheme.onSurface
                                : warnColor,
                          ),
                        ),
                      ],
                    ),
                  ),
                  IconButton(
                    key: const Key('wifi_refresh_ip_btn'),
                    visualDensity: VisualDensity.compact,
                    tooltip: context.tr('Refresh LAN IP', 'Actualiser l’IP LAN'),
                    icon: const Icon(Icons.refresh_rounded, size: 18),
                    onPressed: () => unawaited(_vm.bridgeStatus()),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 6,
                runSpacing: 6,
                children: [
                  _lanTelemetryPill(
                    context,
                    key: const Key('wifi_bind_badge'),
                    label: bridge.wifiEnabled
                        ? 'Bind ${bridge.wifiBindHost}:$effectivePort'
                        : 'Bind 127.0.0.1:${bridge.effectiveUsbPort}',
                    active: bridge.wifiEnabled,
                    accent: accent,
                  ),
                  if (bridge.wifiEnabled) ...[
                    _lanTelemetryPill(
                      context,
                      key: const Key('wifi_clients_badge'),
                      label: context.tr(
                        '${bridge.wifiClients} active',
                        '${bridge.wifiClients} actif(s)',
                      ),
                      active: bridge.wifiClients > 0,
                      accent: accent,
                    ),
                    _lanTelemetryPill(
                      context,
                      key: const Key('wifi_requests_badge'),
                      label: context.tr(
                        '${bridge.wifiRequestsTotal} reqs',
                        '${bridge.wifiRequestsTotal} req.',
                      ),
                      active: false,
                      accent: accent,
                    ),
                    if (bridge.wifiBlockedRequests > 0)
                      _lanTelemetryPill(
                        context,
                        key: const Key('wifi_blocked_badge'),
                        label: context.tr(
                          '${bridge.wifiBlockedRequests} blocked',
                          '${bridge.wifiBlockedRequests} bloqué(s)',
                        ),
                        active: false,
                        accent: warnColor,
                        forceTint: warnColor,
                      ),
                  ],
                  if (thermalStatus >= 2)
                    _lanTelemetryPill(
                      context,
                      label: context.tr(
                        'Thermal guard active',
                        'Protection thermique active',
                      ),
                      active: false,
                      accent: warnColor,
                      forceTint: warnColor,
                    ),
                ],
              ),
              if (bridge.wifiEnabled) ...[
                const SizedBox(height: 10),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    FilledButton.icon(
                      key: const Key('wifi_copy_base_url_btn'),
                      onPressed: lanBaseUrl == null
                          ? null
                          : () => _copySnack('LAN Base URL', lanBaseUrl),
                      icon: const Icon(Icons.copy_rounded, size: 16),
                      label: Text(
                        context.tr('Copy Base URL', 'Copier Base URL'),
                      ),
                    ),
                    FilledButton.tonalIcon(
                      key: const Key('wifi_copy_curl_btn'),
                      onPressed: () => _copySnack('LAN curl', curlCmd),
                      icon: const Icon(Icons.terminal_rounded, size: 16),
                      label: Text(
                        context.tr('Copy curl example', 'Copier exemple curl'),
                      ),
                    ),
                  ],
                ),
              ],
              const SizedBox(height: 6),
              SwitchListTile.adaptive(
                key: const Key('wifi_keep_awake_switch'),
                dense: true,
                contentPadding: EdgeInsets.zero,
                value: _vm.keepScreenAwakeForServer,
                onChanged: _vm.setKeepScreenAwakeForServer,
                title: Text(
                  context.tr(
                    'Keep screen awake (full speed)',
                    'Garder l’écran actif (pleine vitesse)',
                  ),
                  style: const TextStyle(
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                subtitle: Text(
                  context.tr(
                    'Prevents Android from throttling big CPU cores while serving LAN requests.',
                    'Empêche Android de brider les gros cœurs CPU pendant les requêtes LAN.',
                  ),
                  style: theme.textTheme.bodySmall,
                ),
              ),
            ],
          ),
        ),
      ),
      const SizedBox(height: 10),

      // 2. Mandatory Bearer Token Management card (PairedClientStore backed)
      Material(
        color: cardBg,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: BorderSide(
            color: totalAllowedTokens == 0 && bridge.wifiEnabled
                ? warnColor.withValues(alpha: 0.55)
                : theme.dividerColor.withValues(alpha: 0.65),
          ),
        ),
        clipBehavior: Clip.antiAlias,
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  Icon(
                    Icons.vpn_key_outlined,
                    size: 18,
                    color: totalAllowedTokens > 0 ? accent : warnColor,
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      context.tr(
                        'LAN Bearer Token (Required)',
                        'Jeton Bearer LAN (Obligatoire)',
                      ),
                      style: const TextStyle(fontWeight: FontWeight.w700),
                    ),
                  ),
                  Text(
                    totalAllowedTokens > 0
                        ? context.tr(
                            '$totalAllowedTokens active',
                            '$totalAllowedTokens actif(s)',
                          )
                        : context.tr('No token', 'Aucun jeton'),
                    style: TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 12,
                      fontWeight: FontWeight.w700,
                      color: totalAllowedTokens > 0 ? accent : warnColor,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              Text(
                context.tr(
                  'Every non-loopback LAN request must send Authorization: Bearer <token> (missing or invalid tokens return 401). Tokens are stored as SHA-256 hashes; rotating or revoking takes effect immediately without reloading the model.',
                  'Chaque requête LAN exige Authorization: Bearer <jeton> (401 sinon). Les jetons sont stockés en hash SHA-256 ; le renouvellement ou la révocation est immédiat sans recharger le modèle.',
                ),
                style: theme.textTheme.bodySmall,
              ),
              if (activeLanToken != null) ...[
                const SizedBox(height: 8),
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 10,
                    vertical: 6,
                  ),
                  decoration: BoxDecoration(
                    color: qc?.surfaceMuted ?? theme.colorScheme.surfaceContainer,
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(
                      color: theme.dividerColor.withValues(alpha: 0.65),
                    ),
                  ),
                  child: Row(
                    children: [
                      Expanded(
                        child: SelectableText(
                          key: const Key('wifi_active_token_text'),
                          _showLanToken
                              ? activeLanToken
                              : '••••••••${activeLanToken.length > 6 ? activeLanToken.substring(activeLanToken.length - 6) : ''}',
                          style: const TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ),
                      IconButton(
                        key: const Key('wifi_toggle_token_vis_btn'),
                        visualDensity: VisualDensity.compact,
                        tooltip: context.tr(
                          'Show or hide LAN token',
                          'Afficher ou masquer le jeton LAN',
                        ),
                        icon: Icon(
                          _showLanToken
                              ? Icons.visibility_off_outlined
                              : Icons.visibility_outlined,
                          size: 18,
                        ),
                        onPressed: () =>
                            setState(() => _showLanToken = !_showLanToken),
                      ),
                      IconButton(
                        key: const Key('wifi_copy_token_btn'),
                        visualDensity: VisualDensity.compact,
                        tooltip: context.tr(
                          'Copy LAN token',
                          'Copier le jeton LAN',
                        ),
                        icon: const Icon(Icons.copy_outlined, size: 18),
                        onPressed: () =>
                            _copySnack('LAN Bearer token', activeLanToken),
                      ),
                    ],
                  ),
                ),
              ] else if (lanTokens.isNotEmpty) ...[
                const SizedBox(height: 6),
                Text(
                  context.tr(
                    'Existing LAN token hash saved (${bridge.lanTokenHint != null ? 'ending ...${bridge.lanTokenHint}' : '${lanTokens.length} active'}). Tap Rotate to mint and reveal a fresh token, or Generate to add another.',
                    'Jeton LAN enregistré en hash (${bridge.lanTokenHint != null ? 'finissant par ...${bridge.lanTokenHint}' : '${lanTokens.length} actif(s)'}). Touchez Renouveler pour générer un nouveau jeton visible.',
                  ),
                  style: theme.textTheme.bodySmall,
                ),
              ],
              const SizedBox(height: 10),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  FilledButton.tonalIcon(
                    key: const Key('wifi_generate_token_btn'),
                    onPressed: _mutatingLanToken
                        ? null
                        : () => _generateLanToken(rotate: false),
                    icon: const Icon(Icons.add_rounded, size: 16),
                    label: Text(context.tr('Generate', 'Générer')),
                  ),
                  OutlinedButton.icon(
                    key: const Key('wifi_rotate_token_btn'),
                    onPressed: _mutatingLanToken
                        ? null
                        : () => _generateLanToken(rotate: true),
                    icon: const Icon(Icons.refresh_rounded, size: 16),
                    label: Text(context.tr('Rotate', 'Renouveler')),
                  ),
                  OutlinedButton.icon(
                    key: const Key('wifi_revoke_tokens_btn'),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: theme.colorScheme.error,
                    ),
                    onPressed: _mutatingLanToken || lanTokens.isEmpty
                        ? null
                        : _revokeLanTokens,
                    icon: const Icon(Icons.link_off_rounded, size: 16),
                    label: Text(context.tr('Revoke LAN', 'Révoquer LAN')),
                  ),
                ],
              ),
              if (bridge.pairedClients.isNotEmpty) ...[
                const Divider(height: 18),
                for (final pc in bridge.pairedClients)
                  Padding(
                    padding: const EdgeInsets.only(bottom: 4),
                    child: Row(
                      children: [
                        Icon(
                          pc.isLanToken
                              ? Icons.wifi_rounded
                              : Icons.laptop_mac_rounded,
                          size: 15,
                          color: accent,
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                pc.clientName,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: const TextStyle(
                                  fontSize: 12.5,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                              if (pc.lastUsedAtMs > 0 || pc.createdAtMs > 0)
                                Text(
                                  _formatPairedTimestamp(
                                    context,
                                    createdAtMs: pc.createdAtMs,
                                    lastUsedAtMs: pc.lastUsedAtMs,
                                  ),
                                  style: TextStyle(
                                    fontSize: 11.5,
                                    color: theme.colorScheme.onSurfaceVariant,
                                  ),
                                ),
                            ],
                          ),
                        ),
                        TextButton(
                          key: Key('wifi_revoke_client_${pc.id}'),
                          style: TextButton.styleFrom(
                            foregroundColor: theme.colorScheme.error,
                            visualDensity: VisualDensity.compact,
                          ),
                          onPressed: () async {
                            await _vm.revokePairedClient(
                              pc.id,
                              clientName: pc.clientName,
                            );
                            if (!context.mounted) return;
                            showTarkhToast(
                              context,
                              context.tr(
                                'Revoked ${pc.clientName}.',
                                '${pc.clientName} révoqué.',
                              ),
                            );
                          },
                          child: Text(context.tr('Revoke', 'Révoquer')),
                        ),
                      ],
                    ),
                  ),
              ],
            ],
          ),
        ),
      ),
      const SizedBox(height: 10),

      // 3. Port & Optional IP Allowlist card
      Material(
        color: cardBg,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: BorderSide(
            color: theme.dividerColor.withValues(alpha: 0.65),
          ),
        ),
        clipBehavior: Clip.antiAlias,
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  const Icon(Icons.tune_rounded, size: 17),
                  const SizedBox(width: 8),
                  Text(
                    context.tr(
                      'Port & Optional IP Allowlist',
                      'Port & liste blanche IP (optionnel)',
                    ),
                    style: const TextStyle(fontWeight: FontWeight.w700),
                  ),
                ],
              ),
              const SizedBox(height: 10),
              TextField(
                key: const Key('wifi_port_field'),
                controller: _lanPortCtrl,
                keyboardType: TextInputType.number,
                inputFormatters: [FilteringTextInputFormatter.digitsOnly],
                onChanged: (_) {
                  _lanFieldsDirty = true;
                  if (_lanConfigValidationError != null) {
                    setState(() => _lanConfigValidationError = null);
                  }
                },
                decoration: InputDecoration(
                  isDense: true,
                  labelText: context.tr(
                    'LAN Port (1024-65535)',
                    'Port LAN (1024-65535)',
                  ),
                  hintText: '8080',
                ),
              ),
              const SizedBox(height: 10),
              TextField(
                key: const Key('wifi_allowlist_field'),
                controller: _lanAllowlistCtrl,
                minLines: 1,
                maxLines: 2,
                onChanged: (_) {
                  _lanFieldsDirty = true;
                  if (_lanConfigValidationError != null) {
                    setState(() => _lanConfigValidationError = null);
                  }
                },
                decoration: InputDecoration(
                  isDense: true,
                  labelText: context.tr(
                    'Allowed LAN IPs / CIDRs (optional)',
                    'IP / CIDR LAN autorisés (optionnel)',
                  ),
                  hintText: '192.168.1.42, 192.168.1.0/24',
                  helperText: context.tr(
                    'Empty = any LAN IP with a valid Bearer token. Others get 403 Forbidden.',
                    'Vide = toute IP LAN avec jeton Bearer valide. Sinon 403 Forbidden.',
                  ),
                  helperMaxLines: 2,
                ),
              ),
              if (_lanConfigValidationError != null) ...[
                const SizedBox(height: 6),
                Text(
                  _lanConfigValidationError!,
                  key: const Key('wifi_config_validation_error'),
                  style: TextStyle(
                    color: theme.colorScheme.error,
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
              const SizedBox(height: 10),
              Align(
                alignment: Alignment.centerLeft,
                child: FilledButton.tonalIcon(
                  key: const Key('wifi_apply_config_btn'),
                  onPressed: _applyingLanConfig ? null : _applyLanConfig,
                  icon: const Icon(Icons.check_rounded, size: 16),
                  label: Text(
                    context.tr('Apply LAN settings', 'Appliquer réglages LAN'),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    ];
  }

  Widget _lanTelemetryPill(
    BuildContext context, {
    Key? key,
    required String label,
    required bool active,
    required Color accent,
    Color? forceTint,
  }) {
    final theme = Theme.of(context);
    final tint = forceTint ?? (active ? accent : theme.colorScheme.onSurfaceVariant);
    return Container(
      key: key,
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
      decoration: BoxDecoration(
        color: tint.withValues(alpha: active || forceTint != null ? 0.13 : 0.08),
        borderRadius: BorderRadius.circular(999),
        border: Border.all(
          color: tint.withValues(alpha: active || forceTint != null ? 0.35 : 0.18),
        ),
      ),
      child: Text(
        label,
        style: TextStyle(
          fontFamily: 'monospace',
          fontSize: 11.5,
          fontWeight: FontWeight.w600,
          color: tint,
        ),
      ),
    );
  }

  /// Dedicated OpenAI-compatible API tab for external agents (Hermes, Pi, OpenCode, curl)
  /// over either USB-C or Bluetooth — zero buried developer accordions.
  List<Widget> _apiTab(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    final accent = qc?.okBright ?? theme.colorScheme.primary;
    final cardBg = qc?.surfaceMuted ?? theme.colorScheme.surfaceContainerLow;
    final bridge = _vm.remoteBridge;
    final session = _vm.usbSession;

    if (session == null) {
      return [
        Container(
          padding: const EdgeInsets.all(14),
          decoration: BoxDecoration(
            color: cardBg,
            borderRadius: BorderRadius.circular(14),
            border: Border.all(
              color: theme.dividerColor.withValues(alpha: 0.7),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  const Icon(Icons.api_rounded, size: 20),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      context.tr(
                        'Load a model to expose your OpenAI API',
                        'Chargez un modèle pour exposer votre API OpenAI',
                      ),
                      style: const TextStyle(fontWeight: FontWeight.w700),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              Text(
                context.tr(
                  'Connect Hermes, Pi, OpenCode, Cline, or any OpenAI client directly to your phone over USB-C, opt-in Wi-Fi / LAN, or Bluetooth with Bearer authentication.',
                  'Connectez Hermes, Pi, OpenCode, Cline ou tout client OpenAI à votre téléphone en USB-C, Wi-Fi / LAN optionnel ou Bluetooth avec authentification Bearer.',
                ),
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: 10),
              FilledButton.icon(
                onPressed: () => setState(() => _hubTab = EngineHubTab.models),
                icon: const Icon(Icons.memory_rounded, size: 17),
                label: Text(context.tr('Choose a model', 'Choisir un modèle')),
              ),
            ],
          ),
        ),
      ];
    }

    final usbPort = bridge.usbPort > 0 ? bridge.usbPort : session.port;
    final key = session.key;
    final hasPendingKey =
        _pendingRotatedKey != null && _pendingRotatedKey != session.key;
    final isBt = _hostTransport == _HostTransport.bluetooth;
    final isWifi = _hostTransport == _HostTransport.wifi;
    final lanIp = bridge.wifiHost ?? bridge.lanIp;
    final lanPort = bridge.effectiveLanPort;
    final activeEndpoint = isWifi
        ? (lanIp != null && lanIp.isNotEmpty
              ? 'http://$lanIp:$lanPort/v1'
              : 'http://<phone-lan-ip>:$lanPort/v1')
        : 'http://127.0.0.1:8080/v1';
    final effectiveSnippetKey = isWifi
        ? (_vm.activeLanToken ?? '<YOUR_LAN_TOKEN>')
        : key;
    final transportLabel = isWifi
        ? 'Wi-Fi / LAN'
        : (isBt ? 'Bluetooth' : 'USB-C');
    final adbCmd = 'adb -d forward tcp:8080 tcp:$usbPort';
    const btCmd = 'python3 bin/tarkh-bridge.py --bt auto --port 8080';

    return [
      // Hero API status card
      Container(
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: cardBg,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: accent.withValues(alpha: 0.45)),
        ),
        child: Row(
          children: [
            Container(
              width: 9,
              height: 9,
              decoration: BoxDecoration(color: accent, shape: BoxShape.circle),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    context.tr(
                      'OpenAI API ready · ${_vm.announcedModel}',
                      'API OpenAI prête · ${_vm.announcedModel}',
                    ),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(fontWeight: FontWeight.w700),
                  ),
                  Text(
                    isWifi
                        ? (bridge.wifiEnabled
                              ? context.tr(
                                  'Wi-Fi / LAN (${bridge.wifiBindHost}:$lanPort) → $activeEndpoint · Bearer auth',
                                  'Wi-Fi / LAN (${bridge.wifiBindHost}:$lanPort) → $activeEndpoint · Jeton Bearer',
                                )
                              : context.tr(
                                  'Wi-Fi / LAN OFF (127.0.0.1 loopback only)',
                                  'Wi-Fi / LAN désactivé (127.0.0.1 uniquement)',
                                ))
                        : isBt
                        ? context.tr(
                            'Bluetooth → $activeEndpoint · Bearer auth',
                            'Bluetooth → $activeEndpoint · Jeton Bearer',
                          )
                        : context.tr(
                            'USB-C :$usbPort → $activeEndpoint · Bearer auth',
                            'USB-C :$usbPort → $activeEndpoint · Jeton Bearer',
                          ),
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontFamily: 'monospace',
                      fontSize: 12,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
      const SizedBox(height: 10),

      // Transport switch: USB-C | Wi-Fi / LAN | Bluetooth
      Container(
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          color: qc?.surfaceMuted ?? theme.colorScheme.surfaceContainer,
          borderRadius: BorderRadius.circular(10),
        ),
        child: Row(
          children: [
            _pillTab(
              key: const Key('api_transport_usb'),
              label: 'USB-C',
              selected: _hostTransport == _HostTransport.usb,
              isDark: isDark,
              dotColor: accent,
              onTap: () => setState(() => _hostTransport = _HostTransport.usb),
            ),
            _pillTab(
              key: const Key('api_transport_wifi'),
              label: 'Wi-Fi / LAN',
              selected: isWifi,
              isDark: isDark,
              dotColor: bridge.wifiEnabled ? accent : null,
              onTap: () {
                setState(() => _hostTransport = _HostTransport.wifi);
                if (_vm.nativeAvailable) unawaited(_vm.bridgeStatus());
              },
            ),
            _pillTab(
              key: const Key('api_transport_bt'),
              label: 'Bluetooth',
              selected: isBt,
              isDark: isDark,
              dotColor: bridge.btEnabled ? accent : null,
              onTap: () =>
                  setState(() => _hostTransport = _HostTransport.bluetooth),
            ),
          ],
        ),
      ),
      const SizedBox(height: 10),

      // Transport setup card (USB-C, Wi-Fi / LAN, or Bluetooth directly in the API tab)
      if (isWifi) ...[
        ..._wifiLanPanel(
          context,
          switchKey: const Key('api_wifi_switch'),
          cardBg: cardBg,
          accent: accent,
        ),
      ] else
      Material(
        color: cardBg,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: BorderSide(
            color: theme.dividerColor.withValues(alpha: 0.65),
          ),
        ),
        clipBehavior: Clip.antiAlias,
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
            if (!isBt) ...[
              ListTile(
                dense: true,
                contentPadding: EdgeInsets.zero,
                title: Text(
                  context.tr('1. Forward USB-C tunnel', '1. Ouvrir le tunnel USB-C'),
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
                subtitle: SelectableText(
                  adbCmd,
                  style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
                ),
                trailing: IconButton(
                  tooltip: context.tr('Copy ADB command', 'Copier la commande ADB'),
                  icon: const Icon(Icons.copy_outlined, size: 18),
                  onPressed: () => _copySnack('ADB', adbCmd),
                ),
              ),
              SwitchListTile.adaptive(
                dense: true,
                contentPadding: EdgeInsets.zero,
                value: _vm.keepScreenAwakeForServer,
                onChanged: _vm.setKeepScreenAwakeForServer,
                title: Text(
                  context.tr(
                    'Keep screen awake (top-app speed)',
                    'Garder l’écran actif (vitesse max)',
                  ),
                ),
              ),
            ] else ...[
              SwitchListTile.adaptive(
                key: const Key('api_bt_bridge_switch'),
                dense: true,
                contentPadding: EdgeInsets.zero,
                value: bridge.btEnabled,
                onChanged: _togglingBt ? null : _toggleHostBluetooth,
                title: Text(
                  context.tr('Bluetooth API Bridge', 'Pont API Bluetooth'),
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
                subtitle: Text(
                  bridge.btEnabled
                      ? context.tr(
                          'Active: pair PC then run bridge below',
                          'Actif : jumelez le PC puis lancez le pont',
                        )
                      : context.tr(
                          'Expose /v1 wirelessly for Hermes, Pi & OpenCode',
                          'Expose /v1 sans fil pour Hermes, Pi et OpenCode',
                        ),
                ),
              ),
              Wrap(
                spacing: 8,
                runSpacing: 6,
                children: [
                  OutlinedButton.icon(
                    onPressed: _requestingDiscoverable
                        ? null
                        : _requestBtDiscoverable,
                    icon: const Icon(Icons.bluetooth_searching_rounded, size: 17),
                    label: Text(
                      context.tr('Make visible (Pair PC)', 'Rendre visible'),
                    ),
                  ),
                  OutlinedButton.icon(
                    onPressed: () => _copySnack('Bluetooth Bridge', btCmd),
                    icon: const Icon(Icons.copy_outlined, size: 16),
                    label: Text(
                      context.tr('Copy BT bridge cmd', 'Copier commande BT'),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              SelectableText(
                btCmd,
                style: const TextStyle(fontFamily: 'monospace', fontSize: 11.5),
              ),
            ],
          ],
        ),
      ),
      ),
      const SizedBox(height: 10),

      // Credentials & Endpoint card (always visible!)
      Material(
        color: cardBg,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: BorderSide(
            color: theme.dividerColor.withValues(alpha: 0.65),
          ),
        ),
        clipBehavior: Clip.antiAlias,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
            if (!isWifi && hasPendingKey)
              Container(
                margin: const EdgeInsets.only(bottom: 8),
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
                decoration: BoxDecoration(
                  color: theme.colorScheme.surfaceContainerHighest.withValues(
                    alpha: 0.45,
                  ),
                  borderRadius: BorderRadius.circular(10),
                ),
                child: Row(
                  children: [
                    Expanded(
                      child: Text(
                        context.tr(
                          'New API key queued: reload model to activate.',
                          'Nouvelle clé prête : rechargez le modèle pour l’activer.',
                        ),
                        style: theme.textTheme.bodySmall,
                      ),
                    ),
                    if (_vm.localModel != null)
                      TextButton(
                        onPressed: _vm.isLoading
                            ? null
                            : () => _vm.loadModel(_vm.localModel!),
                        child: Text(context.tr('Reload', 'Recharger')),
                      ),
                  ],
                ),
              ),
            ListTile(
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: Text(context.tr('OpenAI Base URL', 'Adresse API OpenAI')),
              subtitle: SelectableText(
                activeEndpoint,
                style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
              ),
              trailing: IconButton(
                tooltip: context.tr('Copy Base URL', 'Copier l’adresse'),
                icon: const Icon(Icons.copy_outlined, size: 18),
                onPressed: () => _copySnack('Base URL', activeEndpoint),
              ),
            ),
            if (!isWifi)
            ListTile(
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: Text(context.tr('Bearer API key', 'Clé API Bearer')),
              subtitle: SelectableText(
                _showApiKey
                    ? key
                    : '••••••••${key.length > 6 ? key.substring(key.length - 6) : ''}',
                style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
              ),
              trailing: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  IconButton(
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints.tightFor(
                      width: 34,
                      height: 34,
                    ),
                    tooltip: context.tr('Rotate API key', 'Renouveler la clé'),
                    icon: const Icon(Icons.refresh_rounded, size: 18),
                    onPressed: _rotatingKey ? null : _rotateHostKey,
                  ),
                  IconButton(
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints.tightFor(
                      width: 34,
                      height: 34,
                    ),
                    tooltip: context.tr(
                      'Show or hide API key',
                      'Afficher ou masquer la clé',
                    ),
                    icon: Icon(
                      _showApiKey
                          ? Icons.visibility_off_outlined
                          : Icons.visibility_outlined,
                      size: 18,
                    ),
                    onPressed: () => setState(() => _showApiKey = !_showApiKey),
                  ),
                  IconButton(
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints.tightFor(
                      width: 34,
                      height: 34,
                    ),
                    tooltip: context.tr('Copy API key', 'Copier la clé'),
                    icon: const Icon(Icons.copy_outlined, size: 18),
                    onPressed: () => _copySnack('API key', key),
                  ),
                ],
              ),
            ),
            const Divider(height: 14),
            Text(
              context.tr(
                '1-Tap Agent Presets ($transportLabel)',
                'Configs 1-clic Agents ($transportLabel)',
              ),
              style: theme.textTheme.labelMedium?.copyWith(
                fontWeight: FontWeight.w700,
              ),
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 6,
              children: [
                ActionChip(
                  key: const Key('api_preset_hermes'),
                  avatar: const Icon(Icons.terminal_rounded, size: 16),
                  label: const Text('Hermes'),
                  onPressed: () => _copySnack(
                    'Hermes ($transportLabel)',
                    ChatViewModel.buildHermesSnippet(
                      baseUrl: activeEndpoint,
                      apiKey: effectiveSnippetKey,
                      bluetooth: isBt,
                      lan: isWifi,
                      tunnelCommand: isBt ? btCmd : adbCmd,
                    ),
                  ),
                ),
                ActionChip(
                  key: const Key('api_preset_pi'),
                  avatar: const Icon(Icons.code_rounded, size: 16),
                  label: const Text('Pi JSON'),
                  onPressed: () => _copySnack(
                    'Pi models.json',
                    ChatViewModel.buildPiConfigJson(
                      baseUrl: activeEndpoint,
                      apiKey: effectiveSnippetKey,
                      modelDisplayName: _vm.announcedModel,
                      contextLimit: _vm.loadedContextSize ?? 131072,
                    ),
                  ),
                ),
                ActionChip(
                  key: const Key('api_preset_opencode'),
                  avatar: const Icon(Icons.integration_instructions_outlined, size: 16),
                  label: const Text('OpenCode JSON'),
                  onPressed: () => _copySnack(
                    'OpenCode JSON',
                    ChatViewModel.buildOpenCodeConfigJson(
                      baseUrl: activeEndpoint,
                      apiKey: effectiveSnippetKey,
                      modelDisplayName: _vm.announcedModel,
                      contextLimit: _vm.loadedContextSize ?? 131072,
                    ),
                  ),
                ),
                ActionChip(
                  key: const Key('api_preset_env'),
                  label: const Text('Env'),
                  onPressed: () => _copySnack(
                    'Env',
                    'export OPENAI_BASE_URL="$activeEndpoint"\nexport OPENAI_API_KEY="$effectiveSnippetKey"\nexport OPENAI_MODEL="quanta-local"',
                  ),
                ),
                ActionChip(
                  key: const Key('api_preset_curl'),
                  label: const Text('curl'),
                  onPressed: () => _copySnack(
                    'curl',
                    LanAccessPolicy.buildCurlExample(
                      baseUrl: activeEndpoint,
                      bearerToken: effectiveSnippetKey,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 6),
          ],
        ),
      ),
      ),
    ];
  }

  List<Widget> _advancedTab(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    final busy =
        _vm.isLoading ||
        _vm.isImporting ||
        _vm.isBenchmarking ||
        _vm.bundleOpBusy;
    final companions = _vm.localFiles
        .where((file) => file.isCompanion)
        .toList();
    final projectors = _vm.localFiles
        .where((file) => file.isProjector)
        .toList();
    final dirs = _vm.modelDirectories;
    final thermalStatus = _vm.memory?.thermalStatus ?? 0;

    return [
      // Persisted Simple / Expert mode toggle (saved in PrefsStore)
      Container(
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          color: qc?.surfaceMuted ?? theme.colorScheme.surfaceContainer,
          borderRadius: BorderRadius.circular(10),
          border: Border.all(
            color: qc?.border ?? theme.dividerColor,
          ),
        ),
        child: Row(
          children: [
            _pillTab(
              key: const Key('advanced_mode_simple'),
              label: context.tr('Simple', 'Simple'),
              selected: !_expertMode,
              isDark: isDark,
              onTap: () {
                HapticFeedback.selectionClick();
                _vm.updateSettings(_vm.settings.copyWith(expertMode: false));
              },
            ),
            _pillTab(
              key: const Key('advanced_mode_expert'),
              label: context.tr('Expert', 'Expert'),
              selected: _expertMode,
              isDark: isDark,
              onTap: () {
                HapticFeedback.selectionClick();
                _vm.updateSettings(_vm.settings.copyWith(expertMode: true));
              },
            ),
          ],
        ),
      ),
      const SizedBox(height: 10),
      if (thermalStatus >= 2) ...[
        _thermalStatusBanner(context, thermalStatus, busy),
        const SizedBox(height: 8),
      ],
      AppUpdatesCard(viewModel: _vm),
      const SizedBox(height: 8),
      _memoryPanel(context),
      const SizedBox(height: 8),
      _powerThermalPanel(context, busy, expertMode: _expertMode),
      const SizedBox(height: 8),
      if (_expertMode) ...[
        _calibrationPanel(context, busy),
        const SizedBox(height: 8),
        if (dirs != null && dirs.dropFolder.isNotEmpty) ...[
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest.withValues(
                alpha: 0.45,
              ),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(
                color: theme.dividerColor.withValues(alpha: 0.5),
              ),
            ),
            child: Row(
              children: [
                const Icon(Icons.drive_file_move_outline, size: 18),
                const SizedBox(width: 8),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        context.tr(
                          'Zero-copy USB / Files drop folder',
                          'Dossier direct USB / Fichiers (0 copie)',
                        ),
                        style: const TextStyle(
                          fontSize: 12,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      Text(
                        dirs.dropFolder.replaceFirst('/storage/emulated/0', ''),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 12,
                        ),
                      ),
                    ],
                  ),
                ),
                IconButton(
                  visualDensity: VisualDensity.compact,
                  tooltip: context.tr('Copy folder path', 'Copier le chemin'),
                  icon: const Icon(Icons.copy_outlined, size: 17),
                  onPressed: () => _copySnack(
                    context.tr(
                      'Model folder path',
                      'Chemin du dossier modèles',
                    ),
                    dirs.dropFolder,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 8),
        ],
        if (companions.isNotEmpty)
          ExpansionTile(
            title: Text(
              context.tr(
                'Drafters & companions (${companions.length})',
                'Drafters & compagnons (${companions.length})',
              ),
            ),
            subtitle: Text(
              context.tr(
                'Auto-paired with matching models on load',
                'Associés automatiquement au chargement',
              ),
            ),
            children: [
              for (final file in companions)
                ListTile(
                  leading: const Icon(Icons.bolt_outlined),
                  title: Text(file.name),
                  subtitle: Text(file.sizeLabel(_vm.settings.language)),
                  trailing: IconButton(
                    tooltip: context.tr(
                      'Remove this companion',
                      'Retirer ce fichier compagnon',
                    ),
                    onPressed: busy ? null : () => _delete(file),
                    icon: const Icon(Icons.delete_outline),
                  ),
                ),
            ],
          ),
        if (projectors.isNotEmpty)
          ExpansionTile(
            title: Text(
              context.tr(
                'Vision projectors (${projectors.length})',
                'Projecteurs de vision (${projectors.length})',
              ),
            ),
            children: [
              for (final file in projectors)
                ListTile(
                  leading: const Icon(Icons.visibility_outlined),
                  title: Text(file.name),
                  subtitle: Text(file.sizeLabel(_vm.settings.language)),
                  trailing: IconButton(
                    tooltip: context.tr(
                      'Remove this projector',
                      'Retirer ce projecteur',
                    ),
                    onPressed: busy ? null : () => _delete(file),
                    icon: const Icon(Icons.delete_outline),
                  ),
                ),
            ],
          ),
      ],
      ExpansionTile(
        key: const Key('load_settings_tile'),
        title: Text(
          _expertMode
              ? context.tr('Load settings', 'Paramètres de chargement')
              : context.tr(
                  'Performance & memory',
                  'Performance et mémoire',
                ),
        ),
        subtitle: Text(
          context.tr(
            'Apply on the next load',
            'Appliqués au prochain chargement',
          ),
        ),
        children: [
          SwitchListTile(
            title: Text(
              _expertMode
                  ? context.tr(
                      'Simultaneous Hybrid CPU + Vulkan GPU',
                      'Mode hybride simultané CPU + GPU Vulkan',
                    )
                  : context.tr(
                      'Faster reading of long messages',
                      'Lecture accélérée des longs textes',
                    ),
            ),
            subtitle: Text(
              _expertMode
                  ? context.tr(
                      'Zero-penalty HOST_CACHED UMA: keeps ~20 tok/s CPU decode while running CPU + Adreno/Vulkan GPU in parallel during prefill (+37%).',
                      'HOST_CACHED sans perte : garde le décodage CPU (~20 tok/s) et exécute CPU + GPU Vulkan en simultané pendant le prefill (+37 %).',
                    )
                  : context.tr(
                      'Uses your phone’s graphics chip to read long documents faster.',
                      'Utilise la puce graphique du téléphone pour lire plus vite les longs documents.',
                    ),
            ),
            value: _vm.settings.useGpuPrefill,
            onChanged: busy
                ? null
                : (value) => _vm.updateSettings(
                    _vm.settings.copyWith(useGpuPrefill: value),
                  ),
          ),
          ..._contextCeilingControls(context, busy, expertMode: _expertMode),
          if (_expertMode) ...[
            SwitchListTile(
              key: const Key('expert_vk_decode_switch'),
              title: Text(
                context.tr(
                  'Vulkan GPU Decode (--vk-decode)',
                  'Décodage GPU Vulkan (--vk-decode)',
                ),
              ),
              subtitle: Text(
                context.tr(
                  'Experimental for .tarkh models: runs full-graph Vulkan GPU decode after a 2 ms 0-ULP canary, with automatic CPU fallback.',
                  'Expérimental pour les modèles .tarkh : exécute le décodage complet sur GPU Vulkan après un test 0-ULP de 2 ms, avec repli CPU automatique.',
                ),
              ),
              value: _vm.settings.useVkDecode,
              onChanged: busy
                  ? null
                  : (value) => _vm.updateSettings(
                      _vm.settings.copyWith(useVkDecode: value),
                    ),
            ),
            SwitchListTile(
              key: const Key('expert_long_context_turbo_switch'),
              title: Text(
                context.tr(
                  'Long-Context Turbo (128k ~10 tok/s · Approximate)',
                  'Turbo Long-Contexte (128k ~10 tok/s · Approximatif)',
                ),
              ),
              subtitle: Text(
                context.tr(
                  'Opt-in sparse mode for 32k–128k: Quest 4k exact bounding-box retrieval + Cold Q4_0 KV (-47% spill) + Dynamic MoE skip (K≥4). Leave OFF for 100% exact dense attention.',
                  'Mode sparse optionnel pour 32k–128k : Quest 4k (bounding-box exact) + KV Q4_0 froid (-47 % spill) + MoE skip dynamique (K≥4). Laisser désactivé pour une attention dense 100 % exacte.',
                ),
              ),
              value: _vm.settings.longContextTurbo,
              onChanged: busy
                  ? null
                  : (value) => _vm.updateSettings(
                      _vm.settings.copyWith(longContextTurbo: value),
                    ),
            ),
            _threadSetting(
              context,
              title: context.tr('Decode threads', 'Threads de décodage'),
              current: _vm.settings.threads,
              busy: busy,
              automatic: true,
              update: (value) => _vm.settings.copyWith(threads: value),
            ),
            _threadSetting(
              context,
              title: context.tr('Prefill threads', 'Threads de préremplissage'),
              current: _vm.settings.prefillThreads,
              busy: busy,
              automatic: true,
              update: (value) => _vm.settings.copyWith(prefillThreads: value),
            ),
            ListTile(
              title: Text(context.tr('KV cache format', 'Format du cache KV')),
              subtitle: Text(
                context.tr(
                  'Q8 saves memory. Q4 uses a smaller cache.',
                  'Q8 économise la mémoire. Q4 réduit encore le cache.',
                ),
              ),
              trailing: DropdownButton<KvCacheFormat>(
                value: _vm.settings.kvCacheFormat,
                items: const [
                  DropdownMenuItem(value: KvCacheFormat.f16, child: Text('FP16')),
                  DropdownMenuItem(value: KvCacheFormat.q8, child: Text('Q8')),
                  DropdownMenuItem(value: KvCacheFormat.q4, child: Text('Q4')),
                ],
                onChanged: busy
                    ? null
                    : (value) {
                        if (value != null) {
                          _vm.updateSettings(
                            _vm.settings.copyWith(kvCacheFormat: value),
                          );
                        }
                      },
              ),
            ),
            ListTile(
              title: Text(
                context.tr(
                  'Alphabet / language codec',
                  'Alphabet / langue du modèle',
                ),
              ),
              subtitle: Text(
                context.tr(
                  'Evicts unused script weights from RAM on the same GGUF (reload to apply).',
                  'Évince les alphabets inutilisés de la RAM sur le même GGUF (rechargez pour appliquer).',
                ),
              ),
              trailing: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 142),
                child: DropdownButton<String>(
                  isExpanded: true,
                  value: CodecProfile.presets.any(
                    (p) => p.spec == _vm.settings.codecSpec,
                  )
                      ? _vm.settings.codecSpec
                      : 'full',
                  items: CodecProfile.presets
                      .map(
                        (preset) => DropdownMenuItem<String>(
                          value: preset.spec,
                          child: Text(
                            context.tr(preset.labelEn, preset.labelFr),
                            overflow: TextOverflow.ellipsis,
                          ),
                        ),
                      )
                      .toList(),
                  onChanged: busy
                      ? null
                      : (value) {
                          if (value != null) {
                            _vm.updateSettings(
                              _vm.settings.copyWith(codecSpec: value),
                            );
                          }
                        },
                ),
              ),
            ),
            ListTile(
              title: Text(
                context.tr(
                  'RAM reservation (Priority mode)',
                  'Réservation RAM (Mode prioritaire)',
                ),
              ),
              subtitle: Text(
                context.tr(
                  'Pins hot model weights in protected anonymous RAM so Android/OneUI stops evicting them to flash (reload to apply).',
                  'Épingle les poids chauds en RAM anonyme protégée pour empêcher Android/OneUI de les évincer vers le flash (rechargez pour appliquer).',
                ),
              ),
              trailing: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 142),
                child: DropdownButton<int>(
                  isExpanded: true,
                  value: const [-1, 0, 2, 3, 4, 5, 6, 8].contains(
                    _vm.settings.ramReserveGib,
                  )
                      ? _vm.settings.ramReserveGib
                      : -1,
                  items: [
                    DropdownMenuItem<int>(
                      value: -1,
                      child: Text(
                        context.tr('Auto (zero-swap)', 'Auto (zéro swap)'),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    DropdownMenuItem<int>(
                      value: 0,
                      child: Text(
                        context.tr('Off (OS mmap)', 'Désactivé (mmap)'),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    for (final gib in const [2, 3, 4, 5, 6, 8])
                      DropdownMenuItem<int>(
                        value: gib,
                        child: Text(
                          '$gib ${context.tr('GiB', 'Gio')}',
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                  ],
                  onChanged: busy
                      ? null
                      : (value) {
                          if (value != null) {
                            _vm.updateSettings(
                              _vm.settings.copyWith(ramReserveGib: value),
                            );
                          }
                        },
                ),
              ),
            ),
          ],
          if (_vm.localModel != null &&
              _vm.connectionState == EngineConnectionState.connected)
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 4, 16, 12),
              child: FilledButton.tonalIcon(
                onPressed: busy ? null : () => _vm.loadModel(_vm.localModel!),
                icon: const Icon(Icons.refresh_rounded, size: 17),
                label: Text(
                  context.tr('Reload model now', 'Recharger le modèle'),
                ),
              ),
            ),
        ],
      ),
    ];
  }

  Widget _thermalStatusBanner(
    BuildContext context,
    int thermalStatus,
    bool busy,
  ) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isSevere = thermalStatus >= 3;
    final tint = isSevere
        ? theme.colorScheme.error
        : (qc?.warn ?? theme.colorScheme.error);
    return Semantics(
      liveRegion: true,
      child: Container(
        key: const Key('thermal_status_banner'),
        padding: const EdgeInsets.fromLTRB(12, 10, 10, 10),
        decoration: BoxDecoration(
          color: tint.withValues(alpha: 0.10),
          borderRadius: BorderRadius.circular(12),
          border: Border.all(color: tint.withValues(alpha: 0.45)),
        ),
        child: Row(
          children: [
            Icon(
              isSevere
                  ? Icons.local_fire_department_rounded
                  : Icons.device_thermostat_rounded,
              size: 19,
              color: tint,
            ),
            const SizedBox(width: 9),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    isSevere
                        ? context.tr(
                            'Thermal throttling: severe heat detected',
                            'Bridé thermiquement : forte chauffe détectée',
                          )
                        : context.tr(
                            'Phone is warm: speed may decrease',
                            'Téléphone chaud : le débit peut baisser',
                          ),
                    style: TextStyle(
                      fontSize: 12.5,
                      fontWeight: FontWeight.w700,
                      color: tint,
                    ),
                  ),
                  Text(
                    context.tr(
                      'Eco profile keeps the phone cooler on long chats.',
                      'Le profil Éco limite la chauffe sur les longues sessions.',
                    ),
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ),
            ),
            if (_vm.settings.powerProfile != PowerProfile.eco) ...[
              const SizedBox(width: 6),
              TextButton(
                onPressed: busy
                    ? null
                    : () {
                        _vm.applyPowerProfile(
                          PowerProfile.eco,
                          applyImmediately: true,
                        );
                        showTarkhToast(
                          context,
                          context.tr(
                            'Switched to Eco profile.',
                            'Passage en mode Éco activé.',
                          ),
                        );
                      },
                child: Text(context.tr('Switch to Eco', 'Passer en Éco')),
              ),
            ],
          ],
        ),
      ),
    );
  }

  String _fmtCtxShort(int ctx) =>
      (ctx >= 1024 && ctx % 1024 == 0) ? '${ctx ~/ 1024}K' : '$ctx';

  KvRamBudget _currentKvBudget() {
    final totalBytes = _vm.memory?.total ?? 0;
    final totalRamMb = totalBytes > 0 ? totalBytes ~/ (1024 * 1024) : 8192;
    final activeModel =
        _vm.localModel ??
        _vm.localFiles
            .where((f) => !f.isProjector && !f.isCompanion)
            .firstOrNull;
    return KvRamBudget.compute(
      deviceTotalRamMb: totalRamMb,
      modelName: activeModel?.name ?? _vm.settings.model,
      modelFileBytes: activeModel?.bytes ?? 0,
      kvCacheFormat: _vm.settings.kvCacheFormat,
      ramReserveGib: _vm.settings.ramReserveGib,
      isAndroid: true,
    );
  }

  List<Widget> _contextCeilingControls(
    BuildContext context,
    bool busy, {
    required bool expertMode,
  }) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final budget = _currentKvBudget();
    final maxSafe = budget.maxSafeRamCtx;
    final maxSelectable = budget.maxAllowedCtx;
    final maxSafeLabel = _fmtCtxShort(maxSafe);

    const baseSizes = <int>[
      512,
      1024,
      2048,
      4096,
      8192,
      12288,
      16384,
      32768,
      33792,
      65536,
      131072,
      262144,
    ];
    final allSizes = <int>{...baseSizes, maxSafe, maxSelectable}.toList()..sort();
    final visibleSizes = allSizes.where((s) => s <= maxSelectable).toList();
    if (visibleSizes.isEmpty) visibleSizes.add(2048);

    int effectiveSelected = _vm.settings.contextSize;
    if (effectiveSelected > maxSelectable) {
      effectiveSelected = maxSelectable;
    }
    if (!visibleSizes.contains(effectiveSelected)) {
      effectiveSelected = visibleSizes.lastWhere(
        (s) => s <= effectiveSelected,
        orElse: () => visibleSizes.first,
      );
    }

    final isUfsSpillSelected = budget.usesUfsSpill(effectiveSelected);
    final spillGib = budget.estimatedSpillGibForContext(effectiveSelected);
    final hotTokens = effectiveSelected < maxSafe ? effectiveSelected : maxSafe;
    final kvHotMib = budget.kvMibForContext(hotTokens);
    final totalMib = budget.totalRamMib > 0 ? budget.totalRamMib.toDouble() : 8192.0;
    final freeMib = (totalMib -
            budget.osReserveMib -
            budget.activeWeightsMib -
            kvHotMib)
        .clamp(0.0, totalMib);

    final osFlex = ((budget.osReserveMib / totalMib) * 1000).round().clamp(1, 1000);
    final wFlex = ((budget.activeWeightsMib / totalMib) * 1000).round().clamp(1, 1000);
    final kvFlex = ((kvHotMib / totalMib) * 1000).round().clamp(kvHotMib > 0 ? 12 : 0, 1000);
    final freeFlex = ((freeMib / totalMib) * 1000).round().clamp(1, 1000);
    final safeAccent = qc?.okBright ?? theme.colorScheme.primary;

    return [
      if (expertMode)
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 6),
          child: Container(
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: qc?.cardSurface ?? theme.colorScheme.surfaceContainerLow,
              borderRadius: BorderRadius.circular(12),
              border: Border.all(
                color: qc?.border ?? theme.dividerColor,
              ),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        context.tr('RAM Context Ceiling', 'Plafond contexte RAM'),
                        style: theme.textTheme.labelMedium?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 3,
                      ),
                      decoration: BoxDecoration(
                        color: safeAccent.withValues(alpha: 0.14),
                        borderRadius: BorderRadius.circular(99),
                        border: Border.all(
                          color: safeAccent.withValues(alpha: 0.40),
                        ),
                      ),
                      child: Text(
                        context.tr(
                          'Max Safe RAM: $maxSafeLabel',
                          'Max RAM sûr : $maxSafeLabel',
                        ),
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 12,
                          fontWeight: FontWeight.w700,
                          color: safeAccent,
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                ClipRRect(
                  borderRadius: BorderRadius.circular(99),
                  child: SizedBox(
                    height: 7,
                    child: Row(
                      children: [
                        Flexible(
                          flex: osFlex,
                          child: Container(
                            color: theme.colorScheme.onSurface.withValues(
                              alpha: 0.25,
                            ),
                          ),
                        ),
                        Flexible(
                          flex: wFlex,
                          child: Container(
                            color: theme.colorScheme.onSurface.withValues(
                              alpha: 0.78,
                            ),
                          ),
                        ),
                        if (kvFlex > 0)
                          Flexible(
                            flex: kvFlex,
                            child: Container(color: safeAccent),
                          ),
                        Flexible(
                          flex: freeFlex,
                          child: Container(
                            color: qc?.border ?? theme.dividerColor,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  '${context.tr('Weights', 'Poids')} ${(budget.activeWeightsMib / 1024).toStringAsFixed(1)}G · '
                  '${context.tr('Free', 'Libre')} ${(freeMib / 1024).toStringAsFixed(1)}G',
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontFamily: 'monospace',
                    fontSize: 12,
                  ),
                ),
              ],
            ),
          ),
        ),
      ListTile(
        title: Text(
          expertMode
              ? context.tr('Context window', 'Fenêtre de contexte')
              : context.tr('Conversation memory', 'Mémoire de discussion'),
        ),
        subtitle: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              budget.supportsUfsSpill && maxSelectable >= 262144
                  ? context.tr(
                      'Pure RAM up to $maxSafeLabel · 128K–256K auto-enables BinKV-Q4 + UFS KV spill.',
                      'RAM pure jusqu’à $maxSafeLabel · 128K–256K active BinKV-Q4 + spill KV UFS.',
                    )
                  : context.tr(
                      'Longer context remembers more of your chat (capped at $maxSafeLabel for stability).',
                      'Un contexte plus grand garde plus d’historique (plafonné à $maxSafeLabel pour la stabilité).',
                    ),
            ),
            if (effectiveSelected >= 131072 || isUfsSpillSelected) ...[
              const SizedBox(height: 6),
              Wrap(
                spacing: 6,
                runSpacing: 4,
                children: [
                  Container(
                    key: const Key('ctx_spill_badge'),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 3,
                    ),
                    decoration: BoxDecoration(
                      color: (isUfsSpillSelected ? (qc?.warn ?? theme.colorScheme.secondary) : safeAccent)
                          .withValues(alpha: 0.14),
                      borderRadius: BorderRadius.circular(99),
                      border: Border.all(
                        color: (isUfsSpillSelected ? (qc?.warn ?? theme.colorScheme.secondary) : safeAccent)
                            .withValues(alpha: 0.42),
                      ),
                    ),
                    child: Text(
                      isUfsSpillSelected
                          ? (spillGib >= 0.05
                                ? context.tr(
                                    'RAM + UFS Spill (~${spillGib.toStringAsFixed(1)} GiB) · BinKV-Q4',
                                    'RAM + Spill UFS (~${spillGib.toStringAsFixed(1)} Gio) · BinKV-Q4',
                                  )
                                : context.tr(
                                    'RAM + UFS Spill · BinKV-Q4',
                                    'RAM + Spill UFS · BinKV-Q4',
                                  ))
                          : context.tr('Pure RAM · BinKV-Q4', 'RAM pure · BinKV-Q4'),
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 11.5,
                        fontWeight: FontWeight.w700,
                        color: isUfsSpillSelected
                            ? (qc?.warn ?? theme.colorScheme.secondary)
                            : safeAccent,
                      ),
                    ),
                  ),
                ],
              ),
            ],
          ],
        ),
        trailing: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 158),
          child: DropdownButton<int>(
            key: const Key('engine_context_dropdown'),
            isExpanded: true,
            value: effectiveSelected,
            items: visibleSizes
                .map(
                  (size) {
                    final usesSpill = budget.usesUfsSpill(size);
                    final label = size >= 131072
                        ? (usesSpill
                              ? '${_fmtCtxShort(size)} · UFS'
                              : '${_fmtCtxShort(size)} · RAM')
                        : size == maxSafe
                        ? '${_fmtCtxShort(size)} · Max'
                        : _fmtCtxShort(size);
                    return DropdownMenuItem<int>(
                      value: size,
                      child: Text(
                        label,
                        overflow: TextOverflow.ellipsis,
                      ),
                    );
                  },
                )
                .toList(),
            onChanged: busy
                ? null
                : (value) {
                    if (value != null) {
                      final safeVal =
                          value > maxSelectable ? maxSelectable : value;
                      _vm.updateSettings(
                        _vm.settings.copyWith(contextSize: safeVal),
                      );
                    }
                  },
          ),
        ),
      ),
    ];
  }

  Widget _threadSetting(
    BuildContext context, {
    required String title,
    required int current,
    required bool busy,
    required ChatSettings Function(int) update,
    bool automatic = false,
  }) => ListTile(
    title: Text(title),
    trailing: DropdownButton<int>(
      value: current,
      items: [
        if (automatic)
          DropdownMenuItem(value: 0, child: Text(context.tr('Auto', 'Auto'))),
        for (var threads = 1; threads <= 16; threads++)
          DropdownMenuItem(value: threads, child: Text('$threads')),
      ],
      onChanged: busy
          ? null
          : (value) {
              if (value != null) _vm.updateSettings(update(value));
            },
    ),
  );

  Widget _powerThermalPanel(
    BuildContext context,
    bool busy, {
    required bool expertMode,
  }) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final qc = theme.extension<QuantaColors>();
    final accent = qc?.okBright ?? scheme.primary;
    final s = _vm.settings;
    final mem = _vm.memory;
    final tempText = mem?.batteryTempC != null
        ? '${mem!.batteryTempC!.toStringAsFixed(1)} °C'
        : '—';
    final wattsText = mem?.batteryWatts != null
        ? '${mem!.batteryWatts!.toStringAsFixed(1)} W'
        : '—';
    final headroomText = mem?.thermalHeadroom != null
        ? '${(mem!.thermalHeadroom! * 100).clamp(0, 150).toStringAsFixed(0)}%'
        : '—';
    final profileDescription = switch (s.powerProfile) {
      PowerProfile.eco => context.tr(
        'Coolest phone & longest battery life on extended chats.',
        'Téléphone plus frais et meilleure autonomie sur les longues discussions.',
      ),
      PowerProfile.sweetSpot => context.tr(
        'Best balance of speed, battery life, and low heat.',
        'Meilleur équilibre entre vitesse, autonomie et faible chauffe.',
      ),
      PowerProfile.max => context.tr(
        'Fastest answers using full processor performance.',
        'Réponses les plus rapides à pleine puissance.',
      ),
    };

    Widget metricPill(String label, String value, IconData icon) => Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
      decoration: BoxDecoration(
        color: scheme.surfaceContainerHighest.withValues(alpha: 0.45),
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: theme.dividerColor.withValues(alpha: 0.55)),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 13.5, color: accent),
          const SizedBox(width: 4),
          Flexible(
            child: Text(
              '$label: ',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: scheme.onSurfaceVariant,
                fontSize: 12,
              ),
            ),
          ),
          Text(
            value,
            style: TextStyle(
              fontFamily: 'monospace',
              fontSize: 12,
              fontWeight: FontWeight.w700,
              color: scheme.onSurface,
              fontFeatures: const [FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );

    return Card(
      key: const Key('power_thermal_card'),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(12, 10, 12, 10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Icon(Icons.bolt_rounded, size: 20, color: accent),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    context.tr(
                      'Power & Thermal Efficiency',
                      'Efficacité Énergétique & Thermique',
                    ),
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(fontWeight: FontWeight.w700),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 6,
              runSpacing: 6,
              children: [
                metricPill(
                  context.tr('Temp', 'Temp.'),
                  tempText,
                  Icons.thermostat_outlined,
                ),
                metricPill(
                  context.tr('Power', 'Puissance'),
                  wattsText,
                  Icons.electric_bolt_outlined,
                ),
                metricPill(
                  context.tr('Thermal headroom', 'Marge thermique'),
                  headroomText,
                  Icons.speed_rounded,
                ),
              ],
            ),
            const SizedBox(height: 10),
            SegmentedButton<PowerProfile>(
              key: const Key('power_profile_segmented'),
              showSelectedIcon: false,
              style: SegmentedButton.styleFrom(
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(horizontal: 6),
              ),
              segments: [
                ButtonSegment(
                  value: PowerProfile.eco,
                  label: Text(
                    context.tr('Eco', 'Éco'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                ButtonSegment(
                  value: PowerProfile.sweetSpot,
                  label: Text(
                    expertMode
                        ? context.tr('Sweet-Spot', 'Sweet-Spot')
                        : context.tr('Balanced', 'Équilibré'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                ButtonSegment(
                  value: PowerProfile.max,
                  label: Text(
                    context.tr('Max', 'Max'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              ],
              selected: {s.powerProfile},
              onSelectionChanged: busy
                  ? null
                  : (sel) {
                      HapticFeedback.selectionClick();
                      _vm.applyPowerProfile(sel.single);
                    },
            ),
            const SizedBox(height: 6),
            Text(
              profileDescription,
              style: theme.textTheme.bodySmall?.copyWith(
                color: scheme.onSurfaceVariant,
              ),
            ),
            if (expertMode) ...[
              const SizedBox(height: 8),
              Row(
                children: [
                  Expanded(
                    child: Text(
                      context.tr('CPU limit', 'Limite CPU'),
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  Text(
                    '${s.cpuCapPercent}%',
                    style: const TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 12,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ],
              ),
              Slider(
                key: const Key('cpu_cap_slider'),
                value: s.cpuCapPercent.clamp(50, 100).toDouble(),
                min: 50,
                max: 100,
                divisions: 10,
                label: '${s.cpuCapPercent}%',
                onChanged: busy
                    ? null
                    : (value) => _vm.updateSettings(
                        s.copyWith(cpuCapPercent: value.round()),
                      ),
              ),
              Row(
                children: [
                  Expanded(
                    child: Text(
                      context.tr('GPU limit', 'Limite GPU'),
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  Text(
                    '${s.gpuCapPercent}%',
                    style: const TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 12,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ],
              ),
              Slider(
                key: const Key('gpu_cap_slider'),
                value: s.gpuCapPercent.clamp(0, 100).toDouble(),
                min: 0,
                max: 100,
                divisions: 20,
                label: '${s.gpuCapPercent}%',
                onChanged: busy
                    ? null
                    : (value) => _vm.updateSettings(
                        s.copyWith(gpuCapPercent: value.round()),
                      ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _calibrationPanel(BuildContext context, bool busy) {
    final cal = _vm.calibration;
    return Card(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(12, 8, 12, 10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                const Icon(Icons.tune_rounded, size: 20),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    context.tr(
                      'Device auto-calibration',
                      'Calibrage automatique de l’appareil',
                    ),
                    style: const TextStyle(fontWeight: FontWeight.w600),
                  ),
                ),
                if (_vm.isCalibrating)
                  const SizedBox.square(
                    dimension: 18,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                else
                  FilledButton.tonal(
                    onPressed: busy ? null : _vm.runCalibration,
                    child: Text(context.tr('Calibrate', 'Calibrer')),
                  ),
              ],
            ),
            const SizedBox(height: 4),
            if (cal == null)
              Text(
                context.tr(
                  'Benchmarks this phone’s DRAM bandwidth, fast CPU cluster, and Vulkan GPU (Samsung, Huawei, Pixel, Xiaomi, Nokia…).',
                  'Mesure la bande passante DRAM, les cœurs rapides et le GPU Vulkan de ce téléphone (Samsung, Huawei, Pixel, Xiaomi, Nokia…).',
                ),
                style: Theme.of(context).textTheme.bodySmall,
              )
            else ...[
              Text(
                context.tr(
                  'CPU: ${cal.bestThreads}/${cal.totalCpus} optimal threads (${cal.peakCpuGbs.toStringAsFixed(1)} GB/s DRAM)\n'
                  'GPU: ${cal.gpuName} (${cal.gpuUma ? "Vulkan UMA ${cal.gpuB32Speedup.toStringAsFixed(2)}× B=32" : "CPU-only"})\n'
                  'RAM: ${(cal.memAvailMib / 1024).toStringAsFixed(1)} / ${(cal.memTotalMib / 1024).toStringAsFixed(1)} GiB · Recommended ctx: ${cal.recommendCtx}',
                  'CPU : ${cal.bestThreads}/${cal.totalCpus} threads optimaux (${cal.peakCpuGbs.toStringAsFixed(1)} Go/s DRAM)\n'
                  'GPU : ${cal.gpuName} (${cal.gpuUma ? "Vulkan UMA ${cal.gpuB32Speedup.toStringAsFixed(2)}× B=32" : "CPU seul"})\n'
                  'RAM : ${(cal.memAvailMib / 1024).toStringAsFixed(1)} / ${(cal.memTotalMib / 1024).toStringAsFixed(1)} Gio · Contexte conseillé : ${cal.recommendCtx}',
                ),
                style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 8,
                runSpacing: 6,
                children: [
                  FilledButton.icon(
                    onPressed: busy
                        ? null
                        : () {
                            _vm.applyCalibration(cal);
                            showTarkhToast(
                              context,
                              context.tr(
                                'Optimal settings applied (reload model to activate)',
                                'Réglages optimaux appliqués (rechargez le modèle)',
                              ),
                            );
                          },
                    icon: const Icon(Icons.check_rounded, size: 18),
                    label: Text(
                      context.tr('Apply optimal profile', 'Appliquer le profil optimal'),
                    ),
                  ),
                ],
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _memoryPanel(BuildContext context) {
    final memory = _vm.memory;
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final accent = qc?.okBright ?? theme.colorScheme.primary;
    String size(int bytes) => context.tr(
      '${(bytes / 1073741824).toStringAsFixed(2)} GiB',
      '${(bytes / 1073741824).toStringAsFixed(2)} Gio',
    );
    final available = memory != null ? size(memory.available) : '—';
    final total = memory != null ? size(memory.total) : '—';
    final model = memory?.model;
    final usage = model == null ? '—' : size(model);
    final kind = memory?.kind?.toUpperCase();
    return Card(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(12, 4, 4, 4),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            ListTile(
              contentPadding: EdgeInsets.zero,
              title: Row(
                children: [
                  Expanded(
                    child: Text(
                      context.tr('Phone memory', 'Mémoire du téléphone'),
                    ),
                  ),
                  if (_expertMode && (memory?.vkLockedMib ?? 0) > 0)
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 7,
                        vertical: 2,
                      ),
                      decoration: BoxDecoration(
                        color: accent.withValues(alpha: 0.14),
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Text(
                        'Vulkan ${(memory!.vkLockedMib / 1024).toStringAsFixed(1)}G',
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 12,
                          fontWeight: FontWeight.w700,
                          color: accent,
                        ),
                      ),
                    ),
                ],
              ),
              subtitle: Text(
                _expertMode && memory != null && memory.swapUsed > 64 * 1024 * 1024
                    ? context.tr(
                        '$available free of $total · ZRAM ${size(memory.swapUsed)}',
                        '$available dispo sur $total · ZRAM ${size(memory.swapUsed)}',
                      )
                    : context.tr(
                        '$available available of $total',
                        '$available disponibles sur $total',
                      ),
              ),
              trailing: IconButton(
                tooltip: context.tr('Refresh memory', 'Actualiser la mémoire'),
                onPressed: _vm.refreshMemory,
                icon: const Icon(Icons.refresh_rounded),
              ),
            ),
            if (memory != null && memory.total > 0) ...[
              Padding(
                padding: const EdgeInsets.only(right: 8, bottom: 8),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(4),
                  child: LinearProgressIndicator(
                    minHeight: 6,
                    value: ((memory.total - memory.available) / memory.total)
                        .clamp(0.0, 1.0),
                  ),
                ),
              ),
            ],
            Padding(
              padding: const EdgeInsets.only(right: 8, bottom: 6),
              child: Wrap(
                spacing: 8,
                runSpacing: 6,
                children: [
                  FilledButton.tonalIcon(
                    onPressed: _vm.purgingRam ? null : _purgeRam,
                    icon: _vm.purgingRam
                        ? const SizedBox.square(
                            dimension: 15,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Icon(Icons.cleaning_services_outlined, size: 17),
                    label: Text(
                      context.tr('Purge background RAM', 'Purger la RAM'),
                    ),
                  ),
                  OutlinedButton.icon(
                    onPressed: _vm.openAirplaneSettings,
                    icon: const Icon(Icons.airplanemode_active_rounded, size: 17),
                    label: Text(
                      context.tr('Airplane mode', 'Mode avion'),
                    ),
                  ),
                ],
              ),
            ),
            if (_vm.localModel != null)
              Padding(
                padding: const EdgeInsets.only(right: 8),
                child: Text(
                  context.tr(
                    'Model process: $usage${kind != null ? ' ($kind)' : ''}',
                    'Processus du modèle : $usage${kind != null ? ' ($kind)' : ''}',
                  ),
                ),
              ),
            if (memory?.optimized == true)
              Wrap(
                spacing: 6,
                runSpacing: 2,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  Text(
                    context.tr('Optimized ARM engine', 'Moteur ARM optimisé'),
                  ),
                  if (_expertMode && memory!.quantaCoreIsa != 'portable')
                    Text(
                      '(${memory.quantaCoreIsa})',
                      style: Theme.of(context).textTheme.bodySmall,
                    ),
                ],
              ),
            if (memory?.thermalHeadroom case final hr?)
              Padding(
                padding: const EdgeInsets.only(top: 2),
                child: Text(
                  context.tr(
                    'Thermal headroom: ${(hr * 100).clamp(0, 150).toStringAsFixed(0)}%',
                    'Marge thermique : ${(hr * 100).clamp(0, 150).toStringAsFixed(0)} %',
                  ),
                  style: Theme.of(context).textTheme.bodySmall,
                ),
              ),
            if (memory != null)
              ListTile(
                contentPadding: EdgeInsets.zero,
                dense: true,
                leading: Icon(
                  memory.ignoringBatteryOptimizations
                      ? Icons.bolt_rounded
                      : Icons.battery_alert_outlined,
                  size: 20,
                  color: memory.ignoringBatteryOptimizations
                      ? Theme.of(context).colorScheme.primary
                      : null,
                ),
                title: Text(
                  context.tr(
                    'Battery priority (unrestricted)',
                    'Priorité batterie (sans restriction)',
                  ),
                ),
                subtitle: Text(
                  memory.ignoringBatteryOptimizations
                      ? context.tr(
                          'Active — protected from OS throttling & sleep',
                          'Active — protégée contre le bridage et la mise en veille',
                        )
                      : (_expertMode
                            ? context.tr(
                                'Exempt Tarkh from battery throttling for max tok/s',
                                'Exclure Tarkh des restrictions batterie pour un débit maximal',
                              )
                            : context.tr(
                                'Keep full speed without battery throttling',
                                'Maintenir toute la vitesse sans bridage batterie',
                              )),
                ),
                trailing: memory.ignoringBatteryOptimizations
                    ? Icon(
                        Icons.check_circle_rounded,
                        size: 20,
                        color: Theme.of(context).colorScheme.primary,
                      )
                    : FilledButton.tonal(
                        onPressed: _vm.requestBatteryPriority,
                        child: Text(context.tr('Enable', 'Activer')),
                      ),
              ),
            if (_vm.isActiveModelBakedAbliterated)
              ListTile(
                contentPadding: EdgeInsets.zero,
                leading: Icon(
                  Icons.lock_open_rounded,
                  size: 20,
                  color: Theme.of(context).extension<QuantaColors>()?.ok ??
                      Theme.of(context).colorScheme.primary,
                ),
                title: Text(
                  context.tr(
                    'Uncensored (native)',
                    'Non censuré (natif)',
                  ),
                ),
                subtitle: Text(
                  context.tr(
                    'Permanently enabled in this model’s weights',
                    'Activé nativement dans les poids de ce modèle',
                  ),
                ),
              )
            else if (_vm.activeModelSupportsUncensored)
              SwitchListTile(
                key: const Key('engine_uncensored_switch'),
                contentPadding: EdgeInsets.zero,
                title: Text(
                  context.tr('Uncensored mode', 'Mode non censuré'),
                ),
                subtitle: Text(
                  _vm.isDownloadingSteer
                      ? context.tr('Enabling…', 'Activation…')
                      : context.tr(
                          'Opt-in for this model only (off by default)',
                          'Activé uniquement pour ce modèle (désactivé par défaut)',
                        ),
                ),
                value: _vm.isActiveModelUncensored,
                onChanged: (_vm.togglingSteer || _vm.isDownloadingSteer)
                    ? null
                    : (value) {
                        final target =
                            _vm.localModel ?? _vm.skippedAutoReloadModel;
                        if (_vm.settings.useEmbedded && target != null) {
                          unawaited(_vm.setModelUncensored(target, value));
                        } else {
                          unawaited(_vm.setSteerEnabled(value));
                        }
                      },
              ),
            if (memory != null && memory.cacheLimit > 0) ...[
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: Text(
                  context.tr('Keep chat cache', 'Conserver le cache du chat'),
                ),
                subtitle: Text(
                  context.tr(
                    '${memory.cacheBytes ~/ 1048576} of ${memory.cacheLimit ~/ 1048576} MiB on this device',
                    '${memory.cacheBytes ~/ 1048576} sur ${memory.cacheLimit ~/ 1048576} Mio sur cet appareil',
                  ),
                ),
                value: _vm.settings.persistContext,
                onChanged: _vm.purgingContext
                    ? null
                    : (value) => _vm.updateSettings(
                        _vm.settings.copyWith(persistContext: value),
                      ),
              ),
              Align(
                alignment: AlignmentDirectional.centerStart,
                child: TextButton.icon(
                  onPressed: _vm.canPurgeContext
                      ? () {
                          final cleared = context.tr(
                            'Chat cache cleared',
                            'Cache du chat purgé',
                          );
                          unawaited(
                            _vm.purgeContextCache().then((_) {
                              if (!context.mounted) return;
                              final err = _vm.engineError;
                              showTarkhToast(
                                context,
                                err ?? cleared,
                                isError: err != null,
                              );
                            }),
                          );
                        }
                      : null,
                  icon: const Icon(Icons.delete_sweep_outlined),
                  label: Text(
                    context.tr('Clear chat cache', 'Purger le cache du chat'),
                  ),
                ),
              ),
            ],
            if (_vm.isLoading || _vm.usbSession != null)
              Align(
                alignment: AlignmentDirectional.centerStart,
                child: TextButton.icon(
                  onPressed: () async {
                    if (!_vm.isLoading && _vm.hasActiveServerToProtect) {
                      final confirmed = await confirmStopServerDialog(
                        context,
                        _vm,
                      );
                      if (!confirmed) return;
                    }
                    await _vm.unloadModel();
                  },
                  icon: const Icon(Icons.memory_outlined),
                  label: Text(
                    context.tr('Free model memory', 'Libérer la RAM du modèle'),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }

  Widget _modelTile(
    LocalModel file,
    bool busy,
    bool active,
    List<LocalModel> paired, {
    required ModelTier tier,
    String? drafterLabel,
    bool starred = false,
    String? catalogId,
  }) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final qc = theme.extension<QuantaColors>();
    final accent = qc?.okBright ?? scheme.primary;
    final pairedLabel = _pairedCompanionLabel(context, file, paired);
    final sizeText = file.parts > 1
        ? context.tr(
            '${file.sizeLabel(_vm.settings.language)} · ${file.parts} shards',
            '${file.sizeLabel(_vm.settings.language)} · ${file.parts} parties',
          )
        : file.sizeLabel(_vm.settings.language);
    final srcBadge = file.isFromFolder
        ? context.tr('USB Folder', 'Dossier USB')
        : context.tr('App Storage', 'Stockage App');
    final pathCap = file.pathCaption;
    final missingComps = _vm.missingCompanionsForLocal(file);
    final missingReq = _vm.missingRequiredCompanionsForLocal(file);
    final repairCat = _vm.catalogEntryForLocal(file);
    final hasRepairableMissing =
        missingComps.isNotEmpty &&
        repairCat != null &&
        repairCat.supportsDirectDownload;
    final missingTotalGb = missingComps.fold<double>(
      0.0,
      (sum, c) => sum + c.sizeGb,
    );
    final missingSizeLabel = missingTotalGb < 1.0
        ? _vm.settings.language.text(
            '${(missingTotalGb * 1000).round()} MB',
            '${(missingTotalGb * 1000).round()} Mo',
          )
        : _vm.settings.language.text(
            '${missingTotalGb.toStringAsFixed(2)} GB',
            '${missingTotalGb.toStringAsFixed(2)} Go',
          );

    return ModelTierCardShell(
      key: Key('installed_card_${file.id}'),
      tier: tier,
      isHighlighted: active,
      highlightColor: accent.withValues(alpha: 0.65),
      borderRadius: 12,
      child: InkWell(
        onTap: busy || active ? null : () => _vm.loadModel(file),
        child: Padding(
          padding: const EdgeInsets.fromLTRB(10, 9, 4, 9),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Padding(
                padding: const EdgeInsets.only(top: 2),
                child: Icon(
                  active ? Icons.memory_rounded : Icons.memory_outlined,
                  size: 19,
                  color: active ? accent : scheme.onSurfaceVariant,
                ),
              ),
              const SizedBox(width: 9),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      file.displayName,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodyMedium?.copyWith(
                        fontWeight: FontWeight.w700,
                        height: 1.25,
                      ),
                    ),
                    const SizedBox(height: 4),
                    ModelTierBadgesWrap(
                      tier: tier,
                      formatExtension: file.formatExtension,
                      drafterLabel: drafterLabel,
                    ),
                    const SizedBox(height: 4),
                    Text(
                      '$sizeText · $srcBadge',
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: scheme.onSurfaceVariant,
                        fontSize: 12,
                      ),
                    ),
                    if (pathCap != null)
                      Padding(
                        padding: const EdgeInsets.only(top: 1),
                        child: Text(
                          pathCap,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 12,
                            color: scheme.onSurfaceVariant.withValues(
                              alpha: 0.85,
                            ),
                          ),
                        ),
                      ),
                    if (pairedLabel != null)
                      Padding(
                        padding: const EdgeInsets.only(top: 2),
                        child: Text(
                          '⚡ $pairedLabel',
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                            color: accent,
                          ),
                        ),
                      ),
                    if (hasRepairableMissing)
                      Padding(
                        padding: const EdgeInsets.only(top: 6),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Text(
                              missingReq.isNotEmpty
                                  ? context.tr(
                                      'Required file missing: ${missingReq.map((c) => c.fileName).join(', ')}',
                                      'Fichier obligatoire manquant : ${missingReq.map((c) => c.fileName).join(', ')}',
                                    )
                                  : context.tr(
                                      'Missing pack files: ${missingComps.map((c) => c.label(_vm.settings.language)).join(', ')}',
                                      'Fichiers du pack manquants : ${missingComps.map((c) => c.label(_vm.settings.language)).join(', ')}',
                                    ),
                              maxLines: 2,
                              overflow: TextOverflow.ellipsis,
                              style: TextStyle(
                                fontSize: 11.5,
                                fontWeight: FontWeight.w700,
                                color: missingReq.isNotEmpty
                                    ? scheme.error
                                    : (qc?.warnBright ?? scheme.primary),
                              ),
                            ),
                            const SizedBox(height: 4),
                            ActionChip(
                              key: Key('repair_missing_companions_${file.id}'),
                              visualDensity: VisualDensity.compact,
                              avatar: Icon(
                                Icons.download_for_offline_outlined,
                                size: 16,
                                color: missingReq.isNotEmpty
                                    ? scheme.error
                                    : scheme.primary,
                              ),
                              label: Text(
                                context.tr(
                                  'Download missing files ($missingSizeLabel)',
                                  'Télécharger les fichiers manquants ($missingSizeLabel)',
                                ),
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: const TextStyle(
                                  fontSize: 12,
                                  fontWeight: FontWeight.w700,
                                ),
                              ),
                              onPressed: busy || _vm.isDownloadingBundle
                                  ? null
                                  : () => unawaited(
                                      _vm.downloadCatalogBundle(
                                        repairCat,
                                        companionsOnly: true,
                                      ),
                                    ),
                            ),
                          ],
                        ),
                      )
                    else if (_vm.visionCompanionForModel(file) != null)
                      Padding(
                        padding: const EdgeInsets.only(top: 6),
                        child: Builder(
                          builder: (context) {
                            final vComp = _vm.visionCompanionForModel(file)!;
                            return ActionChip(
                              key: Key('installed_download_vision_${file.id}'),
                              visualDensity: VisualDensity.compact,
                              avatar: Icon(
                                Icons.visibility_outlined,
                                size: 15,
                                color: scheme.primary,
                              ),
                              label: Text(
                                context.tr(
                                  '+ Vision (${vComp.sizeLabelFor(_vm.settings.language)})',
                                  '+ Vision (${vComp.sizeLabelFor(_vm.settings.language)})',
                                ),
                                style: const TextStyle(
                                  fontSize: 12,
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                              onPressed: busy || _vm.isDownloadingBundle
                                  ? null
                                  : () => unawaited(
                                      _vm.downloadVisionModule(forModel: file),
                                    ),
                            );
                          },
                        ),
                      ),
                    if (_vm.modelSupportsUncensored(file))
                      Padding(
                        padding: const EdgeInsets.only(top: 6),
                        child: Builder(
                          builder: (context) {
                            final baked = _vm.isBakedAbliteratedModel(file);
                            final isOn = _vm.isModelUncensored(file);
                            final okColor = qc?.ok ?? scheme.primary;
                            if (baked) {
                              return Container(
                                key: Key('installed_uncensored_native_${file.id}'),
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 8,
                                  vertical: 4,
                                ),
                                decoration: BoxDecoration(
                                  borderRadius: BorderRadius.circular(99),
                                  color: okColor.withValues(alpha: 0.14),
                                  border: Border.all(
                                    color: okColor.withValues(alpha: 0.55),
                                  ),
                                ),
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    Icon(
                                      Icons.lock_open_rounded,
                                      size: 13,
                                      color: okColor,
                                    ),
                                    const SizedBox(width: 4),
                                    Flexible(
                                      child: Text(
                                        context.tr(
                                          'Uncensored · Native',
                                          'Non censuré · Natif',
                                        ),
                                        maxLines: 1,
                                        overflow: TextOverflow.ellipsis,
                                        style: TextStyle(
                                          fontSize: 11.5,
                                          fontWeight: FontWeight.w600,
                                          color: okColor,
                                        ),
                                      ),
                                    ),
                                  ],
                                ),
                              );
                            }
                            return FilterChip(
                              key: Key('installed_uncensored_toggle_${file.id}'),
                              visualDensity: VisualDensity.compact,
                              showCheckmark: false,
                              selected: isOn,
                              selectedColor: okColor.withValues(alpha: 0.16),
                              side: BorderSide(
                                color: isOn
                                    ? okColor.withValues(alpha: 0.65)
                                    : scheme.outlineVariant,
                              ),
                              avatar: Icon(
                                _vm.isDownloadingSteer
                                    ? Icons.downloading_rounded
                                    : isOn
                                    ? Icons.lock_open_rounded
                                    : Icons.lock_outline_rounded,
                                size: 14,
                                color: isOn
                                    ? okColor
                                    : scheme.onSurfaceVariant,
                              ),
                              label: Text(
                                _vm.isDownloadingSteer
                                    ? context.tr('Enabling…', 'Activation…')
                                    : isOn
                                    ? context.tr(
                                        'Uncensored : ON',
                                        'Non censuré : ON',
                                      )
                                    : context.tr('Uncensored', 'Non censuré'),
                                style: TextStyle(
                                  fontSize: 12,
                                  fontWeight: FontWeight.w600,
                                  color: isOn ? okColor : scheme.onSurface,
                                ),
                              ),
                              onSelected: (busy ||
                                      _vm.togglingSteer ||
                                      _vm.isDownloadingSteer)
                                  ? null
                                  : (value) => unawaited(
                                      _vm.setModelUncensored(file, value),
                                    ),
                            );
                          },
                        ),
                      ),
                  ],
                ),
              ),
              const SizedBox(width: 4),
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  ModelStarButton(
                    key: Key('installed_star_${file.id}'),
                    starred: starred,
                    onToggle: () => _vm.toggleFavoriteModel(
                      file.id,
                      linkedKey: catalogId,
                    ),
                  ),
                  PopupMenuButton<String>(
                    key: Key('model_menu_${file.id}'),
                    tooltip: context.tr('Model options', 'Options du modèle'),
                    enabled: !busy,
                    padding: EdgeInsets.zero,
                    iconSize: 19,
                    onSelected: (action) {
                      switch (action) {
                        case 'info':
                          _showBundleInfo(file, paired);
                        case 'repair_bundle':
                          if (repairCat != null) {
                            unawaited(
                              _vm.downloadCatalogBundle(
                                repairCat,
                                companionsOnly: true,
                              ),
                            );
                          }
                        case 'download_vision':
                          unawaited(_vm.downloadVisionModule(forModel: file));
                        case 'vision':
                          _chooseProjector(file);
                        case 'delete':
                          _deleteBundle(file, paired);
                      }
                    },
                    itemBuilder: (_) => [
                      PopupMenuItem(
                        value: 'info',
                        child: Text(
                          context.tr(
                            paired.isNotEmpty
                                ? 'Bundle info (${paired.length + 1} files)'
                                : 'Bundle info',
                            paired.isNotEmpty
                                ? 'Infos du pack (${paired.length + 1} fichiers)'
                                : 'Infos du pack',
                          ),
                        ),
                      ),
                      if (hasRepairableMissing)
                        PopupMenuItem(
                          value: 'repair_bundle',
                          enabled: !_vm.isDownloadingBundle,
                          child: Text(
                            context.tr(
                              'Download missing files ($missingSizeLabel)',
                              'Télécharger les fichiers manquants ($missingSizeLabel)',
                            ),
                          ),
                        ),
                      if (_vm.visionCompanionForModel(file) != null)
                        PopupMenuItem(
                          value: 'download_vision',
                          enabled: !_vm.isDownloadingBundle,
                          child: Text(
                            context.tr(
                              'Download Vision module (mmproj)',
                              'Télécharger le module Vision (mmproj)',
                            ),
                          ),
                        ),
                      if (file.supportsLocalVision)
                        PopupMenuItem(
                          value: 'vision',
                          child: Text(
                            context.tr(
                              'Load with a projector…',
                              'Charger avec un projecteur…',
                            ),
                          ),
                        ),
                      PopupMenuItem(
                        value: 'delete',
                        enabled: !active,
                        child: Text(
                          paired.isNotEmpty
                              ? context.tr(
                                  'Delete full bundle',
                                  'Supprimer le pack complet',
                                )
                              : (file.isFromFolder
                                    ? context.tr(
                                        'Delete file',
                                        'Supprimer le fichier',
                                      )
                                    : context.tr(
                                        'Remove the copy',
                                        'Retirer la copie',
                                      )),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }

  List<Widget> _shareClientPane(BuildContext context) {
    final modelIds = _vm.remoteModels.map((model) => model.id).toList();
    final selected = _model.text.trim();
    final tunnel = _vm.peerTunnel;
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final forestGreen = qc?.okBright ?? theme.colorScheme.primary;

    return [
      // Tarkh-to-Tarkh Peer Compute Client Card (QR + Bluetooth)
      Container(
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: qc?.cardSurface ?? theme.colorScheme.surfaceContainerLow,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(
            color: tunnel.connected
                ? forestGreen.withValues(alpha: 0.55)
                : theme.dividerColor.withValues(alpha: 0.65),
          ),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Icon(Icons.devices_rounded, size: 18),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    context.tr(
                      'Connect to another Tarkh device',
                      'Connecter à un autre appareil Tarkh',
                    ),
                    style: const TextStyle(
                      fontWeight: FontWeight.w700,
                      fontSize: 13.5,
                    ),
                  ),
                ),
                if (tunnel.connected)
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 3,
                    ),
                    decoration: BoxDecoration(
                      color: forestGreen.withValues(alpha: 0.14),
                      borderRadius: BorderRadius.circular(999),
                    ),
                    child: Text(
                      tunnel.transport == 'ble_l2cap' ? '● BLE' : '● BT',
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                        color: forestGreen,
                      ),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 4),
            Text(
              context.tr(
                'Scan a QR or pick a paired Bluetooth device to use its local AI engine.',
                'Scannez un QR ou choisissez un appareil Bluetooth jumelé pour utiliser son moteur IA.',
              ),
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: 10),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                FilledButton.icon(
                  onPressed: _connectingBt ? null : _scanQrCode,
                  icon: const Icon(Icons.qr_code_scanner_rounded, size: 17),
                  label: Text(
                    context.tr('Scan QR', 'Scanner QR'),
                  ),
                ),
                FilledButton.tonalIcon(
                  onPressed: _pastePairingLink,
                  icon: const Icon(Icons.content_paste_go_rounded, size: 16),
                  label: Text(
                    context.tr('Paste link', 'Coller lien'),
                  ),
                ),
                if (NativeEngine.supportsNativePeerDiscovery) ...[
                  OutlinedButton.icon(
                    onPressed: _scanningBt || _connectingBt
                        ? null
                        : _scanBtPeers,
                    icon: _scanningBt
                        ? const SizedBox.square(
                            dimension: 14,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Icon(Icons.bluetooth_searching_rounded, size: 16),
                    label: Text(context.tr('Bluetooth', 'Bluetooth')),
                  ),
                ],
              ],
            ),
            if (tunnel.connected) ...[
              const SizedBox(height: 8),
              ListTile(
                dense: true,
                contentPadding: EdgeInsets.zero,
                leading: Icon(
                  Icons.bluetooth_connected_rounded,
                  color: forestGreen,
                  size: 20,
                ),
                title: Text(
                  tunnel.peerName ?? tunnel.peerAddress ?? 'Tarkh Peer',
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
                subtitle: Text(
                  '${tunnel.transport == "ble_l2cap" ? "BLE L2CAP" : "RFCOMM"} · ${tunnel.endpoint ?? ""}',
                  style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
                ),
                trailing: TextButton(
                  onPressed: () => _vm.disconnectPeerTunnel(),
                  child: Text(context.tr('Disconnect', 'Déconnecter')),
                ),
              ),
            ],
            if (_peerNotice != null) ...[
              const SizedBox(height: 6),
              Text(
                _peerNotice!,
                style: TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                  color: forestGreen,
                ),
              ),
            ],
            if (_btScannedOnce) ...[
              const SizedBox(height: 8),
              if (_btPeers.error != null)
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        _btPeers.error!,
                        style: TextStyle(
                          color: theme.colorScheme.error,
                          fontSize: 12,
                        ),
                      ),
                    ),
                    TextButton(
                      onPressed: _vm.openBluetoothSettings,
                      child: Text(context.tr('Settings', 'Réglages')),
                    ),
                  ],
                )
              else if (_btPeers.peers.isEmpty)
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        context.tr(
                          'No paired Bluetooth phone found. Pair both devices once in Bluetooth settings.',
                          'Aucun téléphone Bluetooth jumelé. Jumelez les deux appareils une fois dans les réglages Bluetooth.',
                        ),
                        style: theme.textTheme.bodySmall,
                      ),
                    ),
                    TextButton(
                      onPressed: _vm.openBluetoothSettings,
                      child: Text(context.tr('Pair', 'Jumeler')),
                    ),
                  ],
                )
              else
                Column(
                  children: [
                    for (final peer in _btPeers.peers.take(8))
                      ListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        leading: Icon(
                          peer.tarkhDetected
                              ? Icons.bolt_rounded
                              : Icons.bluetooth_rounded,
                          size: 18,
                          color: peer.tarkhDetected ? forestGreen : null,
                        ),
                        title: Text(peer.name),
                        subtitle: Text(
                          peer.tarkhDetected
                              ? context.tr(
                                  'Tarkh server detected (${peer.transport == "ble_l2cap" ? "BLE L2CAP" : "RFCOMM"})',
                                  'Serveur Tarkh détecté (${peer.transport == "ble_l2cap" ? "BLE L2CAP" : "RFCOMM"})',
                                )
                              : '${peer.address} · ${peer.transport == "ble_l2cap" ? "BLE" : "RFCOMM"}',
                          style: const TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 12,
                          ),
                        ),
                        trailing: FilledButton.tonal(
                          onPressed: _connectingBt
                              ? null
                              : () => _connectBtPeer(peer),
                          child: _connectingBt
                              ? const SizedBox.square(
                                  dimension: 14,
                                  child: CircularProgressIndicator(
                                    strokeWidth: 2,
                                  ),
                                )
                              : Text(context.tr('Connect', 'Connecter')),
                        ),
                      ),
                  ],
                ),
            ],
          ],
        ),
      ),
      const SizedBox(height: 10),
      if (!_vm.settings.useEmbedded &&
          _vm.connectionState == EngineConnectionState.connected)
        Container(
          margin: const EdgeInsets.only(bottom: 10),
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
          decoration: BoxDecoration(
            color: forestGreen.withValues(alpha: 0.10),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(color: forestGreen.withValues(alpha: 0.4)),
          ),
          child: ListTile(
            dense: true,
            contentPadding: EdgeInsets.zero,
            leading: Icon(
              Icons.check_circle_outline,
              color: forestGreen,
            ),
            title: Text(
              _vm.announcedModel,
              style: const TextStyle(fontWeight: FontWeight.w700),
            ),
            subtitle: Text(
              _vm.supportsVision == true
                  ? context.tr('Connected · Vision enabled', 'Connecté · Vision active')
                  : context.tr('Remote server connected', 'Serveur distant connecté'),
            ),
            trailing: IconButton(
              tooltip: context.tr('Copy address', 'Copier l’adresse'),
              icon: const Icon(Icons.copy_outlined, size: 18),
              onPressed: () =>
                  _copySnack('Endpoint', _vm.policy.openaiBaseUrl),
            ),
          ),
        ),
      // Collapsed Manual API URL accordion (Mockup 2: clean by default!)
      ExpansionTile(
        key: const Key('client_manual_url_tile'),
        initiallyExpanded: !_vm.showLocalLibrary,
        tilePadding: const EdgeInsets.symmetric(horizontal: 4),
        title: Text(
          context.tr(
            'Manual API URL (PC / Ollama / LM Studio)',
            'Saisie manuelle d’une URL API',
          ),
          style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
        ),
        children: [
          Align(
            alignment: AlignmentDirectional.centerStart,
            child: Wrap(
              spacing: 8,
              runSpacing: 6,
              children: [
                for (final preset in const [
                  ('Tarkh :8080', 'http://127.0.0.1:8080/v1'),
                  ('Ollama :11434', 'http://127.0.0.1:11434/v1'),
                  ('LM Studio :1234', 'http://127.0.0.1:1234/v1'),
                ])
                  ActionChip(
                    label: Text(preset.$1, style: const TextStyle(fontSize: 12)),
                    onPressed: () {
                      _endpoint.text = preset.$2;
                      if (_vm.settings.useEmbedded) {
                        _vm.updateSettings(
                          _vm.settings.copyWith(useEmbedded: false),
                        );
                      }
                      _connect();
                    },
                  ),
              ],
            ),
          ),
          const SizedBox(height: 10),
          TextField(
            controller: _endpoint,
            keyboardType: TextInputType.url,
            autocorrect: false,
            decoration: InputDecoration(
              labelText: context.tr(
                'OpenAI API address',
                'Adresse de l’API OpenAI',
              ),
            ),
            onSubmitted: (_) => _connect(),
          ),
          const SizedBox(height: 10),
          TextField(
            controller: _key,
            obscureText: true,
            autocorrect: false,
            decoration: InputDecoration(
              labelText: context.tr('API key', 'Clé API'),
              helperText: context.tr(
                'Required for addresses outside loopback',
                'Obligatoire hors de la boucle locale',
              ),
            ),
            onSubmitted: (_) => _connect(),
          ),
          const SizedBox(height: 10),
          TextField(
            controller: _model,
            decoration: InputDecoration(
              labelText: context.tr('Model ID', 'Identifiant du modèle'),
              hintText: context.tr('Automatic when empty', 'Automatique si vide'),
            ),
            onSubmitted: (_) => _connect(),
          ),
          if (modelIds.isNotEmpty)
            Padding(
              padding: const EdgeInsets.only(top: 10),
              child: DropdownButtonFormField<String>(
                key: ValueKey(selected),
                initialValue: modelIds.contains(selected) ? selected : '',
                isExpanded: true,
                decoration: InputDecoration(
                  labelText: context.tr(
                    'Models available on the server',
                    'Modèles proposés par le serveur',
                  ),
                ),
                items: [
                  DropdownMenuItem(
                    value: '',
                    child: Text(
                      context.tr('Select automatically', 'Sélection automatique'),
                    ),
                  ),
                  for (final id in modelIds)
                    DropdownMenuItem(
                      value: id,
                      child: Text(id, overflow: TextOverflow.ellipsis),
                    ),
                ],
                onChanged: (id) {
                  if (id == null) return;
                  _model.text = id;
                  _connect(model: id);
                },
              ),
            ),
          const SizedBox(height: 12),
          SizedBox(
            width: double.infinity,
            child: FilledButton.icon(
              onPressed:
                  _vm.connectionState == EngineConnectionState.checking ||
                      _vm.isBenchmarking
                  ? null
                  : () {
                      if (_vm.settings.useEmbedded) {
                        _vm.updateSettings(
                          _vm.settings.copyWith(useEmbedded: false),
                        );
                      }
                      _connect();
                    },
              icon: const Icon(Icons.link_rounded),
              label: Text(context.tr('Connect to server', 'Connecter le serveur')),
            ),
          ),
          const SizedBox(height: 8),
        ],
      ),
      if (!_vm.showLocalLibrary) ...[
        const SizedBox(height: 10),
        AppUpdatesCard(viewModel: _vm),
      ],
    ];
  }
}
