import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/apple_engine_ffi.dart';
import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/chat_settings.dart';
import '../../core/quanta_motion.dart';
import '../chat/chat_view_model.dart';
import 'usb_dialog.dart';

class EngineSheet extends StatefulWidget {
  const EngineSheet({super.key, required this.viewModel});

  final ChatViewModel viewModel;

  @override
  State<EngineSheet> createState() => _EngineSheetState();
}

class _EngineSheetState extends State<EngineSheet> {
  ChatViewModel get _vm => widget.viewModel;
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

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        _vm.refreshMemory();
        _vm.refreshLocalModels();
      }
    });
  }

  @override
  void dispose() {
    _endpoint.dispose();
    _key.dispose();
    _model.dispose();
    _modelSearch.dispose();
    super.dispose();
  }

  String? _pairedCompanionLabel(LocalModel model, List<LocalModel> companions) {
    final lower = model.name.toLowerCase();
    if (lower.contains('qwen4') ||
        lower.contains('qwen-4') ||
        lower.contains('qwen_4')) {
      final mtp = companions
          .where((c) => c.name.toLowerCase().contains('mtp') &&
              c.name.toLowerCase().contains('qwen4'))
          .firstOrNull;
      if (mtp != null) {
        return 'MTP · ${mtp.sizeLabel(_vm.settings.language)}';
      }
      final e3 = companions
          .where((c) => c.name.toLowerCase().contains('eagle3') &&
              c.name.toLowerCase().contains('qwen4'))
          .firstOrNull;
      if (e3 != null) {
        return 'EAGLE-3 · ${e3.sizeLabel(_vm.settings.language)}';
      }
    } else if (lower.contains('minicpm5') ||
        lower.contains('minicpm-5') ||
        lower.contains('minicpm_5')) {
      final pred = companions
          .where((c) => c.name.toLowerCase().contains('prefetch'))
          .firstOrNull;
      if (pred != null) {
        return 'Prefetch 2L · ${pred.sizeLabel(_vm.settings.language)}';
      }
    }
    return null;
  }

  Future<void> _purgeRam() async {
    final res = await _vm.purgeRam();
    if (!mounted) return;
    if (res == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            context.tr(
              'RAM purge unavailable on this device.',
              'Purge RAM indisponible sur cet appareil.',
            ),
          ),
        ),
      );
      return;
    }
    final freedMib = (res.freedBytes / (1024 * 1024)).round();
    final availGib = (res.afterBytes / 1073741824).toStringAsFixed(2);
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          freedMib > 0
              ? context.tr(
                  'Freed +$freedMib MiB · $availGib GiB RAM available (${res.killedCount} bg apps trimmed)',
                  '+$freedMib Mio libérés · $availGib Gio RAM dispo (${res.killedCount} apps arrière-plan)',
                )
              : context.tr(
                  'Background apps trimmed · $availGib GiB RAM available',
                  'Arrière-plan purgé · $availGib Gio RAM disponible',
                ),
        ),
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
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            context.tr(
              'Imported drafter: $names (auto-paired on next load)',
              'Drafter importé : $names (associé au prochain chargement)',
            ),
          ),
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
        content: Text(file.name),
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
                  title: context.tr('Models and engine', 'Modèles et moteur'),
                  closeTooltip: context.tr(
                    'Close models',
                    'Fermer les modèles',
                  ),
                ),
                const SizedBox(height: 12),
                if (_vm.showLocalLibrary) ...[
                  SegmentedButton<bool>(
                    segments: [
                      ButtonSegment(
                        value: true,
                        label: Text(
                          context.tr('On this phone', 'Sur le téléphone'),
                        ),
                        icon: const Icon(Icons.phone_android_outlined),
                      ),
                      ButtonSegment(
                        value: false,
                        label: Text(context.tr('Server', 'Serveur')),
                        icon: const Icon(Icons.dns_outlined),
                      ),
                    ],
                    selected: {_vm.settings.useEmbedded},
                    showSelectedIcon: false,
                    onSelectionChanged: _vm.isLoading || _vm.isImporting
                        ? null
                        : (values) {
                            HapticFeedback.selectionClick();
                            _vm.updateSettings(
                              _vm.settings.copyWith(useEmbedded: values.single),
                            );
                            if (!values.single) _vm.refreshModel();
                          },
                  ),
                  const SizedBox(height: 16),
                ],
                AnimatedSwitcher(
                  duration: QuantaMotion.medium,
                  switchInCurve: QuantaMotion.spring,
                  switchOutCurve: Curves.easeInCubic,
                  transitionBuilder: (child, anim) => FadeTransition(
                    opacity: anim,
                    child: SlideTransition(
                      position: Tween<Offset>(
                        begin: const Offset(0, 0.02),
                        end: Offset.zero,
                      ).animate(anim),
                      child: child,
                    ),
                  ),
                  child: Column(
                    key: ValueKey(_vm.settings.useEmbedded),
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: _vm.settings.useEmbedded
                        ? _localSection(context)
                        : _serverSection(context),
                  ),
                ),
                if (_vm.engineError case final error?)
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

  List<Widget> _localSection(BuildContext context) {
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
    final busy = _vm.isLoading || _vm.isImporting || _vm.isBenchmarking;
    final active = _vm.localModel;
    final allModels = _vm.localFiles
        .where((file) => !file.isProjector && !file.isCompanion)
        .toList();
    final mq = _modelQuery.trim().toLowerCase();
    final models = mq.isEmpty
        ? allModels
        : allModels.where((f) => f.name.toLowerCase().contains(mq)).toList();
    final companions = _vm.localFiles
        .where((file) => file.isCompanion)
        .toList();
    final projectors = _vm.localFiles
        .where((file) => file.isProjector)
        .toList();
    final progress = _vm.importProgress;
    final dirs = _vm.modelDirectories;
    return [
      if (_vm.isLoading ||
          _vm.connectionState == EngineConnectionState.connected)
        Card(
          child: Column(
            children: [
              ListTile(
                leading: _vm.isLoading
                    ? const SizedBox.square(
                        dimension: 22,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      )
                    : Icon(
                        _vm.supportsVision == true
                            ? Icons.visibility_outlined
                            : Icons.check_circle_outline,
                      ),
                title: Text(_vm.announcedModel),
                subtitle: !_vm.isLoading
                    ? Text(
                        _vm.supportsVision == true
                            ? context.tr(
                                'Vision enabled · ${_vm.projector ?? 'built in'}',
                                'Vision active · ${_vm.projector ?? 'intégrée'}',
                              )
                            : context.tr(
                                'Ready for text chat',
                                'Prêt pour le chat texte',
                              ),
                      )
                    : null,
                trailing: IconButton(
                  tooltip: _vm.isLoading
                      ? context.tr('Cancel loading', 'Annuler le chargement')
                      : context.tr('Unload model', 'Décharger le modèle'),
                  onPressed: _vm.unloadModel,
                  icon: const Icon(Icons.stop_circle_outlined),
                ),
              ),
              if (!_vm.isLoading)
                Padding(
                  padding: const EdgeInsets.fromLTRB(12, 0, 12, 10),
                  child: FilledButton(
                    onPressed: () => Navigator.pop(context),
                    child: Text(context.tr('Open chat', 'Ouvrir le chat')),
                  ),
                ),
            ],
          ),
        ),
      if (_vm.usbSession case final session?)
        OutlinedButton.icon(
          onPressed: () => showDialog<void>(
            context: context,
            builder: (_) => UsbDialog(
              session: session,
              onRotateKey: _vm.rotateUsbApiKey,
              onLoadBridgeStatus: _vm.bridgeStatus,
              onSetWifiBridge: _vm.setWifiBridge,
              onSetBluetoothBridge: _vm.setBluetoothBridge,
              onOpenBluetoothSettings: _vm.openBluetoothSettings,
            ),
          ),
          icon: const Icon(Icons.hub_outlined),
          label: Text(
            context.tr(
              'Compute Server (USB-C · Wi-Fi · BT)',
              'Serveur API (USB-C · Wi-Fi · BT)',
            ),
          ),
        ),
      const SizedBox(height: 6),
      Row(
        children: [
          Expanded(
            child: FilledButton.icon(
              onPressed: busy ? null : _import,
              icon: const Icon(Icons.file_open_outlined),
              label: Text(
                context.tr('Import GGUF / .pack', 'Importer GGUF / .pack'),
              ),
            ),
          ),
          const SizedBox(width: 8),
          IconButton.filledTonal(
            tooltip: context.tr('Rescan model folders', 'Rescanner les dossiers'),
            onPressed: busy ? null : _vm.refreshLocalModels,
            icon: const Icon(Icons.folder_open_rounded),
          ),
        ],
      ),
      if (dirs != null && dirs.dropFolder.isNotEmpty) ...[
        const SizedBox(height: 8),
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
          decoration: BoxDecoration(
            color: Theme.of(context).colorScheme.surfaceContainerHighest.withValues(alpha: 0.45),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(
              color: Theme.of(context).dividerColor.withValues(alpha: 0.5),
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
                        fontSize: 11.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    Text(
                      dirs.dropFolder.replaceFirst('/storage/emulated/0', ''),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 11,
                      ),
                    ),
                  ],
                ),
              ),
              IconButton(
                visualDensity: VisualDensity.compact,
                tooltip: context.tr('Copy folder path', 'Copier le chemin'),
                icon: const Icon(Icons.copy_outlined, size: 17),
                onPressed: () {
                  Clipboard.setData(ClipboardData(text: dirs.dropFolder));
                  ScaffoldMessenger.of(context).showSnackBar(
                    SnackBar(
                      content: Text(
                        context.tr(
                          'Model folder path copied',
                          'Chemin du dossier modèles copié',
                        ),
                      ),
                      duration: const Duration(seconds: 2),
                    ),
                  );
                },
              ),
            ],
          ),
        ),
      ],
      if (allModels.length >= 3) ...[
        const SizedBox(height: 8),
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
      ],
      if (_vm.isImporting) ...[
        const SizedBox(height: 10),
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
      ] else if (allModels.isEmpty) ...[
        const SizedBox(height: 8),
        Text(
          context.tr(
            'Import a GGUF model (Qwen4, MiniCPM5, or Inkling) or drop files directly into the USB folder above. Companion .pack / MTP drafters pair automatically.',
            'Importez un modèle GGUF (Qwen4, MiniCPM5 ou Inkling) ou déposez les fichiers directement dans le dossier USB ci-dessus. Les drafters .pack / MTP sont associés automatiquement.',
          ),
        ),
      ],
      for (final file in models)
        _modelTile(
          file,
          busy,
          active?.id == file.id &&
              (_vm.isLoading ||
                  _vm.connectionState == EngineConnectionState.connected),
          _pairedCompanionLabel(file, companions),
        ),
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
      const SizedBox(height: 8),
      _calibrationPanel(context, busy),
      const SizedBox(height: 8),
      _memoryPanel(context),
      ExpansionTile(
        title: Text(context.tr('Load settings', 'Paramètres de chargement')),
        subtitle: Text(
          context.tr(
            'Apply on the next load',
            'Appliqués au prochain chargement',
          ),
        ),
        children: [
          SwitchListTile(
            title: Text(
              context.tr(
                'Simultaneous Hybrid CPU + Vulkan GPU',
                'Mode hybride simultané CPU + GPU Vulkan',
              ),
            ),
            subtitle: Text(
              context.tr(
                'Zero-penalty HOST_CACHED UMA: keeps ~20 tok/s CPU decode while running CPU + Adreno/Vulkan GPU in parallel during prefill (+37%).',
                'HOST_CACHED sans perte : garde le décodage CPU (~20 tok/s) et exécute CPU + GPU Vulkan en simultané pendant le prefill (+37 %).',
              ),
            ),
            value: _vm.settings.useGpuPrefill,
            onChanged: busy
                ? null
                : (value) => _vm.updateSettings(
                    _vm.settings.copyWith(useGpuPrefill: value),
                  ),
          ),
          SwitchListTile(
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
          ListTile(
            title: Text(context.tr('Context window', 'Fenêtre de contexte')),
            subtitle: Text(
              context.tr(
                'Up to 128k via paged UFS NAND spill beyond hot RAM.',
                'Jusqu’à 128k grâce au débordement paginé sur stockage UFS.',
              ),
            ),
            trailing: DropdownButton<int>(
              value: const [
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
              ].contains(_vm.settings.contextSize)
                  ? _vm.settings.contextSize
                  : 4096,
              items:
                  const [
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
                      ]
                      .map(
                        (size) => DropdownMenuItem(
                          value: size,
                          child: Text(size == 131072 ? '128k (131072)' : '$size'),
                        ),
                      )
                      .toList(),
              onChanged: busy
                  ? null
                  : (value) {
                      if (value != null) {
                        _vm.updateSettings(
                          _vm.settings.copyWith(contextSize: value),
                        );
                      }
                    },
            ),
          ),
          _threadSetting(
            context,
            title: context.tr('Decode threads', 'Threads de décodage'),
            current: _vm.settings.threads,
            busy: busy,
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
              context.tr('Alphabet / language codec', 'Alphabet / langue du modèle'),
            ),
            subtitle: Text(
              context.tr(
                'Evicts unused script weights from RAM on the same GGUF (reload to apply).',
                'Évince les alphabets inutilisés de la RAM sur le même GGUF (rechargez pour appliquer).',
              ),
            ),
            trailing: DropdownButton<String>(
              value: CodecProfile.presets.any((p) => p.spec == _vm.settings.codecSpec)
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
          ListTile(
            title: Text(
              context.tr('RAM reservation (Priority mode)', 'Réservation RAM (Mode prioritaire)'),
            ),
            subtitle: Text(
              context.tr(
                'Pins hot model weights in protected anonymous RAM so Android/OneUI stops evicting them to flash (reload to apply).',
                'Épingle les poids chauds en RAM anonyme protégée pour empêcher Android/OneUI de les évincer vers le flash (rechargez pour appliquer).',
              ),
            ),
            trailing: DropdownButton<int>(
              value: const [-1, 0, 2, 3, 4, 5, 6, 8].contains(_vm.settings.ramReserveGib)
                  ? _vm.settings.ramReserveGib
                  : -1,
              items: [
                DropdownMenuItem<int>(
                  value: -1,
                  child: Text(context.tr('Auto (zero-swap)', 'Auto (zéro swap)')),
                ),
                DropdownMenuItem<int>(
                  value: 0,
                  child: Text(context.tr('Off (OS mmap)', 'Désactivé (mmap)')),
                ),
                for (final gib in const [2, 3, 4, 5, 6, 8])
                  DropdownMenuItem<int>(
                    value: gib,
                    child: Text('$gib ${context.tr('GiB', 'Gio')}'),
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
        ],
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
                            ScaffoldMessenger.of(context).showSnackBar(
                              SnackBar(
                                content: Text(
                                  context.tr(
                                    'Optimal settings applied (reload model to activate)',
                                    'Réglages optimaux appliqués (rechargez le modèle)',
                                  ),
                                ),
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
                  if ((memory?.vkLockedMib ?? 0) > 0)
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 7,
                        vertical: 2,
                      ),
                      decoration: BoxDecoration(
                        color: const Color(0xFF2D6A4F).withValues(alpha: 0.14),
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Text(
                        'Vulkan ${(memory!.vkLockedMib / 1024).toStringAsFixed(1)}G',
                        style: const TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 10.5,
                          fontWeight: FontWeight.w700,
                          color: Color(0xFF2D6A4F),
                        ),
                      ),
                    ),
                ],
              ),
              subtitle: Text(
                memory != null && memory.swapUsed > 64 * 1024 * 1024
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
              Row(
                children: [
                  Text(
                    context.tr('Optimized ARM engine', 'Moteur ARM optimisé'),
                  ),
                  if (memory!.quantaCoreIsa != 'portable') ...[
                    const SizedBox(width: 6),
                    Text(
                      '(${memory.quantaCoreIsa})',
                      style: Theme.of(context).textTheme.bodySmall,
                    ),
                  ],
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
                      : context.tr(
                          'Exempt Tarkh from battery throttling for max tok/s',
                          'Exclure Tarkh des restrictions batterie pour un débit maximal',
                        ),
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
            if ((memory?.thermalStatus ?? 0) >= 2)
              Padding(
                padding: const EdgeInsets.only(top: 4),
                child: Text(
                  memory!.thermalStatus >= 3
                      ? context.tr(
                          'Thermal throttling: severe heat detected',
                          'Bridé thermiquement : forte chauffe détectée',
                        )
                      : context.tr(
                          'Phone is warm: speed may decrease',
                          'Téléphone chaud : le débit peut baisser',
                        ),
                  style: TextStyle(
                    color: Theme.of(context).colorScheme.error,
                    fontWeight: FontWeight.w600,
                  ),
                ),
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
                  onPressed: _vm.canPurgeContext ? _vm.purgeContextCache : null,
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
                  onPressed: _vm.unloadModel,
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
    String? pairedDrafter,
  ) {
    final sizeText = file.parts > 1
        ? context.tr(
            '${file.sizeLabel(_vm.settings.language)} · ${file.parts} shards',
            '${file.sizeLabel(_vm.settings.language)} · ${file.parts} parties',
          )
        : file.sizeLabel(_vm.settings.language);
    final srcBadge = file.isFromFolder
        ? context.tr('USB Folder', 'Dossier USB')
        : context.tr('Imported', 'Importé');
    return ListTile(
      selected: active,
      leading: Icon(active ? Icons.memory_rounded : Icons.memory_outlined),
      title: Text(file.name),
      subtitle: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          Text('$sizeText · $srcBadge'),
          if (pairedDrafter != null)
            Text(
              '⚡ $pairedDrafter',
              style: const TextStyle(
                fontFamily: 'monospace',
                fontSize: 11,
                fontWeight: FontWeight.w600,
                color: Color(0xFF2D6A4F),
              ),
            ),
        ],
      ),
      onTap: busy || active ? null : () => _vm.loadModel(file),
      trailing: PopupMenuButton<String>(
        tooltip: context.tr('Model options', 'Options du modèle'),
        enabled: !busy,
        onSelected: (action) {
          if (action == 'vision') {
            _chooseProjector(file);
          } else {
            _delete(file);
          }
        },
        itemBuilder: (_) => [
          if (!file.requiresQuantaCore)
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
              file.isFromFolder
                  ? context.tr('Delete file', 'Supprimer le fichier')
                  : context.tr('Remove the copy', 'Retirer la copie'),
            ),
          ),
        ],
      ),
    );
  }

  List<Widget> _serverSection(BuildContext context) {
    final modelIds = _vm.remoteModels.map((model) => model.id).toList();
    final selected = _model.text.trim();
    return [
      Text(
        context.tr('Quick presets', 'Préréglages rapides'),
        style: Theme.of(context).textTheme.labelMedium,
      ),
      const SizedBox(height: 6),
      Wrap(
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
                _connect();
              },
            ),
        ],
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
      FilledButton.icon(
        onPressed:
            _vm.connectionState == EngineConnectionState.checking ||
                _vm.isBenchmarking
            ? null
            : _connect,
        icon: const Icon(Icons.link_rounded),
        label: Text(context.tr('Connect to server', 'Connecter le serveur')),
      ),
      if (_vm.connectionState == EngineConnectionState.connected)
        ListTile(
          contentPadding: EdgeInsets.zero,
          leading: const Icon(Icons.check_circle_outline),
          title: Text(_vm.announcedModel),
          subtitle: Text(
            _vm.supportsVision == true
                ? context.tr('Vision enabled', 'Vision active')
                : context.tr('Server connected', 'Serveur connecté'),
          ),
          trailing: IconButton(
            tooltip: context.tr('Copy address', 'Copier l’adresse'),
            icon: const Icon(Icons.copy_outlined),
            onPressed: () => Clipboard.setData(
              ClipboardData(text: _vm.policy.openaiBaseUrl),
            ),
          ),
        ),
    ];
  }
}
