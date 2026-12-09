import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/image_service.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/attachment.dart';
import '../../core/quanta_theme.dart';

class ImageStudioSheet extends StatefulWidget {
  const ImageStudioSheet({
    super.key,
    required this.onAttachImage,
    this.defaultPeerUrl,
    this.defaultApiKey = '',
    this.service,
  });

  final void Function(QuantaAttachment attachment, String prompt) onAttachImage;
  final String? defaultPeerUrl;
  final String defaultApiKey;
  final ImageStudioService? service;

  @override
  State<ImageStudioSheet> createState() => _ImageStudioSheetState();
}

class _ImageStudioSheetState extends State<ImageStudioSheet> {
  late final ImageStudioService _service =
      widget.service ?? ImageStudioService();
  final _promptCtrl = TextEditingController();
  final _peerUrlCtrl = TextEditingController();

  ImageEngineStatus _localStatus = const ImageEngineStatus();
  bool _useRemotePeer = false;
  int _resolution = 512;
  int _steps = 4;
  bool _transparentRgba = false;
  bool _showCheckerboard = true;
  bool _generating = false;
  String? _error;
  ImageGenerationResult? _result;

  static const _presets = <({String labelEn, String labelFr, bool rgba, String prompt})>[
    (
      labelEn: 'Swiss Poster',
      labelFr: 'Affiche Suisse',
      rgba: false,
      prompt:
          'Minimalist Swiss International Style exhibition poster on off-white matte paper, bold black grotesque headline "ARCHITECTURE DU SILENCE", subtitle "GENÈVE · 2026", thin vermilion horizontal rule, crisp editorial grid.',
    ),
    (
      labelEn: 'Mobile UI',
      labelFr: 'UI Mobile',
      rgba: false,
      prompt:
          'Dark-mode Swiss monochrome fintech mobile app UI screenshot, obsidian background with 1px hairline borders, header "TARKH PAY", large balance "€ 12,480.50", pill buttons "SEND", "SWAP", "VAULT".',
    ),
    (
      labelEn: 'RGBA Cutout',
      labelFr: 'Détourage RGBA',
      rgba: true,
      prompt:
          'Minimalist matte black over-ear wireless studio headphones with brushed aluminum hinges, crisp studio three-quarter shot',
    ),
    (
      labelEn: 'Packaging',
      labelFr: 'Packaging',
      rgba: false,
      prompt:
          'Minimalist matte ivory specialty coffee pouch on a clean light concrete studio pedestal, sharp black Swiss typography "KIGEN ROASTERS" and "ETHIOPIA · 250g".',
    ),
  ];

  @override
  void initState() {
    super.initState();
    if (widget.defaultPeerUrl != null && widget.defaultPeerUrl!.isNotEmpty) {
      _peerUrlCtrl.text = widget.defaultPeerUrl!;
    }
    unawaited(_refreshStatus());
  }

  @override
  void dispose() {
    _promptCtrl.dispose();
    _peerUrlCtrl.dispose();
    super.dispose();
  }

  Future<void> _refreshStatus() async {
    final st = await _service.localStatus();
    if (!mounted) return;
    setState(() {
      _localStatus = st;
      if (!st.modelsReady && _peerUrlCtrl.text.trim().isNotEmpty) {
        _useRemotePeer = true;
      }
    });
  }

  Future<void> _generate() async {
    final prompt = _promptCtrl.text.trim();
    if (prompt.isEmpty) {
      setState(
        () => _error = context.tr(
          'Describe the image or design to generate.',
          'Décrivez l’image ou le design à générer.',
        ),
      );
      return;
    }
    FocusScope.of(context).unfocus();
    setState(() {
      _generating = true;
      _error = null;
    });
    try {
      final req = ImageGenerationRequest(
        prompt: prompt,
        width: _resolution,
        height: _resolution,
        steps: _steps,
        transparent: _transparentRgba,
      );
      final ImageGenerationResult res;
      if (_useRemotePeer) {
        final rawUrl = _peerUrlCtrl.text.trim();
        if (rawUrl.isEmpty) {
          throw FormatException(
            context.tr(
              'Enter a Tarkh Image Server URL (e.g. http://192.168.1.20:8090).',
              'Entrez l’URL d’un serveur Image Tarkh (ex. http://192.168.1.20:8090).',
            ),
          );
        }
        res = await _service.generateRemote(
          baseUrl: Uri.parse(rawUrl),
          request: req,
          apiKey: widget.defaultApiKey,
        );
      } else {
        res = await _service.generateLocal(req);
      }
      if (!mounted) return;
      HapticFeedback.lightImpact();
      setState(() {
        _result = res;
        _generating = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = e.toString();
        _generating = false;
      });
    }
  }

  Future<void> _cancel() async {
    if (!_useRemotePeer) {
      await _service.cancelLocal();
    }
    if (!mounted) return;
    setState(() => _generating = false);
  }

  void _attachResult() {
    final res = _result;
    if (res == null) return;
    final att = QuantaAttachment.fromImageBytes(
      name: 'tarkh_${res.width}x${res.height}_${res.steps}s.png',
      mime: 'image/png',
      bytes: res.pngBytes,
    );
    widget.onAttachImage(att, _promptCtrl.text.trim());
    Navigator.of(context).pop();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final qc = theme.extension<QuantaColors>()!;
    final isLocalReady = _localStatus.modelsReady;

    return DraggableScrollableSheet(
      expand: false,
      initialChildSize: 0.88,
      minChildSize: 0.55,
      maxChildSize: 0.96,
      builder: (context, scrollCtrl) {
        return Material(
          color: scheme.surface,
          shape: RoundedRectangleBorder(
            borderRadius: const BorderRadius.vertical(top: Radius.circular(20)),
            side: BorderSide(color: qc.border),
          ),
          clipBehavior: Clip.antiAlias,
          child: ListView(
            controller: scrollCtrl,
            padding: EdgeInsets.fromLTRB(
              18,
              12,
              18,
              MediaQuery.of(context).viewInsets.bottom + 24,
            ),
            children: [
              Center(
                child: Container(
                  width: 36,
                  height: 4,
                  decoration: BoxDecoration(
                    color: qc.border,
                    borderRadius: BorderRadius.circular(2),
                  ),
                ),
              ),
              const SizedBox(height: 14),
              Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          context.tr('Tarkh Image Studio', 'Studio Image Tarkh'),
                          style: TextStyle(
                            fontSize: 17,
                            fontWeight: FontWeight.w700,
                            letterSpacing: -0.3,
                            color: scheme.onSurface,
                          ),
                        ),
                        const SizedBox(height: 2),
                        Text(
                          'Ming-Image-0.2-Design · Turbo RGBA',
                          style: TextStyle(
                            fontSize: 11.5,
                            color: qc.mutedText,
                            fontFeatures: const [FontFeature.tabularFigures()],
                          ),
                        ),
                      ],
                    ),
                  ),
                  _BackendPill(
                    label: _useRemotePeer
                        ? 'PEER GPU'
                        : isLocalReady
                        ? (_localStatus.isTurbo ? 'VULKAN TURBO' : 'VULKAN LOCAL')
                        : context.tr('SETUP', 'CONFIG'),
                    active: _useRemotePeer || isLocalReady,
                    qc: qc,
                    scheme: scheme,
                  ),
                ],
              ),
              const SizedBox(height: 14),
              // Mode selector: Local Vulkan vs Peer GPU (RTX 3090 LAN)
              Row(
                children: [
                  Expanded(
                    child: _SegChip(
                      label: context.tr('On-Device Vulkan', 'Vulkan Local'),
                      selected: !_useRemotePeer,
                      onTap: () => setState(() => _useRemotePeer = false),
                      qc: qc,
                      scheme: scheme,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: _SegChip(
                      label: context.tr('Peer GPU (LAN)', 'Peer GPU (Wi-Fi)'),
                      selected: _useRemotePeer,
                      onTap: () => setState(() => _useRemotePeer = true),
                      qc: qc,
                      scheme: scheme,
                    ),
                  ),
                ],
              ),
              if (_useRemotePeer) ...[
                const SizedBox(height: 10),
                TextField(
                  controller: _peerUrlCtrl,
                  style: const TextStyle(fontSize: 13),
                  decoration: InputDecoration(
                    isDense: true,
                    labelText: context.tr(
                      'Peer Image Server URL',
                      'URL serveur Image Peer',
                    ),
                    hintText: 'http://192.168.1.20:8090',
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(10),
                    ),
                  ),
                ),
              ] else if (!isLocalReady) ...[
                const SizedBox(height: 10),
                Container(
                  padding: const EdgeInsets.all(11),
                  decoration: BoxDecoration(
                    color: qc.surfaceMuted,
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: qc.border),
                  ),
                  child: Text(
                    context.tr(
                      'Place Ming-Image-0.2 Turbo GGUF + encoder + RGBA VAE + tokenizer.json in the Tarkh models folder, or switch to Peer GPU (LAN) to run on your RTX 3090.',
                      'Placez les fichiers Ming-Image-0.2 Turbo GGUF + encodeur + VAE RGBA + tokenizer.json dans le dossier modèles Tarkh, ou basculez sur Peer GPU (Wi-Fi) pour utiliser vos RTX 3090.',
                    ),
                    style: TextStyle(fontSize: 12, color: qc.mutedText, height: 1.35),
                  ),
                ),
              ],
              const SizedBox(height: 14),
              // Quick design presets
              SizedBox(
                height: 32,
                child: ListView.separated(
                  scrollDirection: Axis.horizontal,
                  itemCount: _presets.length,
                  separatorBuilder: (_, _) => const SizedBox(width: 6),
                  itemBuilder: (context, i) {
                    final preset = _presets[i];
                    return ActionChip(
                      visualDensity: VisualDensity.compact,
                      label: Text(
                        context.tr(preset.labelEn, preset.labelFr),
                        style: const TextStyle(fontSize: 11.5),
                      ),
                      onPressed: () {
                        setState(() {
                          _promptCtrl.text = preset.prompt;
                          _transparentRgba = preset.rgba;
                          if (preset.rgba && _resolution < 768) _resolution = 768;
                        });
                      },
                    );
                  },
                ),
              ),
              const SizedBox(height: 10),
              TextField(
                controller: _promptCtrl,
                minLines: 2,
                maxLines: 5,
                style: const TextStyle(fontSize: 13.5, height: 1.35),
                decoration: InputDecoration(
                  hintText: context.tr(
                    'Poster, UI screen, packaging, or transparent RGBA asset…',
                    'Affiche, écran UI, packaging, ou objet transparent RGBA…',
                  ),
                  border: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                ),
              ),
              const SizedBox(height: 12),
              // Resolution & steps row
              Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          context.tr('RESOLUTION', 'RÉSOLUTION'),
                          style: TextStyle(
                            fontSize: 10,
                            fontWeight: FontWeight.w600,
                            letterSpacing: 0.7,
                            color: qc.mutedText,
                          ),
                        ),
                        const SizedBox(height: 6),
                        Row(
                          children: [
                            for (final r in const [512, 768, 1024]) ...[
                              Expanded(
                                child: _SegChip(
                                  label: '$r²',
                                  selected: _resolution == r,
                                  onTap: () => setState(() => _resolution = r),
                                  qc: qc,
                                  scheme: scheme,
                                ),
                              ),
                              if (r != 1024) const SizedBox(width: 4),
                            ],
                          ],
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          context.tr('STEPS', 'ÉTAPES'),
                          style: TextStyle(
                            fontSize: 10,
                            fontWeight: FontWeight.w600,
                            letterSpacing: 0.7,
                            color: qc.mutedText,
                          ),
                        ),
                        const SizedBox(height: 6),
                        Row(
                          children: [
                            for (final s in const [4, 8, 12]) ...[
                              Expanded(
                                child: _SegChip(
                                  label: s == 4 ? '4⚡' : '${s}s',
                                  selected: _steps == s,
                                  onTap: () => setState(() => _steps = s),
                                  qc: qc,
                                  scheme: scheme,
                                ),
                              ),
                              if (s != 12) const SizedBox(width: 4),
                            ],
                          ],
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 10),
              SwitchListTile.adaptive(
                contentPadding: EdgeInsets.zero,
                dense: true,
                title: Text(
                  context.tr(
                    'Transparent RGBA background (native 4-ch PNG)',
                    'Fond transparent RGBA (PNG 4 canaux natif)',
                  ),
                  style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w500),
                ),
                value: _transparentRgba,
                onChanged: (v) => setState(() {
                  _transparentRgba = v;
                  // Phase 0 empirical finding: Ming-Image-0.2 RGBA alpha transparency stays crisp at >=768px
                  // (collapses to opaque white at 512px). Auto-promote to 768px when RGBA is enabled.
                  if (v && _resolution < 768) _resolution = 768;
                }),
              ),
              const SizedBox(height: 8),
              SizedBox(
                height: 44,
                child: FilledButton.icon(
                  onPressed: _generating ? _cancel : _generate,
                  icon: Icon(
                    _generating ? Icons.stop_rounded : Icons.auto_awesome_rounded,
                    size: 18,
                  ),
                  label: Text(
                    _generating
                        ? context.tr('Cancel generation', 'Annuler la génération')
                        : context.tr(
                            'Generate $_resolution×$_resolution · $_steps steps',
                            'Générer $_resolution×$_resolution · $_steps étapes',
                          ),
                  ),
                ),
              ),
              if (_generating) ...[
                const SizedBox(height: 12),
                const LinearProgressIndicator(minHeight: 3),
                const SizedBox(height: 6),
                Text(
                  context.tr(
                    'Encoding prompt → Denoising ($_steps steps) → Decoding RGBA…',
                    'Encodage prompt → Débruitage ($_steps étapes) → Décodage RGBA…',
                  ),
                  style: TextStyle(fontSize: 11.5, color: qc.mutedText),
                ),
              ],
              if (_error != null) ...[
                const SizedBox(height: 12),
                Container(
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: qc.err.withValues(alpha: 0.1),
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: qc.err.withValues(alpha: 0.35)),
                  ),
                  child: Text(
                    _error!,
                    style: TextStyle(fontSize: 12, color: qc.err),
                  ),
                ),
              ],
              if (_result != null) ...[
                const SizedBox(height: 16),
                ClipRRect(
                  borderRadius: BorderRadius.circular(12),
                  child: Container(
                    decoration: BoxDecoration(
                      border: Border.all(color: qc.border),
                      borderRadius: BorderRadius.circular(12),
                    ),
                    child: AspectRatio(
                      aspectRatio: 1,
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          if (_showCheckerboard)
                            CustomPaint(painter: _AlphaCheckerPainter()),
                          Image.memory(
                            _result!.pngBytes,
                            fit: BoxFit.contain,
                            filterQuality: FilterQuality.high,
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 8),
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        '${_result!.elapsedSeconds.toStringAsFixed(1)}s · ${_result!.width}×${_result!.height} · ${_result!.steps}s · ${_result!.backend}',
                        style: TextStyle(
                          fontSize: 11.5,
                          color: qc.mutedText,
                          fontFeatures: const [FontFeature.tabularFigures()],
                        ),
                      ),
                    ),
                    TextButton(
                      onPressed: () =>
                          setState(() => _showCheckerboard = !_showCheckerboard),
                      child: Text(
                        _showCheckerboard
                            ? context.tr('Solid BG', 'Fond uni')
                            : context.tr('Alpha Grid', 'Damier RGBA'),
                        style: const TextStyle(fontSize: 11.5),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 6),
                Row(
                  children: [
                    Expanded(
                      child: OutlinedButton.icon(
                        onPressed: _attachResult,
                        icon: const Icon(Icons.add_photo_alternate_outlined, size: 17),
                        label: Text(
                          context.tr('Attach to Chat', 'Joindre au chat'),
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    OutlinedButton.icon(
                      onPressed: _generate,
                      icon: const Icon(Icons.refresh_rounded, size: 17),
                      label: Text(context.tr('New seed', 'Nouveau seed')),
                    ),
                  ],
                ),
              ],
            ],
          ),
        );
      },
    );
  }
}

class _BackendPill extends StatelessWidget {
  const _BackendPill({
    required this.label,
    required this.active,
    required this.qc,
    required this.scheme,
  });

  final String label;
  final bool active;
  final QuantaColors qc;
  final ColorScheme scheme;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
      decoration: BoxDecoration(
        color: active ? scheme.onSurface : qc.surfaceMuted,
        borderRadius: BorderRadius.circular(6),
        border: Border.all(color: qc.border),
      ),
      child: Text(
        label,
        style: TextStyle(
          fontSize: 10,
          fontWeight: FontWeight.w700,
          letterSpacing: 0.6,
          color: active ? scheme.surface : qc.mutedText,
        ),
      ),
    );
  }
}

class _SegChip extends StatelessWidget {
  const _SegChip({
    required this.label,
    required this.selected,
    required this.onTap,
    required this.qc,
    required this.scheme,
  });

  final String label;
  final bool selected;
  final VoidCallback onTap;
  final QuantaColors qc;
  final ColorScheme scheme;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(8),
      child: Container(
        height: 32,
        alignment: Alignment.center,
        decoration: BoxDecoration(
          color: selected ? scheme.onSurface : qc.surfaceElevated,
          borderRadius: BorderRadius.circular(8),
          border: Border.all(color: selected ? scheme.onSurface : qc.border),
        ),
        child: Text(
          label,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            fontSize: 12,
            fontWeight: FontWeight.w600,
            color: selected ? scheme.surface : scheme.onSurface,
          ),
        ),
      ),
    );
  }
}

class _AlphaCheckerPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    const cell = 14.0;
    final light = Paint()..color = const Color(0xFFE6E6E6);
    final dark = Paint()..color = const Color(0xFFC8C8C8);
    canvas.drawRect(Offset.zero & size, light);
    for (double y = 0; y < size.height; y += cell) {
      for (double x = 0; x < size.width; x += cell) {
        if ((((x / cell).floor() + (y / cell).floor()) & 1) == 1) {
          canvas.drawRect(Rect.fromLTWH(x, y, cell, cell), dark);
        }
      }
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}
