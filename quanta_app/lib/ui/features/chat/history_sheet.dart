import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/chat_archive.dart';
import '../../../domain/models/app_language.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import 'chat_view_model.dart';

class HistorySheet extends StatefulWidget {
  const HistorySheet({super.key, required this.viewModel});

  final ChatViewModel viewModel;

  @override
  State<HistorySheet> createState() => _HistorySheetState();
}

class _HistorySheetState extends State<HistorySheet> {
  late Future<List<SavedChat>> _chats = widget.viewModel.listChats();
  final _searchCtrl = TextEditingController();
  final Set<String> _selected = {};
  String _query = '';
  bool _selecting = false;
  bool _busy = false;

  @override
  void dispose() {
    _searchCtrl.dispose();
    super.dispose();
  }

  void _reload() {
    setState(() {
      _selected.clear();
      _selecting = false;
      _chats = widget.viewModel.listChats();
    });
  }

  Future<void> _open(SavedChat chat) async {
    if (_busy) return;
    if (_selecting) {
      setState(() {
        if (!_selected.remove(chat.id)) _selected.add(chat.id);
      });
      return;
    }
    setState(() => _busy = true);
    try {
      await widget.viewModel.openChat(chat.id);
      if (mounted) Navigator.pop(context);
    } catch (_) {
      if (mounted) {
        setState(() => _busy = false);
        _showSnack(
          context.tr(
            'Could not open this chat.',
            'Impossible d’ouvrir cette discussion.',
          ),
        );
      }
    }
  }

  Future<void> _deleteSingle(SavedChat chat, {bool confirm = true}) async {
    if (confirm) {
      final confirmed = await showDialog<bool>(
        context: context,
        builder: (context) => AlertDialog(
          title: Text(
            context.tr('Delete this chat?', 'Supprimer cette discussion ?'),
          ),
          content: Text(chat.title),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(context),
              child: Text(context.tr('Cancel', 'Annuler')),
            ),
            FilledButton(
              onPressed: () => Navigator.pop(context, true),
              child: Text(context.tr('Delete', 'Supprimer')),
            ),
          ],
        ),
      );
      if (confirmed != true || !mounted) return;
    }
    try {
      await widget.viewModel.deleteChat(chat.id);
      if (mounted) _reload();
    } catch (_) {
      if (mounted) {
        _showSnack(
          context.tr(
            'Could not delete this chat.',
            'Impossible de supprimer cette discussion.',
          ),
        );
      }
    }
  }

  Future<void> _deleteSelected() async {
    if (_selected.isEmpty || _busy) return;
    final count = _selected.length;
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text(
          context.tr(
            'Delete $count selected chats?',
            'Supprimer $count discussions sélectionnées ?',
          ),
        ),
        content: Text(
          context.tr(
            'Their saved KV prompt caches will also be freed.',
            'Leurs caches de prompt KV seront également libérés.',
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: Text(context.tr('Cancel', 'Annuler')),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: Text(context.tr('Delete ($count)', 'Supprimer ($count)')),
          ),
        ],
      ),
    );
    if (confirmed != true || !mounted) return;
    setState(() => _busy = true);
    try {
      await widget.viewModel.deleteChats(_selected);
      if (mounted) {
        setState(() => _busy = false);
        _reload();
        _showSnack(
          context.tr('$count chats deleted', '$count discussions supprimées'),
        );
      }
    } catch (_) {
      if (mounted) {
        setState(() => _busy = false);
        _showSnack(
          context.tr(
            'Could not delete selected chats.',
            'Impossible de supprimer la sélection.',
          ),
        );
      }
    }
  }

  Future<void> _purgeAll(int totalCount) async {
    if (totalCount == 0 || _busy) return;
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text(
          context.tr(
            'Purge all $totalCount chats?',
            'Purger les $totalCount discussions ?',
          ),
        ),
        content: Text(
          context.tr(
            'Deletes all saved chat history and clears cached prompt states on this device.',
            'Supprime tout l’historique et purge les caches de contexte sur cet appareil.',
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: Text(context.tr('Cancel', 'Annuler')),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: Text(context.tr('Purge all', 'Tout purger')),
          ),
        ],
      ),
    );
    if (confirmed != true || !mounted) return;
    setState(() => _busy = true);
    try {
      await widget.viewModel.purgeAllChats();
      if (mounted) {
        setState(() => _busy = false);
        _reload();
        _showSnack(
          context.tr(
            'All chats and prompt caches purged',
            'Discussions et caches purgés',
          ),
        );
      }
    } catch (_) {
      if (mounted) {
        setState(() => _busy = false);
        _showSnack(
          context.tr(
            'Could not purge chats.',
            'Impossible de purger les discussions.',
          ),
        );
      }
    }
  }

  void _showSnack(String message) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(message), duration: const Duration(seconds: 2)),
    );
  }

  @override
  Widget build(BuildContext context) => DraggableScrollableSheet(
    expand: false,
    initialChildSize: 0.72,
    minChildSize: 0.45,
    maxChildSize: 0.94,
    builder: (context, controller) => SafeArea(
      top: false,
      child: FutureBuilder<List<SavedChat>>(
        future: _chats,
        builder: (context, snapshot) {
          final allChats = snapshot.data;
          final chats = allChats == null
              ? null
              : _query.trim().isEmpty
                  ? allChats
                  : allChats.where((c) => c.matchesQuery(_query)).toList();
          final activeId = widget.viewModel.activeChatId;
          final qc = Theme.of(context).extension<QuantaColors>();
          return ListView(
            controller: controller,
            physics: const BouncingScrollPhysics(
              parent: AlwaysScrollableScrollPhysics(),
            ),
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 20),
            children: [
              QuantaSheetHeader(
                title: allChats != null && allChats.isNotEmpty
                    ? '${context.tr('Chats', 'Discussions')} (${allChats.length})'
                    : context.tr('Chats', 'Discussions'),
                closeTooltip: context.tr(
                  'Close history',
                  'Fermer l’historique',
                ),
                trailing: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    if (!_selecting)
                      QuantaPressScale(
                        haptic: true,
                        onTap: _busy
                            ? null
                            : () {
                                widget.viewModel.clearChat();
                                Navigator.pop(context);
                              },
                        child: FilledButton.tonalIcon(
                          onPressed: _busy
                              ? null
                              : () {
                                  HapticFeedback.selectionClick();
                                  widget.viewModel.clearChat();
                                  Navigator.pop(context);
                                },
                          icon: const Icon(Icons.add_rounded, size: 17),
                          label: Text(context.tr('New', 'Nouveau')),
                        ),
                      ),
                    if (allChats != null && allChats.isNotEmpty) ...[
                      const SizedBox(width: 2),
                      IconButton(
                        visualDensity: VisualDensity.compact,
                        tooltip: _selecting
                            ? context.tr(
                                'Cancel selection',
                                'Annuler la sélection',
                              )
                            : context.tr(
                                'Select multiple',
                                'Sélection multiple',
                              ),
                        icon: Icon(
                          _selecting
                              ? Icons.check_box_outlined
                              : Icons.checklist_rounded,
                          size: 20,
                        ),
                        onPressed: _busy
                            ? null
                            : () {
                                HapticFeedback.selectionClick();
                                setState(() {
                                  _selecting = !_selecting;
                                  _selected.clear();
                                });
                              },
                      ),
                      IconButton(
                        visualDensity: VisualDensity.compact,
                        tooltip: context.tr('Purge all chats', 'Tout purger'),
                        icon: const Icon(Icons.delete_sweep_outlined, size: 20),
                        onPressed: _busy
                            ? null
                            : () => _purgeAll(allChats.length),
                      ),
                    ],
                  ],
                ),
              ),
              if (_selecting && allChats != null && allChats.isNotEmpty) ...[
                const SizedBox(height: 6),
                Row(
                  children: [
                    TextButton.icon(
                      onPressed: () => setState(() {
                        final visible = chats ?? const <SavedChat>[];
                        if (_selected.length == visible.length) {
                          _selected.clear();
                        } else {
                          _selected
                            ..clear()
                            ..addAll(visible.map((c) => c.id));
                        }
                      }),
                      icon: const Icon(Icons.select_all_rounded, size: 18),
                      label: Text(context.tr('Toggle all', 'Tout cocher')),
                    ),
                    const Spacer(),
                    FilledButton.icon(
                      onPressed: _selected.isEmpty || _busy
                          ? null
                          : _deleteSelected,
                      icon: const Icon(Icons.delete_outline, size: 18),
                      label: Text(
                        context.tr(
                          'Delete (${_selected.length})',
                          'Supprimer (${_selected.length})',
                        ),
                      ),
                    ),
                  ],
                ),
              ],
              if (allChats != null && allChats.isNotEmpty) ...[
                const SizedBox(height: 8),
                TextField(
                  controller: _searchCtrl,
                  decoration: InputDecoration(
                    prefixIcon: const Icon(Icons.search_rounded, size: 20),
                    suffixIcon: _query.isNotEmpty
                        ? IconButton(
                            icon: const Icon(Icons.clear_rounded, size: 18),
                            onPressed: () {
                              _searchCtrl.clear();
                              setState(() => _query = '');
                            },
                          )
                        : null,
                    hintText: context.tr(
                      'Search titles and messages…',
                      'Rechercher dans titres et messages…',
                    ),
                    isDense: true,
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(14),
                    ),
                  ),
                  onChanged: (value) => setState(() => _query = value),
                ),
                const SizedBox(height: 8),
              ],
              if (snapshot.hasError)
                Text(
                  context.tr(
                    'Could not read chat history.',
                    'Impossible de lire l’historique.',
                  ),
                )
              else if (chats == null || _busy)
                const LinearProgressIndicator()
              else if (chats.isEmpty)
                Padding(
                  padding: const EdgeInsets.only(top: 12),
                  child: Text(
                    _query.trim().isNotEmpty
                        ? context.tr(
                            'No matching chats found.',
                            'Aucune discussion correspondante.',
                          )
                        : context.tr(
                            'Your chats appear here after the first message.',
                            'Vos discussions s’afficheront ici après le premier message.',
                          ),
                  ),
                )
              else
                for (var idx = 0; idx < chats.length; idx++)
                  QuantaEntrance(
                    delay: Duration(milliseconds: (idx < 8 ? idx : 8) * 24),
                    duration: QuantaMotion.fast,
                    offsetY: 8,
                    child: Padding(
                      padding: const EdgeInsets.only(bottom: 6),
                      child: Dismissible(
                        key: ValueKey('chat-${chats[idx].id}'),
                        direction: _selecting
                            ? DismissDirection.none
                            : DismissDirection.endToStart,
                        background: Container(
                          alignment: Alignment.centerRight,
                          padding: const EdgeInsets.only(right: 20),
                          decoration: BoxDecoration(
                            color: Theme.of(context).colorScheme.errorContainer,
                            borderRadius: BorderRadius.circular(14),
                          ),
                          child: Icon(
                            Icons.delete_outline,
                            color:
                                Theme.of(context).colorScheme.onErrorContainer,
                          ),
                        ),
                        onDismissed: (_) =>
                            _deleteSingle(chats[idx], confirm: false),
                        child: Container(
                          decoration: BoxDecoration(
                            color: activeId == chats[idx].id && !_selecting
                                ? qc?.surfaceMuted
                                : qc?.surfaceElevated,
                            borderRadius: BorderRadius.circular(14),
                            border: Border.all(
                              color: activeId == chats[idx].id && !_selecting
                                  ? Theme.of(context)
                                      .colorScheme
                                      .primary
                                      .withValues(alpha: 0.35)
                                  : (qc?.border ?? Colors.transparent)
                                      .withValues(alpha: 0.7),
                            ),
                          ),
                          child: ListTile(
                            selected: activeId == chats[idx].id && !_selecting,
                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(14),
                            ),
                            leading: _selecting
                                ? Checkbox(
                                    value: _selected.contains(chats[idx].id),
                                    onChanged: (_) => setState(() {
                                      if (!_selected.remove(chats[idx].id)) {
                                        _selected.add(chats[idx].id);
                                      }
                                    }),
                                  )
                                : Icon(
                                    activeId == chats[idx].id
                                        ? Icons.chat_bubble_rounded
                                        : Icons.chat_bubble_outline,
                                    size: 19,
                                  ),
                            title: Text(
                              chats[idx].title,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: activeId == chats[idx].id
                                  ? const TextStyle(fontWeight: FontWeight.w700)
                                  : const TextStyle(fontWeight: FontWeight.w500),
                            ),
                            subtitle: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                if (chats[idx].preview.isNotEmpty &&
                                    chats[idx].preview != chats[idx].title)
                                  Text(
                                    chats[idx].preview,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style:
                                        Theme.of(context).textTheme.bodySmall,
                                  ),
                                Text(
                                  chats[idx].messageCount > 0
                                      ? '${MaterialLocalizations.of(context).formatShortDate(chats[idx].updatedAt.toLocal())} · ${chats[idx].messageCount} ${context.tr('msgs', 'msgs')}'
                                      : MaterialLocalizations.of(context)
                                          .formatShortDate(
                                            chats[idx].updatedAt.toLocal(),
                                          ),
                                  style: Theme.of(context).textTheme.labelSmall,
                                ),
                              ],
                            ),
                            onTap: () => _open(chats[idx]),
                            onLongPress: _selecting
                                ? null
                                : () {
                                    HapticFeedback.mediumImpact();
                                    setState(() {
                                      _selecting = true;
                                      _selected.add(chats[idx].id);
                                    });
                                  },
                            trailing: _selecting
                                ? null
                                : IconButton(
                                    onPressed: () => _deleteSingle(chats[idx]),
                                    tooltip: context.tr(
                                      'Delete this chat',
                                      'Supprimer cette discussion',
                                    ),
                                    icon: const Icon(
                                      Icons.delete_outline,
                                      size: 20,
                                    ),
                                  ),
                          ),
                        ),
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
