import 'package:material_ui/material_ui.dart';

import '../../../domain/models/app_language.dart';
import '../../../data/services/chat_archive.dart';
import 'chat_view_model.dart';

class HistorySheet extends StatefulWidget {
  const HistorySheet({super.key, required this.viewModel});

  final ChatViewModel viewModel;

  @override
  State<HistorySheet> createState() => _HistorySheetState();
}

class _HistorySheetState extends State<HistorySheet> {
  late Future<List<SavedChat>> _chats = widget.viewModel.listChats();
  bool _busy = false;

  Future<void> _open(SavedChat chat) async {
    if (_busy) return;
    setState(() => _busy = true);
    try {
      await widget.viewModel.openChat(chat.id);
      if (mounted) Navigator.pop(context);
    } catch (error) {
      if (mounted) {
        setState(() => _busy = false);
        _showError(
          context.tr(
            'Could not open this chat.',
            'Impossible d’ouvrir cette discussion.',
          ),
        );
      }
    }
  }

  Future<void> _delete(SavedChat chat) async {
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
    try {
      await widget.viewModel.deleteChat(chat.id);
      if (mounted) setState(() => _chats = widget.viewModel.listChats());
    } catch (error) {
      if (mounted) {
        _showError(
          context.tr(
            'Could not delete this chat.',
            'Impossible de supprimer cette discussion.',
          ),
        );
      }
    }
  }

  void _showError(String error) {
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(error)));
  }

  @override
  Widget build(BuildContext context) => DraggableScrollableSheet(
    expand: false,
    initialChildSize: 0.62,
    builder: (context, controller) => SafeArea(
      top: false,
      child: FutureBuilder<List<SavedChat>>(
        future: _chats,
        builder: (context, snapshot) {
          final chats = snapshot.data;
          return ListView(
            controller: controller,
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 20),
            children: [
              Row(
                children: [
                  Expanded(
                    child: Text(
                      context.tr('Chats', 'Discussions'),
                      style: Theme.of(context).textTheme.titleLarge,
                    ),
                  ),
                  IconButton(
                    tooltip: context.tr('Close history', 'Fermer l’historique'),
                    icon: const Icon(Icons.close_rounded),
                    onPressed: () => Navigator.pop(context),
                  ),
                ],
              ),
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
                Text(
                  context.tr(
                    'Your chats appear here after the first message.',
                    'Vos discussions s’afficheront ici après le premier message.',
                  ),
                )
              else
                for (final chat in chats)
                  ListTile(
                    leading: const Icon(Icons.chat_bubble_outline),
                    title: Text(
                      chat.title,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                    ),
                    subtitle: Text(
                      MaterialLocalizations.of(context)
                          .formatShortDate(chat.updatedAt.toLocal()),
                    ),
                    onTap: () => _open(chat),
                    trailing: IconButton(
                      onPressed: () => _delete(chat),
                      tooltip: context.tr(
                        'Delete this chat',
                        'Supprimer cette discussion',
                      ),
                      icon: const Icon(Icons.delete_outline),
                    ),
                  ),
            ],
          );
        },
      ),
    ),
  );
}
