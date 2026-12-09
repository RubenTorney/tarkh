import '../../domain/models/chat_message.dart';
import 'chat_archive_stub.dart'
    if (dart.library.io) 'chat_archive_files.dart'
    as storage;

class SavedChat {
  const SavedChat({
    required this.id,
    required this.title,
    required this.updatedAt,
    this.preview = '',
    this.messageCount = 0,
    this.searchText = '',
  });

  final String id;
  final String title;
  final DateTime updatedAt;
  final String preview;
  final int messageCount;
  final String searchText;

  bool matchesQuery(String query) {
    final q = query.trim().toLowerCase();
    if (q.isEmpty) return true;
    return title.toLowerCase().contains(q) ||
        preview.toLowerCase().contains(q) ||
        searchText.contains(q);
  }
}

class ChatArchive {
  const ChatArchive(this.directory);

  final String directory;

  Future<List<SavedChat>> list() => storage.listChats(directory);

  Future<List<ChatMessage>> open(String id) => storage.openChat(directory, id);

  Future<void> save(String id, List<ChatMessage> messages) =>
      storage.saveChat(directory, id, messages);

  Future<void> delete(String id) => storage.deleteChat(directory, id);

  Future<void> deleteMany(Iterable<String> ids) async {
    for (final id in ids) {
      await storage.deleteChat(directory, id);
    }
  }

  Future<void> deleteAll() async {
    final chats = await list();
    for (final chat in chats) {
      await storage.deleteChat(directory, chat.id);
    }
  }
}
