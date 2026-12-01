import '../../domain/models/chat_message.dart';
import 'chat_archive_stub.dart'
    if (dart.library.io) 'chat_archive_files.dart'
    as storage;

class SavedChat {
  const SavedChat({
    required this.id,
    required this.title,
    required this.updatedAt,
  });

  final String id;
  final String title;
  final DateTime updatedAt;
}

class ChatArchive {
  const ChatArchive(this.directory);

  final String directory;

  Future<List<SavedChat>> list() => storage.listChats(directory);

  Future<List<ChatMessage>> open(String id) => storage.openChat(directory, id);

  Future<void> save(String id, List<ChatMessage> messages) =>
      storage.saveChat(directory, id, messages);

  Future<void> delete(String id) => storage.deleteChat(directory, id);
}
