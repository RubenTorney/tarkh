import '../../domain/models/chat_message.dart';
import 'chat_archive.dart';

Future<List<SavedChat>> listChats(String directory) async => const [];
Future<List<ChatMessage>> openChat(String directory, String id) async =>
    const [];
Future<void> saveChat(
  String directory,
  String id,
  List<ChatMessage> messages,
) async {}
Future<void> deleteChat(String directory, String id) async {}
