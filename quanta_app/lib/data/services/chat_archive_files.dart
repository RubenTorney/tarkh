import 'dart:convert';
import 'dart:io';

import '../../domain/models/chat_message.dart';
import 'chat_archive.dart';

final _idPattern = RegExp(r'^\d{1,20}$');

File _file(String directory, String id) {
  if (!_idPattern.hasMatch(id)) {
    throw const FormatException('Discussion inconnue.');
  }
  return File('$directory/$id.json');
}

Future<List<SavedChat>> listChats(String directory) async {
  final chats = <SavedChat>[];
  await for (final file in Directory(directory).list(followLinks: false)) {
    if (file is! File || !file.path.endsWith('.json')) continue;
    final name = file.uri.pathSegments.last;
    final id = name.substring(0, name.length - 5);
    if (!_idPattern.hasMatch(id)) continue;
    try {
      final firstLine = await file
          .openRead(0, 16384)
          .transform(const Utf8Decoder(allowMalformed: true))
          .transform(const LineSplitter())
          .first;
      final header = jsonDecode(firstLine) as Map;
      chats.add(
        SavedChat(
          id: id,
          title: header['title'] as String,
          updatedAt: DateTime.parse(header['updatedAt'] as String),
          preview: (header['preview'] as String?) ?? '',
          messageCount: (header['messageCount'] as num?)?.toInt() ?? 0,
          searchText: ((header['searchText'] as String?) ?? '').toLowerCase(),
        ),
      );
    } on FormatException {
      continue;
    } on FileSystemException {
      continue;
    } on StateError {
      continue;
    }
  }
  return chats..sort((a, b) => b.updatedAt.compareTo(a.updatedAt));
}

Future<List<ChatMessage>> openChat(String directory, String id) async {
  final lines = _file(
    directory,
    id,
  ).openRead().transform(utf8.decoder).transform(const LineSplitter());
  return lines.skip(1).map((line) {
    return ChatMessage.fromJson(jsonDecode(line) as Map<String, dynamic>);
  }).toList();
}

Future<void> saveChat(
  String directory,
  String id,
  List<ChatMessage> messages,
) async {
  if (messages.isEmpty) return;
  final first = messages.firstWhere(
    (message) => message.role == ChatRole.user,
    orElse: () => messages.first,
  );
  final title = first.text.trim().replaceAll(RegExp(r'\s+'), ' ');
  final lastText = messages.last.text.trim().replaceAll(RegExp(r'\s+'), ' ');
  final preview = String.fromCharCodes(lastText.runes.take(120));
  final searchBuf = StringBuffer();
  for (final m in messages) {
    final clean = m.text.trim().replaceAll(RegExp(r'\s+'), ' ');
    if (clean.isEmpty) continue;
    if (searchBuf.length > 0) searchBuf.write(' ');
    final remain = 2400 - searchBuf.length;
    if (remain <= 0) break;
    searchBuf.write(String.fromCharCodes(clean.runes.take(remain)));
  }
  final file = _file(directory, id);
  final temp = File('${file.path}.tmp');
  final sink = temp.openWrite();
  try {
    sink.writeln(
      jsonEncode({
        'title': title.isEmpty
            ? first.attachments.firstOrNull?.name ?? 'Discussion'
            : String.fromCharCodes(title.runes.take(96)),
        'updatedAt': DateTime.now().toUtc().toIso8601String(),
        'preview': preview,
        'messageCount': messages.length,
        'searchText': searchBuf.toString().toLowerCase(),
      }),
    );
    for (final message in messages) {
      sink.writeln(jsonEncode(message.toJson()));
    }
    await sink.close();
    await temp.rename(file.path);
  } catch (_) {
    await sink.close();
    if (await temp.exists()) await temp.delete();
    rethrow;
  }
}

Future<void> deleteChat(String directory, String id) async {
  final file = _file(directory, id);
  if (await file.exists()) await file.delete();
}
