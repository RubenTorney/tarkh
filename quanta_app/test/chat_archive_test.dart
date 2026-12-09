import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/data/services/chat_archive.dart';
import 'package:quanta_app/domain/models/attachment.dart';
import 'package:quanta_app/domain/models/chat_message.dart';

void main() {
  test(
    'une discussion enregistrée recharge ses pièces jointes et son contexte',
    () async {
      final directory = await Directory.systemTemp.createTemp('quanta-test-');
      addTearDown(() => directory.delete(recursive: true));
      final archive = ChatArchive(directory.path);
      final attachment = QuantaAttachment.fromImageBytes(
        name: 'cercle.png',
        mime: 'image/png',
        bytes: Uint8List.fromList([1, 2, 3]),
      );

      await archive.save('100', [
        ChatMessage(
          id: 'u-1',
          role: ChatRole.user,
          text: 'Quelle couleur ?',
          attachments: [attachment],
        ),
        const ChatMessage(
          id: 'a-2',
          role: ChatRole.assistant,
          text: 'Rouge.',
          reasoning: 'Un cercle est visible.',
          inContext: true,
        ),
      ]);

      final reopened = ChatArchive(directory.path);
      final chats = await reopened.list();
      expect(chats.single.title, 'Quelle couleur ?');
      final messages = await reopened.open(chats.single.id);
      expect(messages.first.attachments.single.bytes, [1, 2, 3]);
      expect(messages.last.reasoning, 'Un cercle est visible.');
      expect(messages.last.inContext, isTrue);
      await reopened.delete(chats.single.id);
      expect(await reopened.list(), isEmpty);
    },
  );

  test(
    'supports full-text search across messages and bulk delete/purge',
    () async {
      final directory = await Directory.systemTemp.createTemp('quanta-search-');
      addTearDown(() => directory.delete(recursive: true));
      final archive = ChatArchive(directory.path);
      await archive.save('101', const [
        ChatMessage(id: 'u-1', role: ChatRole.user, text: 'Hotel booking UI'),
        ChatMessage(
          id: 'a-2',
          role: ChatRole.assistant,
          text: 'Here is a Swiss minimalist boutique hotel calendar.',
        ),
      ]);
      await archive.save('102', const [
        ChatMessage(id: 'u-1', role: ChatRole.user, text: 'Vulkan KGSL'),
        ChatMessage(
          id: 'a-2',
          role: ChatRole.assistant,
          text: 'Non-swappable HOST_CACHED UMA memory on Adreno 750.',
        ),
      ]);
      await archive.save('103', const [
        ChatMessage(id: 'u-1', role: ChatRole.user, text: 'Python LRU'),
      ]);

      final chats = await archive.list();
      expect(chats.length, 3);
      final matchesBody = chats.where((c) => c.matchesQuery('adreno 750')).toList();
      expect(matchesBody.map((c) => c.id), ['102']);
      expect(matchesBody.single.messageCount, 2);

      await archive.deleteMany(['101', '103']);
      expect((await archive.list()).map((c) => c.id), ['102']);

      await archive.deleteAll();
      expect(await archive.list(), isEmpty);
    },
  );
}
