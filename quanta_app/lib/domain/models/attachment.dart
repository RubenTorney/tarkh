import 'dart:convert';
import 'dart:typed_data';

const int maxUploadBytes = 8 * 1024 * 1024;
const int maxMessageAttachmentBytes = 24 * 1024 * 1024;

const Set<String> _imageMimes = {
  'image/png',
  'image/jpeg',
  'image/webp',
  'image/gif',
};

class QuantaAttachment {
  const QuantaAttachment({
    required this.name,
    required this.mime,
    required this.size,
    this.bytes,
    this.dataUrl,
    this.text,
  });

  final String name;
  final String mime;
  final int size;
  final Uint8List? bytes;
  final String? dataUrl;
  final String? text;

  bool get isImage => _imageMimes.contains(mime);

  factory QuantaAttachment.fromJson(Map<String, dynamic> map) {
    final dataUrl = map['dataUrl'] as String?;
    return QuantaAttachment(
      name: map['name'] as String,
      mime: map['mime'] as String,
      size: map['size'] as int,
      dataUrl: dataUrl,
      bytes: dataUrl == null ? null : base64Decode(dataUrl.split(',').last),
      text: map['text'] as String?,
    );
  }

  Map<String, Object?> toJson() => {
    'name': name,
    'mime': mime,
    'size': size,
    if (dataUrl != null) 'dataUrl': dataUrl,
    if (text != null) 'text': text,
  };

  static QuantaAttachment fromImageBytes({
    required String name,
    required String mime,
    required Uint8List bytes,
  }) {
    if (bytes.lengthInBytes > maxUploadBytes) {
      throw FormatException('$name exceeds 8 MiB.');
    }
    final normalizedMime = _imageMimes.contains(mime) ? mime : 'image/jpeg';
    final b64 = base64Encode(bytes);
    return QuantaAttachment(
      name: name,
      mime: normalizedMime,
      size: bytes.lengthInBytes,
      bytes: bytes,
      dataUrl: 'data:$normalizedMime;base64,$b64',
    );
  }

  static QuantaAttachment fromTextBytes({
    required String name,
    required String mime,
    required Uint8List bytes,
  }) {
    if (bytes.lengthInBytes > maxUploadBytes) {
      throw FormatException('$name exceeds 8 MiB.');
    }
    return QuantaAttachment(
      name: name,
      mime: mime.isEmpty ? 'text/plain' : mime,
      size: bytes.lengthInBytes,
      text: utf8.decode(bytes),
    );
  }
}
