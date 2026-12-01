import '../../data/services/web_search.dart';
import 'attachment.dart';

enum ChatRole { user, assistant }

class ChatMessage {
  const ChatMessage({
    required this.id,
    required this.role,
    required this.text,
    this.reasoning = '',
    this.attachments = const [],
    this.webSources = const [],
    this.isStreaming = false,
    this.isError = false,
    this.inContext = false,
    this.stats,
  });

  final String id;
  final ChatRole role;
  final String text;
  final String reasoning;
  final List<QuantaAttachment> attachments;
  final List<WebSearchResult> webSources;
  final bool isStreaming;
  final bool isError;
  final bool inContext;

  factory ChatMessage.fromJson(Map<String, dynamic> map) {
    return ChatMessage(
      id: map['id'] as String,
      role: ChatRole.values.byName(map['role'] as String),
      text: map['text'] as String,
      reasoning: map['reasoning'] as String? ?? '',
      attachments: (map['attachments'] as List? ?? const [])
          .map(
            (value) => QuantaAttachment.fromJson(value as Map<String, dynamic>),
          )
          .toList(),
      webSources: (map['webSources'] as List? ?? const [])
          .map(
            (value) => WebSearchResult.fromJson(value as Map<String, dynamic>),
          )
          .toList(),
      isError: map['isError'] as bool? ?? false,
      inContext: map['inContext'] as bool? ?? false,
      stats: map['stats'] as String?,
    );
  }

  Map<String, Object?> toJson() => {
    'id': id,
    'role': role.name,
    'text': text,
    if (reasoning.isNotEmpty) 'reasoning': reasoning,
    if (attachments.isNotEmpty)
      'attachments': attachments.map((file) => file.toJson()).toList(),
    if (webSources.isNotEmpty)
      'webSources': webSources.map((src) => src.toJson()).toList(),
    if (isError) 'isError': true,
    if (inContext) 'inContext': true,
    if (stats != null) 'stats': stats,
  };
  final String? stats;

  ChatMessage copyWith({
    String? text,
    String? reasoning,
    List<WebSearchResult>? webSources,
    bool? isStreaming,
    bool? isError,
    bool? inContext,
    String? stats,
  }) {
    return ChatMessage(
      id: id,
      role: role,
      text: text ?? this.text,
      reasoning: reasoning ?? this.reasoning,
      attachments: attachments,
      webSources: webSources ?? this.webSources,
      isStreaming: isStreaming ?? this.isStreaming,
      isError: isError ?? this.isError,
      inContext: inContext ?? this.inContext,
      stats: stats ?? this.stats,
    );
  }
}
