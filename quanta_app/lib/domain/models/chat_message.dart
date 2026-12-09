import '../../data/services/web_search.dart';
import 'attachment.dart';

enum ChatRole { user, assistant }

class ChatMessage {
  const ChatMessage({
    required this.id,
    required this.role,
    required this.text,
    this.contextText,
    this.reasoning = '',
    this.attachments = const [],
    this.webSources = const [],
    this.isStreaming = false,
    this.isError = false,
    this.inContext = false,
    this.stats,
    this.cachedTokens,
    this.promptTokens,
  });

  final String id;
  final ChatRole role;
  final String text;
  /// Exact prompt sent to the model when augmented (e.g. live web search results),
  /// preserved for multi-turn context and KV prompt-cache prefix hits while keeping
  /// the visible chat bubble clean (`text`).
  final String? contextText;
  final String reasoning;
  final List<QuantaAttachment> attachments;
  final List<WebSearchResult> webSources;
  final bool isStreaming;
  final bool isError;
  final bool inContext;
  final int? cachedTokens;
  final int? promptTokens;

  /// KV prompt cache hit ratio in [0.0, 1.0], or null if no tokens were reused.
  double? get cacheHitRatio {
    final c = cachedTokens;
    if (c == null || c <= 0) return null;
    final total = promptTokens;
    if (total == null || total < c) return null;
    return (c / total).clamp(0.0, 1.0);
  }

  factory ChatMessage.fromJson(Map<String, dynamic> map) {
    return ChatMessage(
      id: map['id'] as String,
      role: ChatRole.values.byName(map['role'] as String),
      text: map['text'] as String,
      contextText: map['contextText'] as String?,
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
      cachedTokens: (map['cachedTokens'] as num?)?.toInt(),
      promptTokens: (map['promptTokens'] as num?)?.toInt(),
    );
  }

  Map<String, Object?> toJson() => {
    'id': id,
    'role': role.name,
    'text': text,
    if (contextText != null && contextText!.isNotEmpty)
      'contextText': contextText,
    if (reasoning.isNotEmpty) 'reasoning': reasoning,
    if (attachments.isNotEmpty)
      'attachments': attachments.map((file) => file.toJson()).toList(),
    if (webSources.isNotEmpty)
      'webSources': webSources.map((src) => src.toJson()).toList(),
    if (isError) 'isError': true,
    if (inContext) 'inContext': true,
    if (stats != null) 'stats': stats,
    if (cachedTokens != null && cachedTokens! > 0) 'cachedTokens': cachedTokens,
    if (promptTokens != null && promptTokens! > 0) 'promptTokens': promptTokens,
  };
  final String? stats;

  ChatMessage copyWith({
    String? text,
    String? contextText,
    String? reasoning,
    List<WebSearchResult>? webSources,
    bool? isStreaming,
    bool? isError,
    bool? inContext,
    String? stats,
    int? cachedTokens,
    int? promptTokens,
  }) {
    return ChatMessage(
      id: id,
      role: role,
      text: text ?? this.text,
      contextText: contextText ?? this.contextText,
      reasoning: reasoning ?? this.reasoning,
      attachments: attachments,
      webSources: webSources ?? this.webSources,
      isStreaming: isStreaming ?? this.isStreaming,
      isError: isError ?? this.isError,
      inContext: inContext ?? this.inContext,
      stats: stats ?? this.stats,
      cachedTokens: cachedTokens ?? this.cachedTokens,
      promptTokens: promptTokens ?? this.promptTokens,
    );
  }
}
