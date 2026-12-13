import MLXLMCommon

extension ModelContext {
    /// This context without a reasoning protocol, so generation keeps thinking text inline in `.chunk`.
    ///
    /// With a `reasoningConfig`, mlx-swift-lm sends a model's thinking as separate `.reasoning` events and
    /// removes the delimiters. SwiftLM reads only `.chunk` and splits `<think>…</think>` out of it itself,
    /// so a generation call that keeps the configuration silently loses the thinking text. Every
    /// SwiftLM generation call takes its context from here.
    public var withInlineReasoning: ModelContext {
        var context = self
        context.configuration.reasoningConfig = nil
        return context
    }
}

// MARK: - Chat generation: let the library read the reasoning, then put it back inline

extension ToolCallFormat {
    /// Formats whose token protocol carries its own reasoning channel. The library decodes that
    /// channel itself, whatever the `ReasoningConfig` says, so SwiftLM keeps these on the plain
    /// inline context and does not re-inline their `.reasoning` events.
    public var ownsReasoningChannel: Bool {
        self == .gptOSS || self == .atem || self == .inkling
    }
}

extension ModelContext {
    /// Whether generation on this context splits thinking into `.reasoning` events that the chat
    /// path has to put back inline (`reinliningReasoning`): a text format whose model declares a
    /// `ReasoningConfig`.
    ///
    /// Chat requests pass the model's tool schemas to generation, which makes the library scan the
    /// text for tool calls. That scan treats code spans, JSON and thinking as data, and it can only
    /// tell where thinking is if the library itself splits it out. Left inline, a stray backtick
    /// or fence in a thinking block that the template opened would hide the real call after it.
    public var splitsReasoningForChat: Bool {
        configuration.reasoningConfig != nil
            && !(configuration.toolCallFormat ?? .json).ownsReasoningChannel
    }

    /// The context chat generation runs against: the library splits reasoning when
    /// `splitsReasoningForChat`, and everything else keeps thinking inline.
    public var forChatGeneration: ModelContext {
        splitsReasoningForChat ? self : withInlineReasoning
    }
}

/// Puts the `.reasoning` events of `stream` back into the text as delimited spans, so the server
/// sees the same inline `<think>…</think>` text as before while the library read the reasoning
/// separately.
///
/// The opening delimiter is written before the first reasoning text and the closing one before
/// whatever follows it (answer text or a tool call), which also covers a model that leaves its
/// thinking by starting a tool call without closing the block. The opener is always written,
/// including when the prompt already opened the block, so callers must not also treat the
/// prompt as pre-opened. A stream that ends inside reasoning stays unclosed.
/// Token ids on the chunks `reinliningReasoning` writes. The delimiters are not generated tokens
/// (callers that count tokens skip `syntheticDelimiterTokenId`); reasoning text is, but the
/// library's `.reasoning` event does not say which token it came from.
public let syntheticDelimiterTokenId = -1
public let reasoningTextTokenId = -2

public func reinliningReasoning(
    _ stream: AsyncStream<Generation>, config: ReasoningConfig
) -> AsyncStream<Generation> {
    let opener = config.startDelimiter + (config.channel.map { "thought" + $0.labelTerminator } ?? "")
    let closer = config.endDelimiter
    let (output, continuation) = AsyncStream<Generation>.makeStream()
    let task = Task {
        var inside = false
        for await event in stream {
            switch event {
            case .reasoning(let text):
                if !inside {
                    continuation.yield(.chunk(opener, tokenId: syntheticDelimiterTokenId))
                    inside = true
                }
                continuation.yield(.chunk(text, tokenId: reasoningTextTokenId))
            case .chunk, .toolCall, .rejectedToolCall:
                if inside {
                    continuation.yield(.chunk(closer, tokenId: syntheticDelimiterTokenId))
                    inside = false
                }
                continuation.yield(event)
            case .info, .steering:
                continuation.yield(event)
            }
        }
        continuation.finish()
    }
    continuation.onTermination = { _ in task.cancel() }
    return output
}
