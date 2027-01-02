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

import Foundation

/// Parses the raw token stream from a thinking-capable model and separates
/// <think>…</think> content from the final response content.
/// Matches llama-server's behaviour: thinking tokens → delta.reasoning_content,
/// response tokens → delta.content (content is nil while thinking).
public struct ThinkingStateTracker {
    public enum Phase { case thinking, responding }
    public private(set) var phase: Phase = .responding
    private var buffer = ""  // accumulates chars looking for tag boundaries
    private var atStart = true
    public static let thoughtPrefix = "thought\n"

    /// Opening/closing tag spellings, longest-first so `<thinking>` is preferred
    /// over the `<think>` prefix when both could match.
    public static let openTags = ["<thinking>", "<think>", "<|channel>thought\n", "<|channel>thought"]
    public static let closeTags = ["</thinking>", "</think>", "<channel|>"]
    // Non-streaming scans use a single alternation per boundary, avoiding
    // a full suffix scan for each spelling when a response has many blocks.
    static let openPattern = try! Regex(#"<thinking>|<think>|<\|channel>thought\n|<\|channel>thought"#)
    static let closePattern = try! Regex(#"</thinking>|</think>|<channel\|>"#)

    public static func nonStreamingOpen(in text: Substring) -> Range<String.Index>? {
        text.firstMatch(of: openPattern)?.range
    }

    public static func nonStreamingClose(in text: Substring) -> Range<String.Index>? {
        text.firstMatch(of: closePattern)?.range
    }

    /// - Parameter startInThinking: true when the chat template already emitted an
    ///   unclosed opening tag at the end of the prompt, so the model's first token
    ///   is reasoning rather than response text (issue #108).
    public init(startInThinking: Bool = false) {
        self.phase = startInThinking ? .thinking : .responding
    }

    /// Whether a rendered prompt ends inside an unclosed thinking block.
    ///
    /// Qwen3/3.5/3.6 templates append `<think>\n` to the generation prompt when
    /// enable_thinking is true (and `<think>\n\n</think>\n\n` when it is false), so
    /// the opening tag never appears in the model's own output. Comparing the last
    /// opening tag against the last closing tag distinguishes the two cases.
    public static func opensUnclosedThinkingBlock(_ prompt: String) -> Bool {
        func lastRange(of tags: [String]) -> Range<String.Index>? {
            // Latest start wins; on a tie the longest tag wins, so `<thinking>` is
            // never resolved as `<think>` + "ing>" regardless of openTags order.
            tags.compactMap { prompt.range(of: $0, options: .backwards) }
                .max { a, b in
                    a.lowerBound == b.lowerBound
                        ? a.upperBound < b.upperBound
                        : a.lowerBound < b.lowerBound
                }
        }
        guard let lastOpen = lastRange(of: openTags) else { return false }
        if let lastClose = lastRange(of: closeTags), lastClose.lowerBound > lastOpen.lowerBound {
            return false
        }
        // The tag must be the last thing in the prompt. A template that pre-opens always
        // ends `…<|im_start|>assistant\n<think>\n`, whereas a `<think>` mentioned in the
        // conversation itself is followed by more text — and treating that as pre-opened
        // would route the model's entire answer into reasoning_content, leaving content
        // empty (e.g. a user asking "explain the <think> tag").
        return prompt[lastOpen.upperBound...].allSatisfy { $0.isWhitespace }
    }

    /// JSON cleanup can discard leading text before the first chunk reaches us.
    public mutating func skipPrefix() { atStart = false }

    /// Feed the next text fragment. Returns (reasoningContent, responseContent)
    /// where either value may be empty but never both non-empty simultaneously.
    public mutating func process(_ text: String) -> (reasoning: String, content: String) {
        buffer += text

        // A template can already have opened the block while the model repeats
        // its opener. Consume it only at the start of the generated text. Wait
        // for split or ambiguous markers before treating them as reasoning.
        if atStart && phase == .thinking && !buffer.isEmpty {
            if Self.openTags.contains(where: { $0.hasPrefix(buffer) })
                && !Self.openTags.contains(buffer)
            {
                return ("", "")
            }
            if let range = Self.firstRange(in: buffer, of: Self.openTags),
               range.lowerBound == buffer.startIndex
            {
                if range.upperBound == buffer.endIndex,
                   Self.isProperPrefixOfTag(buffer[range], in: Self.openTags)
                {
                    return ("", "")
                }
                buffer.removeSubrange(range)
                atStart = false
            }
        }

        // Gemma can emit a bare thought marker. Unlike openTags it only
        // counts at the very start, even if it spans several chunks.
        if atStart && !buffer.isEmpty {
            if buffer.hasPrefix(Self.thoughtPrefix) {
                buffer.removeFirst(Self.thoughtPrefix.count)
                phase = .thinking
            } else if Self.thoughtPrefix.hasPrefix(buffer) {
                return ("", "")
            }
            atStart = false
        }

        var reasoning = ""
        var content = ""

        while !buffer.isEmpty {
            switch phase {
            case .responding:
                let startRange = Self.firstRange(in: buffer, of: Self.openTags)
                if let range = startRange {
                    content += String(buffer[buffer.startIndex..<range.lowerBound])
                    // If the matched tag reaches the buffer boundary and is a proper prefix
                    // of a longer tag (e.g. `<|channel>thought` before `\n` on Gemma 4),
                    // hold only the tag for the next chunk so a trailing `\n` is consumed
                    // as `<|channel>thought\n` rather than leaking into reasoning_content.
                    if range.upperBound == buffer.endIndex,
                       Self.isProperPrefixOfTag(buffer[range], in: Self.openTags)
                    {
                        buffer.removeSubrange(buffer.startIndex..<range.lowerBound)
                        return (reasoning, content)
                    }
                    buffer.removeSubrange(buffer.startIndex..<range.upperBound)
                    phase = .thinking
                } else if isSuffixOfTag(buffer, tags: Self.openTags) {
                    // Partial tag — hold in buffer until we know more
                    return (reasoning, content)
                } else {
                    content += buffer
                    buffer = ""
                }
            case .thinking:
                let endRange = Self.firstRange(in: buffer, of: Self.closeTags)
                if let range = endRange {
                    // Flush reasoning before the closing tag
                    reasoning += String(buffer[buffer.startIndex..<range.lowerBound])
                    if range.upperBound == buffer.endIndex,
                       Self.isProperPrefixOfTag(buffer[range], in: Self.closeTags)
                    {
                        buffer.removeSubrange(buffer.startIndex..<range.lowerBound)
                        return (reasoning, content)
                    }
                    buffer.removeSubrange(buffer.startIndex..<range.upperBound)
                    phase = .responding
                } else if isSuffixOfTag(buffer, tags: Self.closeTags) {
                    // Partial closing tag — hold in buffer
                    return (reasoning, content)
                } else {
                    reasoning += buffer
                    buffer = ""
                }
            }
        }
        return (reasoning, content)
    }

    /// Drains any text still held in the buffer waiting on a partial tag that never
    /// completed. Call once when generation ends, otherwise a response whose final
    /// characters look like the start of a tag (e.g. a trailing "<") is silently
    /// truncated (issue #108).
    ///
    /// If the buffer holds an exact tag retained only to check for a longer spelling
    /// (such as `<|channel>thought` at end of stream), consume it rather than emitting
    /// the raw control marker as ordinary text.
    public mutating func flush() -> (reasoning: String, content: String) {
        defer { buffer = "" }
        guard !buffer.isEmpty else { return ("", "") }
        if atStart && phase == .thinking && Self.openTags.contains(buffer) {
            atStart = false
            return ("", "")
        }
        atStart = false  // A tool call can flush a partial "thought" prefix before more text arrives.
        switch phase {
        case .responding:
            if Self.openTags.contains(buffer) {
                phase = .thinking
                return ("", "")
            }
            return ("", buffer)
        case .thinking:
            if Self.closeTags.contains(buffer) {
                phase = .responding
                return ("", "")
            }
            return (buffer, "")
        }
    }

    /// Whether `match` can still extend into a strictly longer tag in `tags`.
    private static func isProperPrefixOfTag(_ match: Substring, in tags: [String]) -> Bool {
        tags.contains { $0.count > match.count && $0.hasPrefix(match) }
    }

    /// Earliest match of any tag in `searchRange` (whole string by default), preferring
    /// the longest tag when several start at the same offset (so `<thinking>` is not
    /// consumed as `<think>` + "ing>" and `<|channel>thought\n` beats `<|channel>thought`).
    public static func firstRange(
        in s: String,
        of tags: [String],
        range searchRange: Range<String.Index>? = nil
    ) -> Range<String.Index>? {
        let bounds = searchRange ?? s.startIndex..<s.endIndex
        return tags.compactMap { s.range(of: $0, range: bounds) }.min { a, b in
            a.lowerBound == b.lowerBound ? a.upperBound > b.upperBound : a.lowerBound < b.lowerBound
        }
    }

    private func isSuffixOfTag(_ s: String, tags: [String]) -> Bool {
        for tag in tags {
            for len in stride(from: min(s.count, tag.count), through: 1, by: -1) {
                let tagPrefix = String(tag.prefix(len))
                if s.hasSuffix(tagPrefix) { return true }
            }
        }
        return false
    }
}
