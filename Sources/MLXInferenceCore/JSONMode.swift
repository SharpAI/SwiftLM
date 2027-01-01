import Foundation

public struct ResponseFormat: Decodable {
    public let type: String
}

public enum JSONModeSupport {
    public static let instruction = "You must respond with valid JSON only. No markdown code fences, no explanation text, no preamble. Output raw JSON."

    /// What a JSON-mode stream sends for its buffered opening: the reply itself, unless a
    /// complete object is immediately followed (after optional whitespace) by a second `{`;
    /// then the first is a hallucinated prefix and only the text from the second `{` on goes
    /// out. The earlier rule cut at the second `{` wherever it was, which turned
    /// `{"user": {"name": "Bob"}}` into `{"name": "Bob"}}` (#233) and broke valid objects
    /// followed by prose containing `{braces}`. Braces inside JSON string literals are ignored
    /// via `jsonObjectEnd`.
    ///
    /// Pass `trimTrailingWhitespace: false` for mid-stream flushes so trailing spaces or
    /// newlines inside an in-progress JSON string or reasoning span are not lost across the
    /// flush boundary.
    public static func jsonModeFlushText(_ buffered: String, trimTrailingWhitespace: Bool = true) -> String {
        let trimmed = trimTrailingWhitespace
            ? buffered.trimmingCharacters(in: .whitespacesAndNewlines)
            : String(buffered.drop(while: \.isWhitespace))
        guard trimmed.hasPrefix("{"), let firstEnd = jsonObjectEnd(in: trimmed, from: trimmed.startIndex) else {
            return trimmed
        }
        let rest = trimmed[firstEnd...].drop(while: \.isWhitespace)
        if rest.first == "{" {
            return String(rest)
        }
        return trimmed
    }

    /// Cleans a complete non-streaming JSON-mode reply: strips a single outer markdown code
    /// fence (and any stray trailing closing fence) without mutating triple backticks inside
    /// JSON string values, then drops a hallucinated leading object only when a second complete
    /// object accounts for the rest of the reply.
    public static func cleanJSONModeResponse(_ text: String) -> String {
        var s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("```") {
            let afterTicks = s.dropFirst(3)
            var strippedOuterFence = false
            if let newline = afterTicks.firstIndex(where: \.isNewline) {
                let info = afterTicks[..<newline].trimmingCharacters(in: .whitespacesAndNewlines)
                if !info.contains(where: { $0 == "{" || $0 == "[" || $0 == "\"" || $0 == ":" }) {
                    s = String(afterTicks[afterTicks.index(after: newline)...])
                    strippedOuterFence = true
                }
            }
            if !strippedOuterFence {
                if afterTicks.lowercased().hasPrefix("json") {
                    let afterLang = afterTicks.dropFirst(4).drop(while: { $0 == " " || $0 == "\t" })
                    if afterLang.first == "{" || afterLang.first == "[" {
                        s = String(afterLang)
                        strippedOuterFence = true
                    }
                } else if afterTicks.first == "{" || afterTicks.first == "[" {
                    s = String(afterTicks)
                    strippedOuterFence = true
                }
            }
            if strippedOuterFence {
                s = s.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        // Strip a trailing closing fence even when no opening fence was seen (the template or
        // prompt may have consumed it). A JSON value ends in `}` / `]` / etc., so a trailing
        // run of backticks is never part of a JSON string value.
        if s.hasSuffix("```") {
            s = String(s.dropLast(3)).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return dropLeadingHallucinatedObject(s)
    }

    /// The index just after the `}` that closes the JSON object starting at `start`, ignoring
    /// braces inside string literals. Returns `nil` when the object never closes.
    public static func jsonObjectEnd(in text: String, from start: String.Index) -> String.Index? {
        // JSON delimiters are individual scalars. A leading combining mark in
        // a string can form one Swift Character with its opening quote.
        let scalars = text.unicodeScalars
        var depth = 0
        var inString = false
        var escaped = false
        var i = start
        while i < scalars.endIndex {
            let ch = scalars[i]
            if inString {
                if escaped {
                    escaped = false
                } else if ch == "\\" {
                    escaped = true
                } else if ch == "\"" {
                    inString = false
                }
            } else {
                switch ch {
                case "\"": inString = true
                case "{": depth += 1
                case "}":
                    depth -= 1
                    if depth == 0 { return scalars.index(after: i) }
                default: break
                }
            }
            i = scalars.index(after: i)
        }
        return nil
    }

    /// Drops a hallucinated complete object that precedes the real one in a complete reply.
    /// Unlike the streaming opening buffer (`jsonModeFlushText`), the whole reply is known here,
    /// so the cut happens only when the text from the second object on is itself one complete
    /// object with only whitespace after it. A valid object followed by prose containing braces
    /// (`{"a":1}\nNote: use {x}`) is therefore preserved.
    public static func dropLeadingHallucinatedObject(_ text: String) -> String {
        let s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard s.hasPrefix("{"), let firstEnd = jsonObjectEnd(in: s, from: s.startIndex) else { return s }
        let rest = s[firstEnd...].drop(while: \.isWhitespace)
        guard rest.first == "{",
              let secondEnd = jsonObjectEnd(in: s, from: rest.startIndex),
              s[secondEnd...].allSatisfy(\.isWhitespace)
        else { return s }
        return String(s[rest.startIndex..<secondEnd])
    }

}
