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

    /// Cleans a non-streaming JSON-mode reply. A leading fence can also wrap an
    /// unfinished container when generation stops at the token limit.
    public static func cleanJSONModeResponse(_ text: String, truncated: Bool = false) -> String {
        let s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !s.contains("`") { return dropLeadingHallucinatedObject(s) }

        func validJSON(_ value: String) -> Bool {
            (try? JSONSerialization.jsonObject(with: Data(value.utf8), options: [.fragmentsAllowed])) != nil
        }
        // Locate a complete container without interpreting delimiters in string values.
        func containerEnd(_ value: Substring) -> String.Index? {
            guard value.first == "{" || value.first == "[" else { return nil }
            let scalars = s.unicodeScalars
            var i = value.startIndex
            var stack: [Unicode.Scalar] = []
            var inString = false
            var escaped = false
            var lastSignificant: Unicode.Scalar?
            while i < value.endIndex {
                let ch = scalars[i]
                if inString {
                    if escaped { escaped = false }
                    else if ch == "\\" { escaped = true }
                    else if ch == "\"" { inString = false }
                } else {
                    switch ch {
                    case "\"": inString = true
                    case "{": stack.append("}")
                    case "[": stack.append("]")
                    case "}", "]":
                        // Foundation may accept trailing commas in malformed JSON.
                        guard lastSignificant != ",", stack.popLast() == ch else { return nil }
                        if stack.isEmpty { return scalars.index(after: i) }
                    default: break
                    }
                    if !ch.properties.isWhitespace { lastSignificant = ch }
                }
                i = scalars.index(after: i)
            }
            return nil
        }
        // A truncated container must still have matching delimiters so far. Reject
        // fences outside strings and raw newlines inside strings as ambiguous.
        func unfinishedContainer(_ value: String) -> Bool {
            guard value.first == "{" || value.first == "[" else { return false }
            var stack: [Unicode.Scalar] = []
            var inString = false
            var escaped = false
            var hexRemaining = 0
            let scalars = Array(value.unicodeScalars)
            var index = 0
            while index < scalars.count {
                let ch = scalars[index]
                defer { index += 1 }
                if inString {
                    if ch.value < 0x20 { return false }
                    if hexRemaining > 0 {
                        guard (48...57).contains(ch.value) || (65...70).contains(ch.value) ||
                                (97...102).contains(ch.value) else { return false }
                        hexRemaining -= 1
                    } else if escaped {
                        guard "\"\\/bfnrtu".unicodeScalars.contains(ch) else { return false }
                        if ch == "u" { hexRemaining = 4 }
                        escaped = false
                    } else if ch == "\\" { escaped = true }
                    else if ch == "\"" { inString = false }
                } else {
                    switch ch {
                    case "`": return false
                    case "\"": inString = true
                    case "{": stack.append("}")
                    case "[": stack.append("]")
                    case "}", "]":
                        guard stack.popLast() == ch, !stack.isEmpty else { return false }
                    default:
                        if CharacterSet.letters.contains(ch) && ch != "e" && ch != "E" {
                            let start = index
                            while index < scalars.count && CharacterSet.letters.contains(scalars[index]) {
                                index += 1
                            }
                            let word = scalars[start..<index].map { String($0) }.joined()
                            let atEnd = index == scalars.count
                            guard ["true", "false", "null"].contains(where: {
                                atEnd ? $0.hasPrefix(word) : $0 == word
                            }) else { return false }
                            index -= 1
                        } else if !("0123456789-+.eE,:".unicodeScalars.contains(ch) ||
                                    ch.properties.isWhitespace) {
                            return false
                        }
                    }
                }
            }
            return !stack.isEmpty
        }
        // Find a scalar's boundary without treating backticks in a string as fences.
        func scalarEnd(_ value: Substring) -> String.Index? {
            guard let first = value.unicodeScalars.first else { return nil }
            let scalars = s.unicodeScalars
            var i = value.startIndex
            if first == "\"" {
                i = scalars.index(after: i)
                var escaped = false
                while i < value.endIndex {
                    let ch = scalars[i]
                    if escaped { escaped = false }
                    else if ch == "\\" { escaped = true }
                    else if ch == "\"" { return scalars.index(after: i) }
                    i = scalars.index(after: i)
                }
                return nil
            }
            while i < value.endIndex {
                let ch = scalars[i]
                if ch.properties.isWhitespace || ch == "`" { break }
                i = scalars.index(after: i)
            }
            return i == value.startIndex ? nil : i
        }
        // Accept one JSON value, or the existing two-object hallucinated-prefix case.
        func payloadAndRemainder(_ body: Substring) -> (String, Substring, Bool)? {
            let isContainer = body.first == "{" || body.first == "["
            guard let end = isContainer ? containerEnd(body) : scalarEnd(body) else { return nil }
            let first = String(body[..<end])
            guard validJSON(first) else { return nil }
            let rest = body[end...].drop(while: \.isWhitespace)
            if first.first == "{", rest.first == "{",
               let secondEnd = containerEnd(rest) {
                let second = String(rest[..<secondEnd])
                guard validJSON(second) else { return nil }
                return (second, rest[secondEnd...].drop(while: \.isWhitespace), true)
            }
            return (first, rest, false)
        }
        func plainProse(_ value: Substring) -> Bool {
            // A separate JSON line is another candidate, even when prose surrounds it.
            for line in value.split(whereSeparator: \.isNewline) {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if let first = trimmed.first, "\"-0123456789tfn{[".contains(first),
                   validJSON(trimmed) { return false }
            }
            // Permit prose placeholders such as "{you}", but not another JSON value.
            let prose = String(value).replacingOccurrences(
                of: #"\{[A-Za-z_][A-Za-z0-9_]*\}"#, with: "", options: .regularExpression)
            return !prose.contains(where: { "`{}[]".contains($0) })
        }
        func afterClosingFences(_ value: Substring) -> Substring? {
            var rest = value
            var found = false
            var before = value.startIndex
            while before > s.startIndex {
                let previous = s.index(before: before)
                if s[previous].isNewline { break }
                guard s[previous].isWhitespace else { break }
                before = previous
            }
            var standalone = before == s.startIndex || s[s.index(before: before)].isNewline
            while rest.hasPrefix("```") {
                found = true
                rest = rest.dropFirst(3)
                guard rest.isEmpty || rest.first?.isWhitespace == true || rest.hasPrefix("```") else {
                    return nil
                }
                if standalone {
                    let sameLine = rest.drop(while: { $0.isWhitespace && !$0.isNewline })
                    guard sameLine.isEmpty || sameLine.first?.isNewline == true ||
                            sameLine.hasPrefix("```") else { return nil }
                }
                let next = rest.drop(while: \.isWhitespace)
                if rest[..<next.startIndex].contains(where: \.isNewline) {
                    standalone = true
                }
                rest = next
            }
            return found ? rest : nil
        }

        if validJSON(s) { return s }
        if let opening = s.range(of: "```"), plainProse(s[..<opening.lowerBound]) {
            var body = s[opening.upperBound...].drop(while: { $0 == " " || $0 == "\t" })
            // A language tag may occupy its own line, or be "json" inline.
            if let newline = body.firstIndex(where: \.isNewline) {
                let tag = body[..<newline].trimmingCharacters(in: .whitespacesAndNewlines)
                if !tag.isEmpty && !validJSON(tag) && tag.unicodeScalars.allSatisfy({
                    CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "_+-")).contains($0)
                }) {
                    body = body[body.index(after: newline)...]
                }
            }
            if body.prefix(4).lowercased() == "json" {
                let afterTag = body.dropFirst(4)
                if afterTag.first?.isWhitespace == true || afterTag.first == "{" || afterTag.first == "[" {
                    body = afterTag
                }
            }
            body = body.drop(while: \.isWhitespace)
            if let (payload, rest, droppedPrefix) = payloadAndRemainder(body) {
                if let prose = afterClosingFences(rest), plainProse(prose),
                   !droppedPrefix || (opening.lowerBound == s.startIndex && prose.isEmpty) {
                    return payload
                }
                if rest.isEmpty && opening.lowerBound == s.startIndex { return payload }
            }
            // Only a fence at the start may be removed without a complete value.
            if truncated && opening.lowerBound == s.startIndex {
                let trailingWhitespace = text.reversed().prefix(while: \.isWhitespace).reversed()
                let payload = String(body) + String(trailingWhitespace)
                if unfinishedContainer(payload) { return payload }
            }
        }
        // A template may have consumed the opening fence.
        if let (payload, rest, _) = payloadAndRemainder(s[...]),
           let tail = afterClosingFences(rest), tail.isEmpty {
            return payload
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
