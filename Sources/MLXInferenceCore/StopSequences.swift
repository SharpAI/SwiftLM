import Foundation

// MARK: - Shared HTTP stop sequences

/// Chat template markers that terminate an assistant response.
public let chatStopMarkers = ["<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<turn|>", "<|tool_response|>"]

/// How many trailing characters of `text` must be withheld because they could still turn
/// out to be the opening of a stop sequence.
///
/// The stop check only ever fires on the chunk that *completes* a stop sequence, so a
/// stop split across two chunks had its first part streamed before the match was visible:
/// `stop: ["\nUser:"]` arriving as `"\nUser"` then `":"` sent `"\nUser"` to the client —
/// the exact text the client asked to be cut (#126). Withholding the ambiguous tail until
/// the next chunk resolves it closes that window, at the cost of one chunk of latency on
/// the tail. This mirrors ThinkingStateTracker's partial-tag handling.
///
/// Returns 0 when nothing is ambiguous, so the common case emits immediately.
public func pendingStopPrefixLength(_ text: String, stopSequences: [String]) -> Int {
    guard !stopSequences.isEmpty else { return 0 }
    let available = text.count
    var longest = 0
    for stop in stopSequences where !stop.isEmpty {
        let count = stop.count
        // A stop can span chunks even when it is one Character, e.g. CR + LF.
        // Single-byte characters cannot split, so skip the full length as usual.
        let canSplit = stop.utf8.count > count
        let limit = min(available, canSplit ? count : count - 1)
        for length in stride(from: limit, to: longest, by: -1) {
            let prefix = stop.prefix(length)
            if (length < count && text.hasSuffix(prefix)) ||
                (canSplit && endsInsideStopCharacter(text, prefix: prefix)) {
                longest = length
                break
            }
        }
    }
    return longest
}

private func endsInsideStopCharacter(_ text: String, prefix: Substring) -> Bool {
    guard let last = text.last, let target = prefix.last, last != target,
          text.dropLast().hasSuffix(prefix.dropLast()) else { return false }
    if target.isASCII { return last == "\r" && target == "\r\n" }
    // Use canonical decomposition so a split "e" + accent also matches a precomposed stop.
    let expected = String(target).decomposedStringWithCanonicalMapping
    guard expected.unicodeScalars.count > 1 else { return false }
    let received = last.isASCII ? String(last) : String(last).decomposedStringWithCanonicalMapping
    return expected.unicodeScalars.starts(with: received.unicodeScalars)
}

/// Trims `text` at the earliest stop sequence it contains.
///
/// Earliest *in the text*, not first in the caller's list: returning whichever entry
/// happened to be listed first kept everything between the real stop and that one, so
/// `stop: ["\nUser:", "X"]` against `"abXc\nUser:"` streamed `"abXc"` when the client
/// had asked to stop at `X` (#126).
///
/// `lookback` limits the search to the last `lookback` characters. Streaming callers
/// pass the length of text appended since their last scan plus `stopScanWindow(_:)`:
/// everything before it was already checked without a match, so a new match must end
/// inside the new text.
/// Without it, re-scanning the whole response on every chunk is O(n²). `nil` scans all.
public func checkStopSequences(_ text: String, stopSequences: [String], lookback: Int? = nil) -> (String, String)? {
    let searchStart = lookback.flatMap {
        text.index(text.endIndex, offsetBy: -$0, limitedBy: text.startIndex)
    } ?? text.startIndex
    let searched = text[searchStart...]
    var earliest: (index: String.Index, stop: String)?
    for stop in stopSequences where !stop.isEmpty {
        guard let range = searched.range(of: stop) else { continue }
        if earliest == nil || range.lowerBound < earliest!.index {
            earliest = (range.lowerBound, stop)
        }
    }
    guard let earliest else { return nil }
    return (String(text[text.startIndex..<earliest.index]), earliest.stop)
}

/// OpenAI's `stop` is "string / array / null": a single sequence may be sent bare, and
/// several clients do. Decoding only the array form answered those requests with a 500.
public struct StopSequences: Decodable {
    public let values: [String]

    public init(from decoder: Swift.Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let single = try? container.decode(String.self) {
            values = [single]
        } else {
            values = try container.decode([String].self)
        }
    }
}

/// Holds an ambiguous suffix until the next chunk resolves a stop marker.
public struct StopSequenceMatcher {
    private let stops: [String]
    private var pending = ""
    public private(set) var matched = false

    public init(_ stops: [String]) {
        self.stops = stops.filter { !$0.isEmpty }
    }

    public mutating func append(_ text: String) -> String {
        guard !matched else { return "" }
        pending += text
        if let (prefix, _) = checkStopSequences(pending, stopSequences: stops) {
            pending = ""
            matched = true
            return prefix
        }
        let held = pendingStopPrefixLength(pending, stopSequences: stops)
        let output = String(pending.dropLast(held))
        pending = String(pending.suffix(held))
        return output
    }

    public mutating func finish() -> String {
        defer { pending = "" }
        return matched ? "" : pending
    }
}
