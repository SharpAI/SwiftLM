import Foundation
import MLXLMCommon

/// OpenAI wire representation. Arguments remain a JSON string on the wire.
public struct BuddyToolCall: Codable, Equatable, Sendable {
    public struct Function: Codable, Equatable, Sendable {
        public let name: String
        public let arguments: String
        public init(name: String, arguments: String) {
            self.name = name
            self.arguments = arguments
        }
    }
    public let id: String
    public let type: String
    public let function: Function
    public init(id: String, function: Function) {
        self.id = id
        self.type = "function"
        self.function = function
    }
}

public struct BuddyToolDefinition: Decodable, Sendable {
    public struct Function: Decodable, Sendable {
        public let name: String
        public let description: String?
        public let parameters: [String: JSONValue]?
    }
    public let type: String
    public let function: Function
}

public enum BuddyToolChoice: Decodable, Sendable {
    case auto, none, named(String)
    private struct Named: Decodable {
        struct Function: Decodable { let name: String }
        let type: String
        let function: Function
    }
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(String.self) {
            switch value {
            case "auto", "required": self = .auto
            case "none": self = .none
            default: throw DecodingError.dataCorruptedError(in: container, debugDescription: "Invalid tool_choice")
            }
        } else {
            let value = try container.decode(Named.self)
            guard value.type == "function" else {
                throw DecodingError.dataCorruptedError(in: container, debugDescription: "Invalid tool_choice type")
            }
            self = .named(value.function.name)
        }
    }
}

public enum BuddyRequestError: Error {
    case invalidTool(String)
}

extension JSONValue {
    fileprivate var buddyTemplateValue: any Sendable {
        switch self {
        case .null: return (any Sendable)?.none as any Sendable
        case .bool(let x): return x
        case .int(let x): return x
        case .double(let x): return x
        case .string(let x): return x
        case .array(let x): return x.map { $0.buddyTemplateValue }
        case .object(let x): return x.mapValues { $0.buddyTemplateValue }
        }
    }
}


/// Shared wire encoder for the embedded server's complete and streaming responses.
public enum BuddyCompletionWire {
    public static func chunk(id: String, model: String, created: Int,
                             delta: [String: Any], finish: String? = nil) throws -> Data {
        let choice: [String: Any] = ["index": 0, "delta": delta, "finish_reason": finish as Any? ?? NSNull()]
        return try JSONSerialization.data(withJSONObject: [
            "id": id, "object": "chat.completion.chunk", "created": created,
            "model": model, "choices": [choice]
        ])
    }

    public static func callDelta(_ call: BuddyToolCall, index: Int, includeRole: Bool) -> [String: Any] {
        var delta: [String: Any] = ["tool_calls": [[
            "index": index, "id": call.id, "type": call.type,
            "function": ["name": call.function.name, "arguments": call.function.arguments]
        ] as [String: Any]]]
        if includeRole { delta["role"] = "assistant" }
        return delta
    }

    public static func completion(id: String, model: String, created: Int,
                                  text: String, calls: [BuddyToolCall], length: Bool = false) throws -> Data {
        var message: [String: Any] = ["role": "assistant", "content": text]
        if !calls.isEmpty {
            message["content"] = text.isEmpty ? NSNull() : text as Any
            message["tool_calls"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(calls))
        }
        let choice: [String: Any] = ["index": 0, "message": message,
                                     "finish_reason": length ? "length" : (calls.isEmpty ? "stop" : "tool_calls")]
        return try JSONSerialization.data(withJSONObject: [
            "id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": [choice],
            "usage": ["prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0]
        ])
    }
}


public struct BuddyHistoryMetadata: Decodable {
    public let name: String?
    public let tool_call_id: String?
    public let tool_calls: [BuddyToolCall]?
}

public struct BuddyThinkingRequest: Sendable {
    public let topLevel: Bool?
    public let kwarg: Bool?
    public init(topLevel: Bool?, kwarg: Bool?) {
        self.topLevel = topLevel
        self.kwarg = kwarg
    }
    public func resolve(serverFlag: Bool, gemma4: Bool, hasTools: Bool) -> Bool {
        if let topLevel { return topLevel }
        if let kwarg { return kwarg }
        return gemma4 && hasTools ? true : serverFlag
    }
}

public struct BuddyToolOptions: Decodable {
    public struct TemplateKwargs: Decodable {
        public let enable_thinking: Bool?
    }
    public let enable_thinking: Bool?
    public let chat_template_kwargs: TemplateKwargs?
    public var thinking: BuddyThinkingRequest {
        .init(topLevel: enable_thinking, kwarg: chat_template_kwargs?.enable_thinking)
    }
    public let tools: [BuddyToolDefinition]?
    public let tool_choice: BuddyToolChoice?

    public var allowedToolCalls: Set<String>? {
        switch tool_choice {
        case .none?: return []
        case .named(let name)?: return [name]
        default: return nil
        }
    }

    public func selectedTools() throws -> [[String: any Sendable]]? {
        let definitions = tools ?? []
        let selected: [BuddyToolDefinition]
        switch tool_choice ?? .auto {
        case .none: return nil
        case .auto: selected = definitions
        case .named(let name):
            guard let tool = definitions.first(where: { $0.function.name == name }) else {
                throw BuddyRequestError.invalidTool("Unknown function")
            }
            selected = [tool]
        }
        guard tools != nil else { return nil }
        return selected.map { tool in
            var function: [String: any Sendable] = ["name": tool.function.name]
            if let description = tool.function.description { function["description"] = description }
            if let parameters = tool.function.parameters { function["parameters"] = parameters.mapValues { $0.buddyTemplateValue } }
            return ["type": tool.type, "function": function] as [String: any Sendable]
        }
    }
}
