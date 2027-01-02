// ChatMessage.swift — SwiftLM shared message model
// Used by both MLXInferenceCore and SwiftLM Chat UI

import Foundation
import MLXLMCommon

/// Represents a single turn in a chat conversation.
public struct ChatMessage: Identifiable, Codable, Equatable, Sendable {
    public let id: UUID
    public let role: Role
    public var content: String
    public var thinkingContent: String?
    public let timestamp: Date
    public var toolCalls: [BuddyToolCall]?
    public var toolCallID: String?
    public var name: String?

    public enum Role: String, Codable, Sendable {
        case system
        case user
        case assistant
        case tool
    }

    public init(role: Role, content: String, thinkingContent: String? = nil, id: UUID = UUID(), timestamp: Date = Date(), toolCalls: [BuddyToolCall]? = nil, toolCallID: String? = nil, name: String? = nil) {
        self.id = id
        self.role = role
        self.content = content
        self.thinkingContent = thinkingContent
        self.timestamp = timestamp
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
        self.name = name
    }

    // Convenience constructors
    public static func system(_ content: String) -> ChatMessage {
        ChatMessage(role: .system, content: content)
    }
    public static func user(_ content: String) -> ChatMessage {
        ChatMessage(role: .user, content: content)
    }
    public static func assistant(_ content: String, thinkingContent: String? = nil) -> ChatMessage {
        ChatMessage(role: .assistant, content: content, thinkingContent: thinkingContent)
    }
    public static func tool(_ content: String) -> ChatMessage {
        ChatMessage(role: .tool, content: content)
    }
}

extension ChatMessage {
    /// Structured history is passed through MLX's chat message generator so model
    /// templates receive the same tool metadata as the CLI server.
    public func buddyChatMessage() throws -> Chat.Message {
        switch role {
        case .system: return .system(content)
        case .user: return .user(content)
        case .tool: return .tool(content, id: toolCallID, name: name)
        case .assistant:
            // Qualified: SwiftBuddy's app module declares its own `ToolCall`, which would shadow MLXLMCommon's.
            let calls = toolCalls?.map { call -> MLXLMCommon.ToolCall in
                let data = Data(call.function.arguments.utf8)
                let args = (try? JSONDecoder().decode([String: JSONValue].self, from: data)) ?? [:]
                return MLXLMCommon.ToolCall(function: .init(name: call.function.name, arguments: args), id: call.id)
            }
            return .assistant(content, toolCalls: calls)
        }
    }
}
