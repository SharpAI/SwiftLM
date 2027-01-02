// ChatViewModel.swift — Bridges InferenceEngine actor to SwiftUI
import SwiftUI
import Combine
import SwiftData
#if canImport(MLXInferenceCore)
import MLXInferenceCore
#endif

@MainActor
final class ChatViewModel: ObservableObject {
    @Published var messages: [ChatMessage] = []
    @Published var streamingText: String = ""
    @Published var thinkingText: String? = nil
    @Published var isGenerating: Bool = false
    @Published var config: GenerationConfig = .load() {
        didSet { scheduleConfigSave() }
    }
    @Published var systemPrompt: String = {
        UserDefaults.standard.string(forKey: "swiftlm.systemPrompt") ?? ""
    }() {
        didSet { scheduleSystemPromptSave() }
    }
    public var currentWing: String? = nil
    weak var engine: InferenceEngine?
    var modelContext: ModelContext?
    private var generationTask: Task<Void, Never>?
    private var activeGenerationID: UUID?
    private var activeSession: ChatSession?

    typealias TokenStreamFactory = @MainActor ([ChatMessage], GenerationConfig) -> AsyncStream<GenerationToken>
    typealias ToolCallHandler = @MainActor (String, [String: Any]) async throws -> String
    typealias IdentityPayloadBuilder = @MainActor (String) async -> String

    private let tokenStreamFactory: TokenStreamFactory?
    private let toolCallHandler: ToolCallHandler
    private let identityPayloadBuilder: IdentityPayloadBuilder?

    init(
        tokenStreamFactory: TokenStreamFactory? = nil,
        toolCallHandler: @escaping ToolCallHandler = { name, arguments in
            try await MemoryPalaceTools.handleToolCall(name: name, arguments: arguments)
        },
        identityPayloadBuilder: IdentityPayloadBuilder? = nil
    ) {
        self.tokenStreamFactory = tokenStreamFactory
        self.toolCallHandler = toolCallHandler
        self.identityPayloadBuilder = identityPayloadBuilder
    }

    // MARK: — Debounced persistence
    // Saves are debounced at 0.5 s so rapid slider drags or keystrokes
    // don't saturate UserDefaults with synchronous writes and cause UI jank.
    private var configSaveWork: DispatchWorkItem?
    private var systemPromptSaveWork: DispatchWorkItem?

    private func scheduleConfigSave() {
        configSaveWork?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.config.save() }
        configSaveWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5, execute: work)
    }

    private func scheduleSystemPromptSave() {
        systemPromptSaveWork?.cancel()
        let snapshot = systemPrompt
        let work = DispatchWorkItem {
            UserDefaults.standard.set(snapshot, forKey: "swiftlm.systemPrompt")
        }
        systemPromptSaveWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5, execute: work)
    }

    // MARK: — Send

    func send(_ userText: String) async {
        guard !isGenerating else { return }
        let streamFactory: TokenStreamFactory
        if let customFactory = tokenStreamFactory {
            streamFactory = customFactory
        } else if let engine {
            streamFactory = { messages, config in
                engine.generate(messages: messages, config: config, inlineThinkingForDisplay: true)
            }
        } else {
            return
        }

        let userMessage = ChatMessage.user(userText)
        messages.append(userMessage)

        if let context = modelContext, let session = activeSession {
            let turn = ChatTurn(id: userMessage.id, roleRaw: "user", content: userMessage.content, timestamp: userMessage.timestamp, session: session)
            context.insert(turn)
            try? context.save()
        }

        let generationID = UUID()
        activeGenerationID = generationID
        isGenerating = true
        streamingText = ""
        thinkingText = nil
        
        var fullMessages = messages
        
        // 1. Prepend System Persona dynamically for the MLX Engine context (Stateless & Cache-Perfect)
        let identityPayload = if let identityPayloadBuilder {
            await identityPayloadBuilder(userText)
        } else {
            await buildIdentityPayload(userText: userText)
        }
        guard activeGenerationID == generationID, !Task.isCancelled else {
            if activeGenerationID == generationID {
                activeGenerationID = nil
                streamingText = ""
                thinkingText = nil
                isGenerating = false
            }
            return
        }
        if !identityPayload.isEmpty {
            // Remove any existing system roles to prevent duplication
            fullMessages.removeAll { $0.role == .system }
            fullMessages.insert(ChatMessage.system(identityPayload), at: 0)
        }
        
        // Squash consecutive roles to prevent Jinja alternation crashes on strict models (e.g., Gemma)
        var collapsedMessages: [ChatMessage] = []
        for msg in fullMessages {
            if let last = collapsedMessages.last, last.role == msg.role {
                collapsedMessages[collapsedMessages.count - 1].content += "\n\n" + msg.content
            } else {
                collapsedMessages.append(msg)
            }
        }
        fullMessages = collapsedMessages

        let task = Task { @MainActor in
            defer {
                if self.activeGenerationID == generationID {
                    self.activeGenerationID = nil
                    self.generationTask = nil
                    self.streamingText = ""
                    self.thinkingText = nil
                    self.isGenerating = false
                }
            }

            var latestMessages = fullMessages
            var shouldGenerateAgain = true
            var depth = 0
            var carriedThinking: String? = nil
            
            while shouldGenerateAgain && depth < 3 {
                guard self.activeGenerationID == generationID, !Task.isCancelled else { return }
                shouldGenerateAgain = false
                depth += 1

                self.streamingText = ""
                self.thinkingText = carriedThinking
                
                var response = ""
                var thinking = ""
                var display = ThinkingDisplay()
                var receivedInlineChunk = false

                for await token in streamFactory(latestMessages, self.config) {
                    guard self.activeGenerationID == generationID, !Task.isCancelled else { return }

                    if token.isThinking {
                        thinking += token.text
                    } else {
                        if !receivedInlineChunk {
                            display = ThinkingDisplay(startsInThinking: token.startsInThinking)
                            receivedInlineChunk = true
                        }
                        response += token.text
                        display.append(token.text)
                    }
                    self.thinkingText = Self.combineThinking(carriedThinking, thinking, display.reasoning)
                    self.streamingText = display.visible
                }

                guard self.activeGenerationID == generationID, !Task.isCancelled else { return }

                display.finish(response: response)
                // Recover only the legacy leading, unclosed <think> case.
                // A tool opener must otherwise have appeared in the raw stream
                // while the tracker was responding.
                var recovered: ParsedResponse?
                if !display.startsInThinking,
                   response.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("<think>"),
                   !response.contains("</think>") {
                    recovered = Self.parseResponse(response)
                }
                let effectiveThinking = Self.combineThinking(carriedThinking, thinking, display.reasoning)
                self.thinkingText = effectiveThinking

                // First, check if there's a tool call outside closed <think> blocks
                if let toolCall = display.toolCall ?? recovered?.toolCall {
                    // Extract visible text BEFORE the tool call to save as assistant message
                    let textBeforeTool = (display.visibleBeforeTool ?? recovered?.visibleBeforeTool ?? "")
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    let toolThinking = Self.combineThinking(carriedThinking, thinking,
                        display.toolCall != nil ? display.thinkingBeforeTool : recovered?.thinkingBeforeTool)
                    if !textBeforeTool.isEmpty {
                        let msg = self.commitAssistantMessage(textBeforeTool, thinkingContent: toolThinking)
                        latestMessages.append(msg)
                        carriedThinking = nil
                    } else {
                        // Pure tool-call pass with no pre-tool visible text: carry reasoning forward
                        // so the follow-up answer preserves it.
                        carriedThinking = toolThinking
                    }

                    // Clear streaming state before awaiting the tool so stopGeneration() cannot
                    // re-commit pre-tool text or raw <tool_call> markup as a duplicate message.
                    self.streamingText = ""
                    self.thinkingText = nil
                    
                    // Execute tool natively!
                    let toolMessageContent: String
                    do {
                        toolMessageContent = try await self.toolCallHandler(toolCall.name, toolCall.parameters ?? [:])
                    } catch {
                        toolMessageContent = "Error executing tool: \(error.localizedDescription)"
                    }

                    guard self.activeGenerationID == generationID, !Task.isCancelled else { return }

                    let toolMsg = ChatMessage.tool(toolMessageContent)
                    self.messages.append(toolMsg)
                    latestMessages.append(toolMsg)
                    // Trigger generation loop again!
                    shouldGenerateAgain = true
                    continue
                }

                // If no tool call, commit the standard completed message
                let finalVisible = display.visible.trimmingCharacters(in: .whitespacesAndNewlines)
                if !finalVisible.isEmpty {
                    self.commitAssistantMessage(finalVisible, thinkingContent: effectiveThinking)
                    carriedThinking = nil
                }
            } // end while
        }
        generationTask = task

        await withTaskCancellationHandler {
            await task.value
        } onCancel: {
            task.cancel()
        }
    }

    /// Incremental CLI framing with opaque tool arguments. Only possible tool
    /// delimiters and partial thinking tags are held between chunks.
    @MainActor
    struct ThinkingDisplay {
        let startsInThinking: Bool
        private var tracker: ThinkingStateTracker
        private var pending = ""
        private var toolText: String?
        private var toolBodyIsJSON: Bool?
        private var toolOriginalVisible = ""
        private var toolOriginalReasoning = ""
        private var toolPrefixReasoning: String?
        private var toolPrefixVisible: String?
        private(set) var toolCall: ToolCall?
        private(set) var visibleBeforeTool: String?
        private(set) var visible = ""
        private(set) var reasoning = ""
        private(set) var thinkingBeforeTool: String?

        init(startsInThinking: Bool = false) {
            self.startsInThinking = startsInThinking
            tracker = ThinkingStateTracker(startInThinking: startsInThinking)
        }

        private mutating func consumeText(_ text: String) {
            let part = tracker.process(text)
            reasoning += part.reasoning
            visible += part.content
        }

        private mutating func consumeTool(_ text: String) {
            toolText? += text
            if tracker.phase == .thinking { reasoning += text } else { visible += text }
        }

        // An unfinished or plainly non-JSON tool opener is ordinary text.
        // Replay it through the thinking tracker so a closing thought tag
        // inside the provisional text can still change channels.
        private mutating func replayTool(_ tail: String) {
            let raw = (toolText ?? "") + tail
            visible = toolOriginalVisible
            reasoning = toolOriginalReasoning
            toolText = nil
            toolBodyIsJSON = nil
            toolPrefixVisible = nil
            toolPrefixReasoning = nil
            consumeText(raw)
        }

        mutating func append(_ text: String) {
            pending += text
            while !pending.isEmpty {
                if toolText != nil, toolBodyIsJSON == nil,
                   let first = pending.firstIndex(where: { !$0.isWhitespace }) {
                    if pending[first] == "{" {
                        toolBodyIsJSON = true
                    } else {
                        let end = pending.index(after: first)
                        let literal = String(pending[..<end])
                        pending = String(pending[end...])
                        replayTool(literal)
                        continue
                    }
                }
                let marker = toolText == nil ? "<tool_call>" : "</tool_call>"
                if let range = pending.range(of: marker) {
                    let before = String(pending[..<range.lowerBound])
                    pending = String(pending[range.upperBound...])
                    if toolText == nil {
                        consumeText(before)
                        let tail = tracker.flush()
                        reasoning += tail.reasoning
                        visible += tail.content
                        toolOriginalVisible = visible
                        toolOriginalReasoning = reasoning
                        toolBodyIsJSON = nil
                        toolPrefixReasoning = tracker.phase == .responding ? reasoning : nil
                        toolPrefixVisible = tracker.phase == .responding ? visible : nil
                        toolText = ""
                        consumeTool(marker)
                    } else {
                        consumeTool(before + marker)
                        if let toolText, let call = ChatViewModel.parseResponse(toolText).toolCall,
                           toolCall == nil, tracker.phase == .responding {
                            toolCall = call
                            thinkingBeforeTool = toolPrefixReasoning
                            visibleBeforeTool = toolPrefixVisible
                        }
                        toolText = nil
                        toolBodyIsJSON = nil
                        toolPrefixReasoning = nil
                        toolPrefixVisible = nil
                    }
                    continue
                }
                let hold = (1..<marker.count).reversed().first {
                    pending.hasSuffix(String(marker.prefix($0)))
                } ?? 0
                let ready = String(pending.dropLast(hold))
                pending = String(pending.suffix(hold))
                if toolText == nil { consumeText(ready) } else { consumeTool(ready) }
                break
            }
        }

        private mutating func drainPending() {
            if toolText == nil { consumeText(pending) } else { consumeTool(pending) }
            pending = ""
            let tail = tracker.flush()
            reasoning += tail.reasoning
            visible += tail.content
        }

        mutating func finish(response: String) {
            // An unfinished JSON payload in the response stays opaque. Inside
            // thinking, replay it so a real closing thought tag can be recognized.
            var replayStart: String.Index?
            if let toolText, tracker.phase == .thinking {
                let raw = toolText + pending
                replayStart = response.range(of: raw, options: [.backwards, .anchored, .literal])?.lowerBound
                let tail = pending
                pending = ""
                replayTool(tail)
            }
            drainPending()

            // An unclosed XML tag in ordinary prose can be a literal example.
            // Find the opener that actually entered the current block. Repeated
            // mentions inside that block do not start new blocks.
            guard tracker.phase == .thinking, tracker.activeOpener == "<think>" else { return }
            // The unfinished tool suffix was replayed as ordinary thinking text.
            // Keep that interpretation in both scans, without changing complete
            // tool frames earlier in the response.
            func appendForScan(_ range: Range<String.Index>, to display: inout ThinkingDisplay) {
                guard let replayStart, range.upperBound > replayStart else {
                    display.append(String(response[range]))
                    return
                }
                if range.lowerBound <= replayStart {
                    display.append(String(response[range.lowerBound..<replayStart]))
                    display.drainPending()
                    display.consumeText(String(response[replayStart..<range.upperBound]))
                } else {
                    display.consumeText(String(response[range]))
                }
            }

            var scan = ThinkingDisplay(startsInThinking: startsInThinking)
            var cursor = response.startIndex
            var candidate: String.Index?
            while let open = response.range(of: "<think>", range: cursor..<response.endIndex) {
                appendForScan(cursor..<open.lowerBound, to: &scan)
                scan.drainPending()
                if scan.tracker.phase == .responding, scan.toolText == nil {
                    candidate = open.lowerBound
                }
                appendForScan(open, to: &scan)
                cursor = open.upperBound
            }
            guard let candidate else { return }
            var prefix = ThinkingDisplay(startsInThinking: startsInThinking)
            appendForScan(response.startIndex..<candidate, to: &prefix)
            prefix.drainPending()
            guard prefix.tracker.phase == .responding, prefix.toolText == nil,
                  !prefix.visible.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
            visible = prefix.visible + String(response[candidate...])
            reasoning = prefix.reasoning
        }
    }

    static func displayThinking(
        _ response: String, startsInThinking: Bool = false, finished: Bool
    ) -> (visible: String, thinking: String?) {
        var display = ThinkingDisplay(startsInThinking: startsInThinking)
        display.append(response)
        if finished { display.finish(response: response) }
        return (display.visible, display.reasoning.isEmpty ? nil : display.reasoning)
    }

    struct ParsedResponse {
        let visible: String
        let thinking: String?
        let toolCall: ToolCall?
        let visibleBeforeTool: String?
        let thinkingBeforeTool: String?
    }

    private static func combineThinking(_ parts: String?...) -> String? {
        let nonEmpty = parts.compactMap { value -> String? in
            guard let value, !value.isEmpty else { return nil }
            return value
        }
        return nonEmpty.isEmpty ? nil : nonEmpty.joined(separator: "\n")
    }

    private static func findFirstValidToolCall(
        in text: String,
        from start: String.Index
    ) -> (range: Range<String.Index>, call: ToolCall)? {
        var searchStart = start
        while searchStart < text.endIndex,
              let openRange = text.range(of: "<tool_call>", range: searchStart..<text.endIndex),
              let closeRange = text.range(of: "</tool_call>", range: openRange.upperBound..<text.endIndex) {
            let blockRange = openRange.lowerBound..<closeRange.upperBound
            if let call = ExtractionService.extractToolCall(from: String(text[blockRange])) {
                return (blockRange, call)
            }
            searchStart = closeRange.upperBound
        }
        return nil
    }

    /// Parses raw response text in a single left-to-right pass so `<think>` and `<tool_call>`
    /// spans do not interfere:
    /// - `<tool_call>...</tool_call>` blocks are treated atomically, keeping literal `<think>`
    ///   inside tool arguments intact.
    /// - Closed `<think>...</think>` blocks are extracted into `thinking` and skip any example
    ///   `<tool_call>` cited inside them; closing tags are always searched after `<think>` to
    ///   avoid inverted-range crashes.
    /// - An unclosed `<think>` is treated as thinking only at the start of the response before
    ///   any closed thought or visible text; if a complete `<tool_call>` follows it, the
    ///   pre-call reasoning is captured and the tool call still executes. Unclosed `<think>`
    ///   mentions in normal prose remain literal visible text.
    static func parseResponse(_ response: String) -> ParsedResponse {
        var visible = ""
        var thoughts: [String] = []
        var extractedToolCall: ToolCall?
        var visibleBeforeTool: String?
        var thinkingBeforeTool: String?
        var cursor = response.startIndex

        while cursor < response.endIndex {
            let nextThink = response.range(of: "<think>", range: cursor..<response.endIndex)
            let nextTool = response.range(of: "<tool_call>", range: cursor..<response.endIndex)

            if let toolRange = nextTool, nextThink.map({ toolRange.lowerBound < $0.lowerBound }) ?? true {
                visible += response[cursor..<toolRange.lowerBound]
                if let toolEnd = response.range(of: "</tool_call>", range: toolRange.upperBound..<response.endIndex) {
                    let blockRange = toolRange.lowerBound..<toolEnd.upperBound
                    if extractedToolCall == nil,
                       let call = ExtractionService.extractToolCall(from: String(response[blockRange])) {
                        extractedToolCall = call
                        visibleBeforeTool = visible
                        thinkingBeforeTool = thoughts.isEmpty ? nil : thoughts.joined(separator: "\n")
                    }
                    visible += response[blockRange]
                    cursor = toolEnd.upperBound
                } else {
                    visible += response[toolRange.lowerBound...]
                    cursor = response.endIndex
                }
            } else if let thinkRange = nextThink {
                visible += response[cursor..<thinkRange.lowerBound]
                if let thinkEnd = response.range(of: "</think>", range: thinkRange.upperBound..<response.endIndex) {
                    thoughts.append(String(response[thinkRange.upperBound..<thinkEnd.lowerBound]))
                    cursor = thinkEnd.upperBound
                } else {
                    let isLeadingThink = thoughts.isEmpty
                        && visible.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    if isLeadingThink {
                        if let toolMatch = findFirstValidToolCall(in: response, from: thinkRange.upperBound) {
                            thoughts.append(String(response[thinkRange.upperBound..<toolMatch.range.lowerBound]))
                            cursor = toolMatch.range.lowerBound
                        } else {
                            thoughts.append(String(response[thinkRange.upperBound...]))
                            cursor = response.endIndex
                        }
                    } else {
                        // Literal prose mention of `<think>` without a closing tag: keep intact
                        // and continue scanning so any later `<tool_call>` is still extracted.
                        visible += response[thinkRange]
                        cursor = thinkRange.upperBound
                    }
                }
            } else {
                visible += response[cursor...]
                cursor = response.endIndex
            }
        }

        let joinedThinking = thoughts.isEmpty ? nil : thoughts.joined(separator: "\n")
        return ParsedResponse(
            visible: visible,
            thinking: joinedThinking,
            toolCall: extractedToolCall,
            visibleBeforeTool: visibleBeforeTool,
            thinkingBeforeTool: thinkingBeforeTool
        )
    }

    /// Splits inline `<think>...</think>` blocks out of raw response text without crashing
    /// when a stray `</think>` appears before `<think>`, preserving `<tool_call>` payloads
    /// and literal prose mentions of `<think>`.
    static func splitRawThinking(from response: String) -> (visible: String, thinking: String?) {
        let parsed = parseResponse(response)
        return (parsed.visible, parsed.thinking)
    }

    @discardableResult
    private func commitAssistantMessage(_ content: String, thinkingContent: String?) -> ChatMessage {
        let msg = ChatMessage.assistant(content, thinkingContent: thinkingContent)
        messages.append(msg)
        if let context = modelContext, let session = activeSession {
            let turn = ChatTurn(
                id: msg.id,
                roleRaw: "assistant",
                content: msg.content,
                thinkingContent: thinkingContent,
                timestamp: msg.timestamp,
                session: session
            )
            context.insert(turn)
            try? context.save()
        }
        return msg
    }

    // MARK: — Controls

    func stopGeneration() {
        stopGeneration(commitPartial: true)
    }

    private func stopGeneration(commitPartial: Bool) {
        activeGenerationID = nil
        generationTask?.cancel()
        generationTask = nil
        if commitPartial && !streamingText.isEmpty {
            commitAssistantMessage(streamingText, thinkingContent: thinkingText)
        }
        streamingText = ""
        thinkingText = nil
        isGenerating = false
    }

    func newConversation() {
        stopGeneration()
        
        let targetWing = currentWing ?? "CORE_SYSTEM"
        
        if let context = modelContext {
            let fetchDesc = FetchDescriptor<ChatSession>()
            let allSessions = try? context.fetch(fetchDesc)
            
            // Find session matching this wing
            let session = allSessions?.first(where: { 
                if targetWing == "CORE_SYSTEM" { return $0.wingName == nil }
                return $0.wingName == targetWing 
            })
            
            if let existing = session {
                activeSession = existing
                // Restore history chronologically
                let sortedTurns = existing.turns.sorted { $0.timestamp < $1.timestamp }
                messages = sortedTurns.map { turn in
                    let role: ChatMessage.Role = turn.roleRaw == "assistant" ? .assistant : (turn.roleRaw == "system" ? .system : .user)
                    return ChatMessage(role: role, content: turn.content, thinkingContent: turn.thinkingContent, id: turn.id, timestamp: turn.timestamp)
                }
            } else {
                // Creates the fresh session!
                let wingParam = targetWing == "CORE_SYSTEM" ? nil : targetWing
                let newSession = ChatSession(wingName: wingParam)
                context.insert(newSession)
                try? context.save()
                activeSession = newSession
                messages = []
            }
        } else {
            messages = []
        }
    }
    
    func clearHistory() {
        stopGeneration(commitPartial: false)
        messages.removeAll()
        if let context = modelContext, let session = activeSession {
            // Delete all stored turns for this session
            for turn in session.turns {
                context.delete(turn)
            }
            try? context.save()
            // Reset the loaded session state so we start fresh
            session.turns.removeAll()
        }
    }
    
    // MARK: - Tool Calling & Context Injection
    public func buildIdentityPayload(userText: String = "") async -> String {
        var wakeUpText = ""
        var activeRagDirective = ""
        
        if let wing = currentWing {
            do {
                // L0: Identity (~50 tokens, Always loaded)
                let l0Identity = try MemoryPalaceService.shared.fetchRoomContents(wingName: wing, roomName: "background")
                
                // L1: Critical facts - team, projects, preferences (~120 tokens, Always loaded)
                let prefs = try MemoryPalaceService.shared.fetchRoomContents(wingName: wing, roomName: "preferences")
                let facts = try MemoryPalaceService.shared.fetchRoomContents(wingName: wing, roomName: "corpus")
                
                let l1Facts = prefs + facts
                
                // Truncate L1 payload to ~120 tokens (approx 500 chars) to prevent prompt bloat 
                // matching the AAAK MemPalace layers.py spec
                var l1Text = ""
                for fact in l1Facts {
                    if l1Text.count + fact.count > 600 {
                        l1Text += "\n  ... (more in L3 search)"
                        break
                    }
                    l1Text += "\n - \(fact)"
                }
                
                wakeUpText = "[SYSTEM OVERRIDE]: YOU ARE \(wing.uppercased()). YOU ARE NOT AN AI OPEN WEIGHTS MODEL. DO NOT INTRODUCE YOURSELF AS GEMINA OR LLAMA. ALWAYS RESPOND ENTIRELY IN CHARACTER.\n\n"
                
                if !l0Identity.isEmpty {
                    wakeUpText += "[L0 IDENTITY]:\n" + l0Identity.joined(separator: "\n") + "\n\n"
                }
                
                if !l1Text.isEmpty {
                    wakeUpText += "[L1 CRITICAL FACTS & PREFERENCES]:" + l1Text + "\n\n"
                }
                
                // ACTIVE RAG HOOK
                if !userText.isEmpty {
                    let facts = try MemoryPalaceService.shared.searchMemories(query: userText, wingName: wing)
                    if !facts.isEmpty {
                        let factList = facts.map { "- [\($0.hallType)] \($0.text)" }.joined(separator: "\n")
                        activeRagDirective = "\n\n[RELEVANT MEMORY CONTEXT FOR THIS TURN]:\n\(factList)\n\nYou must strictly incorporate these facts if they are relevant here."
                    }
                }
            } catch {
                print("RAG Pre-Fetch Failed: \(error.localizedDescription)")
            }
        }
        
        let toolInjection = MemoryPalaceTools.schemaManifestString
        
        return wakeUpText + systemPrompt + activeRagDirective + "\n\n" + toolInjection
    }
}
