import ComposableArchitecture
import Foundation

/// Every chat on the device, the open one, and the reply being written.
@Reducer
struct Chat {
    @ObservableState
    struct State: Equatable {
        @Shared(.conversations) var conversations
        @Shared(.currentChatID) var currentID
        @Shared(.generation) var generation
        @Shared(.engine) var engine
        @Shared(.selectedModelID) var selectedModelID
        @SharedReader(.thinkingEnabled) var thinkingEnabled
        /// The system prompt for the next new chat, set before its first message.
        var pendingSystemPrompt: String?
        /// Bumps on every send, for haptics and scrolling.
        var sendCount = 0
        var thinkingStarted: Date?

        var current: Conversation? { currentID.flatMap { conversations[id: $0] } }
        var isGenerating: Bool { generation != nil }

        /// The open chat's system prompt, or the next new chat's.
        var systemPrompt: String? { current.map(\.systemPrompt) ?? pendingSystemPrompt }
    }

    enum Action {
        case sendTapped(text: String, attachments: [Attachment])
        case retryTapped(messageID: UUID, modelID: String?)
        case stopTapped
        case newChatTapped
        case chatOpened(UUID)
        case systemPromptSaved(String)
        case renamed(id: UUID, title: String)
        case deleteConfirmed(UUID)
        case deleteAllConfirmed
        case samplesRequested
        case modelLoaded(String)
        case replyUpdated(ReplyUpdate)
        case replyFinished
        case replyFailed(String)
    }

    enum CancelID { case reply }

    @Dependency(\.engine) var engine
    @Dependency(\.date.now) var now

    var body: some ReducerOf<Self> {
        Reduce { state, action in
            switch action {
            case let .sendTapped(text, attachments):
                let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !text.isEmpty || !attachments.isEmpty, !state.isGenerating, let modelID = state.selectedModelID else {
                    return .none
                }
                let id: UUID
                if let current = state.current {
                    id = current.id
                } else {
                    let conversation = Conversation(
                        title: Conversation.title(for: text.isEmpty ? attachments[0].name : text),
                        systemPrompt: state.pendingSystemPrompt)
                    state.pendingSystemPrompt = nil
                    state.$conversations.withLock { _ = $0.insert(conversation, at: 0) }
                    state.$currentID.withLock { $0 = conversation.id }
                    id = conversation.id
                }
                let message = StoredMessage(role: .user, text: text, attachments: attachments.isEmpty ? nil : attachments)
                state.$conversations.withLock { $0.update(id, at: now) { $0.messages.append(message) } }
                state.sendCount += 1
                return generate(in: id, modelID: modelID, state: &state)

            case let .retryTapped(messageID, modelID):
                if let modelID { state.$selectedModelID.withLock { $0 = modelID } }
                guard !state.isGenerating, let id = state.currentID, let modelID = state.selectedModelID else { return .none }
                state.$conversations.withLock {
                    $0.update(id, at: now) { conversation in
                        guard let index = conversation.messages.firstIndex(where: { $0.id == messageID }) else { return }
                        conversation.messages.removeSubrange(index...)
                    }
                }
                return generate(in: id, modelID: modelID, state: &state)

            case .stopTapped:
                return stop(&state)

            case .newChatTapped:
                state.$currentID.withLock { $0 = nil }
                state.pendingSystemPrompt = nil
                return .none

            case let .chatOpened(id):
                state.$currentID.withLock { $0 = id }
                return .none

            case let .systemPromptSaved(prompt):
                let prompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
                let value = prompt.isEmpty ? nil : prompt
                if let id = state.currentID, state.current != nil {
                    state.$conversations.withLock { $0[id: id]?.systemPrompt = value }
                } else {
                    state.pendingSystemPrompt = value
                }
                return .none

            case let .renamed(id, title):
                let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !title.isEmpty else { return .none }
                state.$conversations.withLock { $0[id: id]?.title = title }
                return .none

            case let .deleteConfirmed(id):
                let effect = state.generation?.conversationID == id ? stop(&state) : .none
                state.$conversations.withLock { _ = $0.remove(id: id) }
                if state.currentID == id { state.$currentID.withLock { $0 = nil } }
                return effect

            case .deleteAllConfirmed:
                let effect = stop(&state)
                state.$conversations.withLock { $0 = [] }
                state.$currentID.withLock { $0 = nil }
                return effect

            case .samplesRequested:
                let effect = stop(&state)
                state.$conversations.withLock { $0 = IdentifiedArray(uniqueElements: SampleChats.make()) }
                state.$currentID.withLock { $0 = nil }
                state.pendingSystemPrompt = nil
                return effect

            case let .modelLoaded(id):
                state.$engine.withLock { $0.loadedModelID = id }
                state.$generation.withLock { $0?.phase = .reading }
                return .none

            case let .replyUpdated(update):
                guard let generation = state.generation else { return .none }
                let reasoning = update.reasoning?.trimmingCharacters(in: .whitespacesAndNewlines)
                let text = update.text.trimmingCharacters(in: .whitespacesAndNewlines)
                if text.isEmpty, let reasoning, !reasoning.isEmpty {
                    if state.thinkingStarted == nil { state.thinkingStarted = now }
                    state.$generation.withLock { $0?.phase = .thinking }
                } else if !text.isEmpty {
                    state.$generation.withLock { $0?.phase = .writing }
                }
                let thinkingStarted = state.thinkingStarted
                state.$conversations.withLock {
                    $0.update(generation.conversationID, at: now) { conversation in
                        guard let index = conversation.messages.firstIndex(where: { $0.id == generation.messageID }) else { return }
                        var message = conversation.messages[index]
                        message.reasoning = (reasoning?.isEmpty ?? true) ? nil : reasoning
                        message.text = text
                        if !text.isEmpty, message.thinkingSeconds == nil, let thinkingStarted {
                            message.thinkingSeconds = now.timeIntervalSince(thinkingStarted)
                        }
                        if let stats = update.stats { message.stats = stats }
                        conversation.messages[index] = message
                    }
                }
                return .none

            case .replyFinished:
                finish(&state)
                return .none

            case let .replyFailed(error):
                if let generation = state.generation {
                    state.$conversations.withLock {
                        $0.update(generation.conversationID, at: now) { conversation in
                            guard let index = conversation.messages.firstIndex(where: { $0.id == generation.messageID }) else { return }
                            conversation.messages[index].error = error
                        }
                    }
                }
                finish(&state)
                return .none
            }
        }
    }

    private func generate(in id: UUID, modelID: String, state: inout State) -> Effect<Action> {
        guard let conversation = state.conversations[id: id] else { return .none }
        let turns = conversation.turns
        var reply = StoredMessage(role: .assistant, text: "", modelID: modelID)
        guard state.engine.model(modelID)?.supportsVision == true || turns.allSatisfy({ $0.images.isEmpty }) else {
            reply.error = "Choose a model that can read images to continue this chat."
            state.$conversations.withLock { $0.update(id, at: now) { $0.messages.append(reply) } }
            return .none
        }
        state.$conversations.withLock { $0.update(id, at: now) { $0.messages.append(reply) } }
        let phase: Generation.Phase = state.engine.loadedModelID == modelID ? .reading : .loadingModel
        state.$generation.withLock { $0 = Generation(conversationID: id, messageID: reply.id, phase: phase) }
        state.thinkingStarted = nil
        let systemPrompt = conversation.systemPrompt
        let thinking = state.thinkingEnabled

        return .run { send in
            try await engine.load(modelID)
            await send(.modelLoaded(modelID))
            for try await update in engine.reply(modelID, turns, systemPrompt, thinking) {
                await send(.replyUpdated(update))
            }
            await send(.replyFinished)
        } catch: { error, send in
            await send(.replyFailed(error.localizedDescription))
        }
        .cancellable(id: CancelID.reply, cancelInFlight: true)
    }

    /// Ends the reply; one that hadn't written anything yet goes.
    private func stop(_ state: inout State) -> Effect<Action> {
        if let generation = state.generation {
            state.$conversations.withLock { conversations in
                conversations[id: generation.conversationID]?.messages.removeAll {
                    $0.id == generation.messageID && $0.text.isEmpty && ($0.reasoning ?? "").isEmpty
                }
            }
        }
        finish(&state)
        return .cancel(id: CancelID.reply)
    }

    private func finish(_ state: inout State) {
        state.$generation.withLock { $0 = nil }
        state.thinkingStarted = nil
    }
}

extension IdentifiedArrayOf<Conversation> {
    /// Changes a chat and moves it to the top, as the most recent.
    fileprivate mutating func update(_ id: UUID, at date: Date, _ change: (inout Conversation) -> Void) {
        guard var conversation = self[id: id] else { return }
        change(&conversation)
        conversation.updatedAt = date
        remove(id: id)
        insert(conversation, at: 0)
    }
}
