import Foundation
import Observation

struct StoredMessage: Codable, Identifiable, Hashable {
    enum Role: String, Codable { case user, assistant }

    var id = UUID()
    var role: Role
    var text: String
    var reasoning: String?
    var thinkingSeconds: Double?
    var stats: ReplyStats?
    var error: String?
    var modelID: String?
    var attachments: [Attachment]?
}

struct Attachment: Codable, Identifiable, Hashable {
    var id = UUID()
    var name: String
    var text: String?
    var image: Data?
}

struct Conversation: Codable, Identifiable, Hashable {
    var id = UUID()
    var title: String
    var messages: [StoredMessage] = []
    var updatedAt = Date.now
    /// Instructions the model follows for this chat.
    var systemPrompt: String?

    /// The whole chat as Markdown, for sharing.
    var markdown: String {
        var lines = ["# \(title)", ""]
        if let systemPrompt { lines += ["> System prompt: \(systemPrompt)", ""] }
        for message in messages where message.error == nil {
            lines.append(message.role == .user ? "**You**" : "**uzu**")
            lines.append("")
            for attachment in message.attachments ?? [] { lines.append("📎 \(attachment.name)") }
            lines += [message.text, ""]
        }
        return lines.joined(separator: "\n")
    }
}

/// Every chat on the device, the open one, and the reply being generated (one at a time).
@MainActor
@Observable
final class ChatStore {
    enum Phase: Equatable {
        case idle
        case loadingModel
        case reading
        case thinking
        case writing
    }

    private(set) var conversations: [Conversation] = []
    var currentID: UUID?
    private(set) var phase: Phase = .idle
    private(set) var generatingMessageID: UUID?
    /// Bumps on every send, for haptics and scrolling.
    private(set) var sendCount = 0
    /// The system prompt for the next new chat, set before its first message.
    var pendingSystemPrompt: String?

    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private let fileURL: URL

    init() {
        let folder = URL.applicationSupportDirectory.appending(path: "Chats", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        fileURL = folder.appending(path: "chats.json")
        if let data = try? Data(contentsOf: fileURL),
            let saved = try? JSONDecoder().decode([Conversation].self, from: data)
        {
            conversations = saved.sorted { $0.updatedAt > $1.updatedAt }
        }
    }

    var current: Conversation? {
        conversations.first { $0.id == currentID }
    }

    var isGenerating: Bool { phase != .idle }

    // MARK: - Navigation

    func newChat() {
        currentID = nil
        pendingSystemPrompt = nil
    }

    /// Replaces every chat with the sample history (Settings, for demos and recordings).
    func loadSamples() {
        stop()
        conversations = SampleChats.make()
        currentID = nil
        pendingSystemPrompt = nil
        save()
    }

    func rename(_ id: UUID, to title: String) {
        let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty else { return }
        update(id, touch: false) { $0.title = title }
        save()
    }

    /// The open chat's system prompt, or the next new chat's.
    var systemPrompt: String? {
        current.map(\.systemPrompt) ?? pendingSystemPrompt
    }

    func setSystemPrompt(_ prompt: String) {
        let prompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let value = prompt.isEmpty ? nil : prompt
        if let id = current?.id {
            update(id, touch: false) { $0.systemPrompt = value }
            save()
        } else {
            pendingSystemPrompt = value
        }
    }

    func open(_ id: UUID) {
        currentID = id
    }

    func deleteAll() {
        stop()
        conversations = []
        currentID = nil
        save()
    }

    func delete(_ id: UUID) {
        if generatingConversationID == id { stop() }
        conversations.removeAll { $0.id == id }
        if currentID == id { currentID = nil }
        save()
    }

    // MARK: - Replies

    func send(_ text: String, attachments: [Attachment] = [], models: ModelStore) {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty || !attachments.isEmpty, !isGenerating, let modelID = models.selectedModelID else { return }

        let id: UUID
        if let currentID, conversations.contains(where: { $0.id == currentID }) {
            id = currentID
        } else {
            let conversation = Conversation(
                title: Self.title(for: text.isEmpty ? attachments[0].name : text),
                systemPrompt: pendingSystemPrompt)
            pendingSystemPrompt = nil
            conversations.insert(conversation, at: 0)
            id = conversation.id
            currentID = id
        }
        update(id) {
            $0.messages.append(StoredMessage(role: .user, text: text, attachments: attachments.isEmpty ? nil : attachments))
        }
        sendCount += 1
        generate(in: id, modelID: modelID, models: models)
    }

    /// Runs the last answer again, with the model now selected.
    /// Writes the answer again, with another model when `modelID` is given; that model becomes the
    /// selected one, so the chat carries on with it.
    func retry(_ messageID: UUID, with modelID: String? = nil, models: ModelStore) {
        if let modelID { models.selectedModelID = modelID }
        guard !isGenerating, let id = currentID, let modelID = models.selectedModelID else { return }
        update(id) { conversation in
            guard let index = conversation.messages.firstIndex(where: { $0.id == messageID }) else { return }
            conversation.messages.removeSubrange(index...)
        }
        generate(in: id, modelID: modelID, models: models)
    }

    func stop() {
        task?.cancel()
        task = nil
        if let id = generatingConversationID, let messageID = generatingMessageID {
            update(id) { conversation in
                guard let index = conversation.messages.firstIndex(where: { $0.id == messageID }) else { return }
                let message = conversation.messages[index]
                if message.text.isEmpty && (message.reasoning ?? "").isEmpty {
                    conversation.messages.remove(at: index)
                }
            }
        }
        finish()
    }

    @ObservationIgnored private var generatingConversationID: UUID?

    private func generate(in id: UUID, modelID: String, models: ModelStore) {
        let reply = StoredMessage(role: .assistant, text: "", modelID: modelID)
        let conversation = conversations.first { $0.id == id }
        let turns = (conversation?.messages ?? []).compactMap { message -> ChatTurn? in
            guard message.error == nil else { return nil }
            let images = (message.attachments ?? []).compactMap(\.image)
            return ChatTurn(
                role: message.role == .user ? .user : .assistant,
                text: Self.modelText(for: message), images: images)
        }
        guard
            models.models.first(where: { $0.id == modelID })?.supportsVision == true
                || turns.allSatisfy({ $0.images.isEmpty })
        else {
            var unsupported = reply
            unsupported.error = "Choose a model that can read images to continue this chat."
            update(id) { $0.messages.append(unsupported) }
            save()
            return
        }
        let systemPrompt = conversation?.systemPrompt
        update(id) { $0.messages.append(reply) }
        generatingConversationID = id
        generatingMessageID = reply.id
        phase = models.loadedModelID == modelID ? .reading : .loadingModel
        let thinking = models.thinkingEnabled

        task = Task { [weak self] in
            guard let self else { return }
            do {
                let session = try await models.session(for: modelID)
                try Task.checkCancellation()
                self.phase = .reading
                var thinkingStarted: Date?
                for try await update in session.reply(to: turns, systemPrompt: systemPrompt, thinking: thinking) {
                    try Task.checkCancellation()
                    let reasoning = update.reasoning?.trimmingCharacters(in: .whitespacesAndNewlines)
                    let text = update.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if text.isEmpty, let reasoning, !reasoning.isEmpty {
                        if thinkingStarted == nil { thinkingStarted = .now }
                        self.phase = .thinking
                    } else if !text.isEmpty {
                        self.phase = .writing
                    }
                    self.update(id) { conversation in
                        guard let index = conversation.messages.firstIndex(where: { $0.id == reply.id }) else { return }
                        var message = conversation.messages[index]
                        message.reasoning = (reasoning?.isEmpty ?? true) ? nil : reasoning
                        message.text = text
                        if !text.isEmpty, message.thinkingSeconds == nil, let thinkingStarted {
                            message.thinkingSeconds = Date.now.timeIntervalSince(thinkingStarted)
                        }
                        if let stats = update.stats { message.stats = stats }
                        conversation.messages[index] = message
                    }
                }
                self.finish()
            } catch is CancellationError {
                // stop() already tidied up.
            } catch {
                self.update(id) { conversation in
                    guard let index = conversation.messages.firstIndex(where: { $0.id == reply.id }) else { return }
                    conversation.messages[index].error = error.localizedDescription
                }
                self.finish()
            }
        }
    }

    private func finish() {
        phase = .idle
        generatingMessageID = nil
        generatingConversationID = nil
        task = nil
        save()
    }

    // MARK: - Storage

    /// What the model reads for a message: attached files first, each fenced and named, then the text.
    private static func modelText(for message: StoredMessage) -> String {
        let files = (message.attachments ?? []).compactMap { attachment in
            attachment.text.map { "\(attachment.name):\n```\n\($0)\n```" }
        }
        return (files + [message.text]).filter { !$0.isEmpty }.joined(separator: "\n\n")
    }

    private func update(_ id: UUID, touch: Bool = true, _ change: (inout Conversation) -> Void) {
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        change(&conversations[index])
        guard touch else { return }
        conversations[index].updatedAt = .now
        if index != 0 {
            let moved = conversations.remove(at: index)
            conversations.insert(moved, at: 0)
        }
    }

    private func save() {
        let snapshot = conversations
        let url = fileURL
        Task.detached(priority: .utility) {
            guard let data = try? JSONEncoder().encode(snapshot) else { return }
            try? data.write(to: url, options: [.atomic, .completeFileProtection])
        }
    }

    /// The first line of the first message. Views truncate it to the room they have; the cap only
    /// keeps a pasted wall of text out of the store.
    private static func title(for text: String) -> String {
        let line = text.split(whereSeparator: \.isNewline).first.map(String.init) ?? text
        guard line.count > 120 else { return line }
        let cut = line.prefix(120)
        let atWord = cut.lastIndex(of: " ").map { cut[..<$0] } ?? cut
        return atWord.trimmingCharacters(in: .whitespaces) + "…"
    }
}
