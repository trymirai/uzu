import Foundation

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

extension Conversation {
    /// The first line of the first message. Views truncate it to the room they have; the cap only
    /// keeps a pasted wall of text out of the store.
    static func title(for text: String) -> String {
        let line = text.split(whereSeparator: \.isNewline).first.map(String.init) ?? text
        guard line.count > 120 else { return line }
        let cut = line.prefix(120)
        let atWord = cut.lastIndex(of: " ").map { cut[..<$0] } ?? cut
        return atWord.trimmingCharacters(in: .whitespaces) + "…"
    }

    /// What the model reads: every message without an error, attached files first, each fenced
    /// and named, then the text.
    var turns: [ChatTurn] {
        messages.compactMap { message in
            guard message.error == nil else { return nil }
            let files = (message.attachments ?? []).compactMap { attachment in
                attachment.text.map { "\(attachment.name):\n```\n\($0)\n```" }
            }
            return ChatTurn(
                role: message.role == .user ? .user : .assistant,
                text: (files + [message.text]).filter { !$0.isEmpty }.joined(separator: "\n\n"),
                images: (message.attachments ?? []).compactMap(\.image))
        }
    }
}
