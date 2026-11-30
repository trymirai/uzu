import Foundation

enum MessageRole: String, Codable {
    case user
    case assistant
}

struct Message: Identifiable, Equatable, Codable {
    var id = UUID()
    let role: MessageRole
    var reasoning: String?
    var content: String
    var stats: ReplyStats? = nil

    private enum CodingKeys: String, CodingKey {
        case id, role, reasoning, content
    }

    static func == (lhs: Message, rhs: Message) -> Bool {
        lhs.id == rhs.id && lhs.content == rhs.content && lhs.role == rhs.role
            && lhs.stats == rhs.stats
    }
}
