import Foundation

enum MessageRole {
    case user
    case assistant
}

struct Message: Identifiable, Equatable {
    let id = UUID()
    let role: MessageRole
    var reasoning: String?
    var content: String
    var stats: ReplyStats? = nil

    static func == (lhs: Message, rhs: Message) -> Bool {
        lhs.id == rhs.id && lhs.content == rhs.content && lhs.role == rhs.role
            && lhs.stats == rhs.stats
    }
}
