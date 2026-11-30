import Foundation
import Observation

@Observable
final class ChatStore {
    struct Chat: Identifiable, Codable {
        let id: UUID
        let modelIdentifier: String
        var messages: [Message]
        var updated: Date
    }

    private(set) var chats: [Chat] = []
    private let runLog: RunLog
    private let fileURL = URL.documentsDirectory.appending(path: "chats.json")

    init(runLog: RunLog) {
        self.runLog = runLog
        do {
            chats = try JSONDecoder().decode([Chat].self, from: Data(contentsOf: fileURL))
        } catch CocoaError.fileReadNoSuchFile {
        } catch {
            runLog.record("chats_load_error", error.localizedDescription)
            do {
                try FileManager.default.moveItem(
                    at: fileURL, to: fileURL.appendingPathExtension("unreadable"))
            } catch {
                runLog.record("chats_backup_error", error.localizedDescription)
            }
        }
    }

    func chat(_ id: UUID) -> Chat? {
        chats.first { $0.id == id }
    }

    func save(_ chat: Chat) {
        chats.removeAll { $0.id == chat.id }
        chats.insert(chat, at: 0)
        write()
    }

    func delete(at offsets: IndexSet) {
        chats.remove(atOffsets: offsets)
        write()
    }

    private func write() {
        do {
            try JSONEncoder().encode(chats).write(to: fileURL, options: .atomic)
        } catch {
            runLog.record("chats_save_error", error.localizedDescription)
        }
    }
}
