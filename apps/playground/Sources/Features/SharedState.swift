import ComposableArchitecture
import Foundation

/// The app's view of the engine: the catalog, downloads, and which model is in memory.
struct EngineState: Equatable, Sendable {
    var models: [CatalogModel] = []
    var downloads: [String: DownloadInfo] = [:]
    var isReady = false
    var isDemo = false
    var loadedModelID: String?

    var installedModels: [CatalogModel] {
        models.filter { downloads[$0.id]?.phase == .downloaded }
    }

    func model(_ id: String?) -> CatalogModel? {
        models.first { $0.id == id }
    }

    /// Families in catalog order, each with its models.
    var families: [(name: String, vendor: String, models: [CatalogModel])] {
        var order: [String] = []
        var grouped: [String: [CatalogModel]] = [:]
        for model in models {
            if grouped[model.family] == nil { order.append(model.family) }
            grouped[model.family, default: []].append(model)
        }
        return order.map { ($0, grouped[$0]!.first!.vendor, grouped[$0]!) }
    }
}

/// The reply being written; one at a time across all chats.
struct Generation: Equatable, Sendable {
    enum Phase: Equatable, Sendable {
        case loadingModel
        case reading
        case thinking
        case writing
    }

    var conversationID: UUID
    var messageID: UUID
    var phase: Phase
}

extension SharedKey where Self == FileStorageKey<IdentifiedArrayOf<Conversation>>.Default {
    /// Every chat on the device, most recent first.
    static var conversations: Self {
        Self[.fileStorage(.chatsFile), default: []]
    }
}

extension SharedKey where Self == InMemoryKey<UUID?>.Default {
    /// The open chat; nil is a new chat that has no messages yet.
    static var currentChatID: Self { Self[.inMemory("currentChatID"), default: nil] }
}

extension SharedKey where Self == InMemoryKey<Generation?>.Default {
    static var generation: Self { Self[.inMemory("generation"), default: nil] }
}

extension SharedKey where Self == InMemoryKey<EngineState>.Default {
    static var engine: Self { Self[.inMemory("engine"), default: EngineState()] }
}

extension SharedKey where Self == AppStorageKey<String?>.Default {
    static var selectedModelID: Self { Self[.appStorage("selectedModelID"), default: nil] }
}

extension SharedKey where Self == AppStorageKey<Bool>.Default {
    static var thinkingEnabled: Self { Self[.appStorage("thinkingEnabled"), default: true] }
    static var demoEngine: Self { Self[.appStorage("demoEngine"), default: AppSettings.demoEngineDefault] }
}

extension URL {
    /// Chats stay unreadable while the iPhone is locked; files written in the folder take its class.
    fileprivate static let chatsFile: URL = {
        let folder = URL.applicationSupportDirectory.appending(path: "Chats", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        #if os(iOS)
            try? FileManager.default.setAttributes([.protectionKey: FileProtectionType.complete], ofItemAtPath: folder.path)
        #endif
        return folder.appending(path: "chats.json")
    }()
}
