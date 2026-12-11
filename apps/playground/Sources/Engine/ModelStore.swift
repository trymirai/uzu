import Foundation
import Observation

/// The app's view of the engine: the catalog, downloads, the chosen model and the one loaded session.
@MainActor
@Observable
final class ModelStore {
    private(set) var models: [CatalogModel] = []
    private(set) var downloads: [String: DownloadInfo] = [:]
    private(set) var isReady = false
    let isDemo: Bool

    var selectedModelID: String? {
        didSet { UserDefaults.standard.set(selectedModelID, forKey: Keys.selectedModel) }
    }

    var thinkingEnabled: Bool {
        didSet { UserDefaults.standard.set(thinkingEnabled, forKey: Keys.thinking) }
    }

    /// The model whose weights are in memory right now, if any.
    private(set) var loadedModelID: String?

    @ObservationIgnored private let backend: any EngineBackend
    @ObservationIgnored private var loadedSession: (any ChatBackendSession)?
    @ObservationIgnored private var loadingTask: Task<any ChatBackendSession, Error>?
    @ObservationIgnored private var loadingModelID: String?

    init(demo: Bool) {
        isDemo = demo
        backend = demo ? DemoBackend() : UzuBackend()
        // The demo opens on its thinking model, thinking on, every launch, whatever was picked last
        // time: every answer shows its "Thought for".
        selectedModelID = demo ? DemoBackend.defaultModelID : UserDefaults.standard.string(forKey: Keys.selectedModel)
        thinkingEnabled = demo ? true : UserDefaults.standard.object(forKey: Keys.thinking) as? Bool ?? true
        Task { [backend] in
            await backend.start { snapshot in
                Task { @MainActor [weak self] in self?.apply(snapshot) }
            }
        }
    }

    private func apply(_ snapshot: EngineSnapshot) {
        models = snapshot.models
        downloads = snapshot.downloads
        isReady = true
        if selectedModelID == nil || !installedModels.contains(where: { $0.id == selectedModelID }) {
            selectedModelID = installedModels.first?.id
        }
    }

    // MARK: - Queries

    var installedModels: [CatalogModel] {
        models.filter { downloads[$0.id]?.phase == .downloaded }
    }

    var selectedModel: CatalogModel? {
        models.first { $0.id == selectedModelID }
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

    // MARK: - Downloads

    func download(_ id: String) {
        Task { await backend.download(id) }
    }

    func pause(_ id: String) {
        Task { await backend.pause(id) }
    }

    func delete(_ id: String) {
        if loadedModelID == id { eject() }
        Task { await backend.delete(id) }
    }

    // MARK: - Sessions

    /// The session for `id`, loading its weights first if another model (or none) is in memory.
    func session(for id: String) async throws -> any ChatBackendSession {
        if loadedModelID == id, let loadedSession { return loadedSession }
        if loadingModelID == id, let loadingTask { return try await loadingTask.value }

        eject()
        loadingModelID = id
        let task = Task { [backend] in try await backend.loadSession(for: id) }
        loadingTask = task
        defer {
            if loadingModelID == id {
                loadingModelID = nil
                loadingTask = nil
            }
        }
        let session = try await task.value
        loadedSession = session
        loadedModelID = id
        return session
    }

    func eject() {
        loadingTask?.cancel()
        loadingTask = nil
        loadingModelID = nil
        loadedSession = nil
        loadedModelID = nil
    }

    private enum Keys {
        static let selectedModel = "selectedModelID"
        static let thinking = "thinkingEnabled"
    }
}
