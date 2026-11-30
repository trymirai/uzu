import SwiftUI
import Uzu

enum Route: Hashable {
    case chat(id: UUID, model: String, initialMessage: String? = nil)
    case settings
    case models
    case runLog
}

@main
struct MiraiWatchApp: App {
    @StateObject private var engineWrapper = EngineObservableWrapper(config: .create())
    @AppStorage("selectedModel") private var selectedModel: String?
    @State private var runLog: RunLog
    @State private var keepAwake: KeepAwake
    @State private var chatStore: ChatStore
    @State private var path: [Route] = []
    @State private var autorun = MiraiWatchApp.autorunArgument
    @Environment(\.scenePhase) private var scenePhase

    init() {
        let runLog = RunLog()
        _runLog = State(initialValue: runLog)
        _keepAwake = State(initialValue: KeepAwake(runLog: runLog))
        _chatStore = State(initialValue: ChatStore(runLog: runLog))
    }

    private static var autorunArgument: String? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "--autorun"),
            arguments.indices.contains(index + 1)
        else {
            return nil
        }
        return arguments[index + 1]
    }

    var body: some Scene {
        WindowGroup {
            NavigationStack(path: $path) {
                ChatsView(selectedModel: selectedModel, path: $path)
                    .navigationDestination(for: Route.self) { route in
                        switch route {
                        case .chat(let id, let model, let initialMessage):
                            ConversationView(
                                chat: chatStore.chat(id)
                                    ?? ChatStore.Chat(
                                        id: id, modelIdentifier: model, messages: [], updated: .now),
                                initialMessage: initialMessage
                            )
                        case .settings:
                            SettingsView(selectedModel: selectedModel, autorun: $autorun)
                        case .models:
                            ModelsView(selectedModel: $selectedModel)
                        case .runLog:
                            RunLogView()
                        }
                    }
            }
            .environmentObject(engineWrapper)
            .environment(runLog)
            .environment(keepAwake)
            .environment(chatStore)
            .onChange(of: scenePhase, initial: true) { _, phase in
                runLog.record("scene", "\(phase)")
            }
            .onChange(of: engineWrapper.engine != nil, initial: true) { _, ready in
                guard ready else { return }
                do {
                    let device = try Device.create()
                    runLog.record(
                        "engine_ready",
                        "os=\(device.osName ?? "unknown") memory=\(device.memoryTotal ?? 0)"
                    )
                } catch {
                    runLog.record("device_error", error.localizedDescription)
                }
            }
            .onChange(of: engineWrapper.error?.localizedDescription) { _, error in
                if let error {
                    runLog.record("engine_error", error)
                }
            }
            .onChange(of: engineWrapper.downloadStates) { old, new in
                for (identifier, state) in new
                where old[identifier].map({ $0.phase != state.phase }) ?? false {
                    runLog.record("download", "\(identifier) \(state.phase)")
                }
                keepAwake.set("download", active: new.values.contains { $0.isInProgress() })
            }
            .onChange(
                of: autorun.flatMap { engineWrapper.downloadStates[$0]?.phase }, initial: true
            ) { _, phase in
                advanceAutorun(phase)
            }
        }
    }

    private func advanceAutorun(_ phase: DownloadPhase?) {
        guard let autorun, let phase else { return }
        switch phase {
        case .downloaded:
            selectedModel = autorun
            path = [.chat(id: UUID(), model: autorun, initialMessage: "Tell me a short joke")]
            self.autorun = nil
        case .notDownloaded:
            if let model = engineWrapper.models.first(where: { $0.identifier == autorun }) {
                engineWrapper.withDownloader(of: model, "download", runLog) {
                    try await $0.resume()
                }
            }
        case .error(let message):
            runLog.record("autorun_stopped", message)
            self.autorun = nil
        case .paused, .downloading, .locked, .initializing:
            break
        }
    }
}
