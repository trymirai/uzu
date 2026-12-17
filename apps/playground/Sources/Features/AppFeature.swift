import ComposableArchitecture
import SwiftUI

@Reducer
struct AppFeature {
    @ObservableState
    struct State: Equatable {
        var chat = Chat.State()
        var path = StackState<Models.State>()
        @Presents var settings: Settings.State?
        var showsAbout = false
        /// Launch on the chat; the chat list is one step back.
        var compactColumn = NavigationSplitViewColumn.detail
        /// Bumps to play the launch animation again (Settings).
        var launchReplays = 0
        @Shared(.engine) var engine
        @Shared(.demoEngine) var demoEngine
        @Shared(.selectedModelID) var selectedModelID
        @Shared(.thinkingEnabled) var thinkingEnabled
        @Shared(.appStorage("demoSeeded")) var demoSeeded = false
    }

    enum Action: BindableAction {
        case binding(BindingAction<State>)
        case chat(Chat.Action)
        case path(StackActionOf<Models>)
        case settings(PresentationAction<Settings.Action>)
        case task
        case engineUpdated(EngineSnapshot)
        case modelsTapped
        case settingsTapped
        case aboutTapped
    }

    enum CancelID { case engine }

    @Dependency(\.engine) var engine

    var body: some ReducerOf<Self> {
        BindingReducer()
        Scope(state: \.chat, action: \.chat) { Chat() }
        Reduce { state, action in
            switch action {
            case .task:
                // In demo mode, once: a sample chat history to record with.
                if state.demoEngine, !state.demoSeeded {
                    state.$demoSeeded.withLock { $0 = true }
                    return .merge(.send(.chat(.samplesRequested)), start(&state))
                }
                return start(&state)

            case let .engineUpdated(snapshot):
                state.$engine.withLock {
                    $0.models = snapshot.models
                    $0.downloads = snapshot.downloads
                    $0.isReady = true
                }
                let installed = state.engine.installedModels
                if !installed.contains(where: { $0.id == state.selectedModelID }) {
                    state.$selectedModelID.withLock { $0 = installed.first?.id }
                }
                return .none

            case .chat(.chatOpened), .chat(.newChatTapped):
                state.compactColumn = .detail
                return .none

            case .modelsTapped:
                state.path.append(Models.State())
                state.compactColumn = .detail
                return .none

            case .settingsTapped:
                state.settings = Settings.State()
                return .none

            case .aboutTapped:
                state.showsAbout = true
                return .none

            case .path(.element(_, .delegate(.chatRequested))),
                .settings(.presented(.delegate(.chatRequested))):
                state.settings = nil
                state.path.removeAll()
                return .send(.chat(.newChatTapped))

            case let .settings(.presented(.delegate(.demoEngineChanged(isOn)))):
                state.$demoEngine.withLock { $0 = isOn }
                state.$engine.withLock { $0 = EngineState() }
                return .merge(.send(.chat(.stopTapped)), start(&state))

            case .settings(.presented(.delegate(.allChatsDeleted))):
                return .send(.chat(.deleteAllConfirmed))

            case .settings(.presented(.delegate(.samplesRequested))):
                return .send(.chat(.samplesRequested))

            case .settings(.presented(.delegate(.launchReplayRequested))):
                state.settings = nil
                state.launchReplays += 1
                state.path.removeAll()
                state.compactColumn = .detail
                return .none

            case .binding, .chat, .path, .settings:
                return .none
            }
        }
        .forEach(\.path, action: \.path) { Models() }
        .ifLet(\.$settings, action: \.settings) { Settings() }
    }

    /// Starts the engine the settings ask for; the demo opens on its thinking model, thinking on,
    /// whatever was picked last time, so every answer shows its "Thought for".
    private func start(_ state: inout State) -> Effect<Action> {
        let demo = state.demoEngine
        state.$engine.withLock { $0.isDemo = demo }
        if demo {
            state.$selectedModelID.withLock { $0 = DemoBackend.defaultModelID }
            state.$thinkingEnabled.withLock { $0 = true }
        }
        return .run { send in
            for await snapshot in await engine.start(demo) {
                await send(.engineUpdated(snapshot))
            }
        }
        .cancellable(id: CancelID.engine, cancelInFlight: true)
    }
}

