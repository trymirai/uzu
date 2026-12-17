import ComposableArchitecture
import Foundation

@Reducer
struct Settings {
    @ObservableState
    struct State: Equatable {
        var models = Models.State()
        @SharedReader(.conversations) var conversations
        @SharedReader(.demoEngine) var demoEngine
        @Shared(.thinkingEnabled) var thinkingEnabled
    }

    enum Action {
        case models(Models.Action)
        case thinkingToggled(Bool)
        case demoEngineToggled(Bool)
        case deleteAllConfirmed
        case samplesConfirmed
        case replayLaunchTapped
        case delegate(Delegate)

        enum Delegate {
            case chatRequested
            case demoEngineChanged(Bool)
            case allChatsDeleted
            case samplesRequested
            case launchReplayRequested
        }
    }

    var body: some ReducerOf<Self> {
        Scope(state: \.models, action: \.models) { Models() }
        Reduce { state, action in
            switch action {
            case .models(.delegate(.chatRequested)):
                return .send(.delegate(.chatRequested))
            case .models:
                return .none
            case let .thinkingToggled(isOn):
                state.$thinkingEnabled.withLock { $0 = isOn }
                return .none
            case let .demoEngineToggled(isOn):
                return .send(.delegate(.demoEngineChanged(isOn)))
            case .deleteAllConfirmed:
                return .send(.delegate(.allChatsDeleted))
            case .samplesConfirmed:
                return .send(.delegate(.samplesRequested))
            case .replayLaunchTapped:
                return .send(.delegate(.launchReplayRequested))
            case .delegate:
                return .none
            }
        }
    }
}
