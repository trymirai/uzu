import ComposableArchitecture
import Foundation

/// The catalog: downloads, deleting, and picking the model to chat with.
@Reducer
struct Models {
    @ObservableState
    struct State: Equatable {
        @Shared(.engine) var engine
        @Shared(.selectedModelID) var selectedModelID
    }

    enum Action {
        case getTapped(String)
        case pauseTapped(String)
        case deleteConfirmed(String)
        case modelTapped(String)
        case delegate(Delegate)

        @CasePathable
        enum Delegate {
            case chatRequested
        }
    }

    @Dependency(\.engine) var engine
    @Dependency(\.continuousClock) var clock

    var body: some ReducerOf<Self> {
        Reduce { state, action in
            switch action {
            case let .getTapped(id):
                return .run { _ in await engine.download(id) }

            case let .pauseTapped(id):
                return .run { _ in await engine.pause(id) }

            case let .deleteConfirmed(id):
                if state.engine.loadedModelID == id { state.$engine.withLock { $0.loadedModelID = nil } }
                return .run { _ in await engine.delete(id) }

            case let .modelTapped(id):
                guard state.engine.downloads[id]?.phase == .downloaded else { return .none }
                state.$selectedModelID.withLock { $0 = id }
                // Picking a model means chatting with it: the check shows, then a chat opens.
                return .run { send in
                    try await clock.sleep(for: .milliseconds(200))
                    await send(.delegate(.chatRequested))
                }

            case .delegate:
                return .none
            }
        }
    }
}
