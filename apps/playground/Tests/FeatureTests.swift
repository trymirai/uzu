import ComposableArchitecture
import Foundation
import XCTest

@testable import Mirai

@MainActor
final class FeatureTests: XCTestCase {
    private let model = CatalogModel(
        id: "m", name: "M 1B", family: "M", vendor: "V", quantization: nil, sizeBytes: 1,
        supportsThinking: false, canDisableThinking: false)

    private func installModel() {
        @Shared(.engine) var engine
        $engine.withLock {
            $0.models = [model]
            $0.downloads = [model.id: DownloadInfo(phase: .downloaded, downloadedBytes: 1, totalBytes: 1)]
        }
        @Shared(.selectedModelID) var selectedModelID
        $selectedModelID.withLock { $0 = model.id }
    }

    func testSendStreamsTheReplyIntoANewChat() async {
        installModel()
        let store = TestStore(initialState: Chat.State()) { Chat() } withDependencies: {
            $0.date.now = Date(timeIntervalSince1970: 0)
            $0.engine.load = { _ in }
            $0.engine.reply = { _, _, _, _ in
                AsyncThrowingStream {
                    $0.yield(ReplyUpdate(text: "Hi"))
                    $0.finish()
                }
            }
        }
        store.exhaustivity = .off

        await store.send(.sendTapped(text: "Hello", attachments: []))
        await store.receive(\.modelLoaded)
        await store.receive(\.replyUpdated)
        await store.receive(\.replyFinished)

        XCTAssertNil(store.state.generation)
        XCTAssertEqual(store.state.engine.loadedModelID, model.id)
        XCTAssertEqual(store.state.current?.title, "Hello")
        XCTAssertEqual(store.state.current?.messages.map(\.text), ["Hello", "Hi"])
    }

    func testStopDropsAReplyThatWroteNothing() async {
        installModel()
        let store = TestStore(initialState: Chat.State()) { Chat() } withDependencies: {
            $0.date.now = Date(timeIntervalSince1970: 0)
            $0.engine.load = { _ in }
            $0.engine.reply = { _, _, _, _ in AsyncThrowingStream { _ in } }
        }
        store.exhaustivity = .off

        await store.send(.sendTapped(text: "Hello", attachments: []))
        await store.receive(\.modelLoaded)
        await store.send(.stopTapped)

        XCTAssertNil(store.state.generation)
        XCTAssertEqual(store.state.current?.messages.map(\.text), ["Hello"])
    }

    func testEngineUpdatePicksAnInstalledModel() async {
        let store = TestStore(initialState: AppFeature.State()) { AppFeature() }
        store.exhaustivity = .off

        await store.send(.engineUpdated(EngineSnapshot(
            models: [model],
            downloads: [model.id: DownloadInfo(phase: .downloaded, downloadedBytes: 1, totalBytes: 1)])))

        XCTAssertTrue(store.state.engine.isReady)
        XCTAssertEqual(store.state.selectedModelID, model.id)
    }

    func testPickingAModelOpensANewChat() async {
        installModel()
        @Shared(.selectedModelID) var selectedModelID
        $selectedModelID.withLock { $0 = nil }
        let store = TestStore(initialState: Models.State()) { Models() } withDependencies: {
            $0.continuousClock = ImmediateClock()
        }
        store.exhaustivity = .off

        await store.send(.modelTapped(model.id))
        await store.receive(\.delegate.chatRequested)

        XCTAssertEqual(store.state.selectedModelID, model.id)
    }
}
