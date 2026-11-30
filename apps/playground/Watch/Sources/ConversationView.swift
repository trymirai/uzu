import SwiftUI
import Uzu

struct ConversationView: View {
    private enum Phase: Equatable {
        case loading
        case idle
        case generating
        case failed(String)
    }

    @EnvironmentObject private var engineWrapper: EngineObservableWrapper
    @Environment(RunLog.self) private var runLog
    @Environment(KeepAwake.self) private var keepAwake
    @Environment(ChatStore.self) private var chatStore
    @State private var chat: ChatStore.Chat
    @State private var viewModel: ChatModel
    @State private var initialMessage: String?

    init(chat: ChatStore.Chat, initialMessage: String?) {
        _chat = State(initialValue: chat)
        _viewModel = State(
            initialValue: ChatModel(identifier: chat.modelIdentifier, messages: chat.messages))
        _initialMessage = State(initialValue: initialMessage)
    }

    private var model: Model? {
        engineWrapper.models.first { $0.identifier == chat.modelIdentifier }
    }

    private var isModelDownloaded: Bool {
        engineWrapper.downloadStates[chat.modelIdentifier]?.phase == .downloaded
    }

    private var phase: Phase {
        switch viewModel.viewState {
        case .loading: .loading
        case .idle: .idle
        case .generating: .generating
        case .error(let error): .failed(error.localizedDescription)
        }
    }

    private var hasFirstToken: Bool {
        viewModel.messages.last.map { $0.role == .assistant && !$0.content.isEmpty } ?? false
    }

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(spacing: 8) {
                    if viewModel.messages.isEmpty {
                        emptyState
                    }
                    ForEach(viewModel.messages) { message in
                        MessageBubble(message: message)
                    }
                    composer
                        .id("composer")
                }
            }
            .onChange(of: viewModel.messages) {
                proxy.scrollTo("composer", anchor: .bottom)
            }
        }
        .navigationTitle(model?.shortName ?? "Chat")
        .onAppear(perform: loadSession)
        .onChange(of: isModelDownloaded) {
            loadSession()
        }
        .onDisappear {
            viewModel.tearDown()
            keepAwake.set("chat", active: false)
            persist()
        }
        .onChange(of: phase) { old, new in
            phaseChanged(from: old, to: new)
        }
        .onChange(of: hasFirstToken) { _, hasFirstToken in
            if hasFirstToken {
                runLog.record("first_token")
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: 2) {
            Text("Start a private chat")
                .font(.headline)
            Text("It stays on your watch")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .multilineTextAlignment(.center)
        .padding(.vertical, 12)
    }

    @ViewBuilder
    private var composer: some View {
        if !isModelDownloaded {
            Text(
                "Download \(model?.shortName ?? chat.modelIdentifier) in Settings to continue this chat."
            )
            .font(.footnote)
            .foregroundStyle(.secondary)
        } else {
            switch phase {
            case .loading:
                Text("Loading the model…")
                    .foregroundStyle(.secondary)
            case .generating:
                Button("Stop", systemImage: "stop.fill") {
                    runLog.record("stop_requested")
                    viewModel.stopGeneration()
                }
                .buttonStyle(.glass)
            case .failed(let message):
                Text(message)
                    .font(.footnote)
                    .foregroundStyle(.red)
            case .idle:
                TextField("Message", text: $viewModel.inputText)
                    .onSubmit {
                        viewModel.sendMessage()
                    }
            }
        }
    }

    private func loadSession() {
        guard isModelDownloaded else { return }
        runLog.record("model_loading", chat.modelIdentifier)
        viewModel.loadSession(using: engineWrapper)
    }

    private func persist() {
        let messages = viewModel.messages.filter { !($0.role == .assistant && $0.content.isEmpty) }
        guard !messages.isEmpty, messages != chat.messages else { return }
        chat.messages = messages
        chat.updated = .now
        chatStore.save(chat)
    }

    private func phaseChanged(from old: Phase, to new: Phase) {
        keepAwake.set("chat", active: new == .loading || new == .generating)
        switch (old, new) {
        case (.loading, .idle):
            runLog.record("model_loaded", chat.modelIdentifier)
            if let initialMessage {
                self.initialMessage = nil
                viewModel.inputText = initialMessage
                viewModel.sendMessage()
            }
        case (_, .generating):
            runLog.record("generation_started")
            persist()
        case (.generating, _):
            if viewModel.messages.last?.content.isEmpty == true {
                viewModel.messages.removeLast()
            }
            persist()
            if case .failed(let message) = new {
                runLog.record("chat_error", message)
            } else if let stats = viewModel.messages.last?.stats {
                runLog.record(
                    "generation_ended",
                    "tokens_per_second=\(stats.tokensPerSecond) time_to_first_token=\(stats.timeToFirstToken) total_time=\(stats.totalTime)"
                )
            } else {
                runLog.record("generation_ended")
            }
        case (_, .failed(let message)):
            runLog.record("chat_error", message)
        default:
            break
        }
    }
}

private struct MessageBubble: View {
    let message: Message

    var body: some View {
        switch message.role {
        case .user:
            Text(message.content)
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .glassEffect(.regular.tint(.blue), in: .rect(cornerRadius: 18))
                .frame(maxWidth: .infinity, alignment: .trailing)
                .padding(.leading, 20)
        case .assistant:
            VStack(alignment: .leading, spacing: 4) {
                Group {
                    if !message.content.isEmpty {
                        Text(message.content)
                    } else if message.reasoning?.isEmpty == false {
                        Text("Thinking…")
                            .foregroundStyle(.secondary)
                    } else {
                        Text("Reading your message…")
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .glassEffect(.regular, in: .rect(cornerRadius: 18))
                if let stats = message.stats {
                    Text(
                        "\(stats.tokensPerSecond.formatted(.number.precision(.fractionLength(1)))) tok/s · \(stats.timeToFirstToken.formatted(.number.precision(.fractionLength(1)))) s"
                    )
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .padding(.leading, 12)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.trailing, 20)
        }
    }
}
