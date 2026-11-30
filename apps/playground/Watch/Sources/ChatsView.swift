import SwiftUI
import Uzu

struct ChatsView: View {
    let selectedModel: String?
    @Binding var path: [Route]
    @EnvironmentObject private var engineWrapper: EngineObservableWrapper
    @Environment(ChatStore.self) private var chatStore

    var body: some View {
        List {
            ForEach(chatStore.chats) { chat in
                NavigationLink(value: Route.chat(id: chat.id, model: chat.modelIdentifier)) {
                    row(chat)
                }
            }
            .onDelete(perform: chatStore.delete)
        }
        .overlay {
            if chatStore.chats.isEmpty {
                emptyState
            }
        }
        .navigationTitle("Chats")
        .toolbar {
            ToolbarItem(placement: .topBarLeading) {
                Button(action: newChat) {
                    Image(systemName: "square.and.pencil")
                        .accessibilityLabel("New Chat")
                }
            }
            ToolbarItem(placement: .topBarTrailing) {
                NavigationLink(value: Route.settings) {
                    Image(systemName: "gearshape")
                        .accessibilityLabel("Settings")
                }
            }
        }
    }

    private var downloadedModel: String? {
        selectedModel.flatMap { engineWrapper.downloadStates[$0]?.phase == .downloaded ? $0 : nil }
    }

    private func newChat() {
        path.append(downloadedModel.map { .chat(id: UUID(), model: $0) } ?? .models)
    }

    @ViewBuilder
    private var emptyState: some View {
        if let error = engineWrapper.error {
            Text(error.localizedDescription)
                .foregroundStyle(.red)
        } else if engineWrapper.engine == nil {
            ProgressView()
        } else {
            VStack(spacing: 8) {
                VStack(spacing: 2) {
                    Text("No chats yet")
                        .font(.headline)
                    Text("Conversations stay on this watch")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                .multilineTextAlignment(.center)
                Button(downloadedModel == nil ? "Choose Model" : "New Chat", action: newChat)
                    .buttonStyle(.glassProminent)
            }
        }
    }

    private func row(_ chat: ChatStore.Chat) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .firstTextBaseline) {
                Text(chat.messages.first { $0.role == .user }?.content ?? "New Chat")
                    .font(.headline)
                    .lineLimit(1)
                Spacer()
                Text(
                    Calendar.current.isDateInToday(chat.updated)
                        ? chat.updated.formatted(date: .omitted, time: .shortened)
                        : chat.updated.formatted(.dateTime.day().month(.abbreviated))
                )
                .font(.caption2)
                .foregroundStyle(.secondary)
            }
            Text(chat.messages.last?.content ?? "")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .lineLimit(2)
        }
    }
}
