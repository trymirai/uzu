import ComposableArchitecture
import SwiftUI

/// The chat list, laid out as Notes lays out its notes: a large title, Models, Settings and About at the top, and
/// Search and New Chat at the bottom.
struct DrawerView: View {
    let store: StoreOf<AppFeature>

    private var chats: Chat.State { store.chat }
    @State private var searching = false
    @State private var pendingDelete: Conversation?

    var body: some View {
        List {
            if chats.conversations.isEmpty {
                emptyRecent
            } else {
                ForEach(chats.conversations) { conversation in
                    chatRow(conversation)
                }
            }
        }
        .listStyle(.plain)
        .scrollContentBackground(.hidden)
        .environment(\.defaultMinListRowHeight, 32)
        .contentMargins(.horizontal, 8, for: .scrollContent)
        .navigationTitle("Chats")
        .toolbar {
            ToolbarItem(placement: .topBarLeading) {
                Menu {
                    Button { store.send(.modelsTapped, animation: Motion.settle) } label: { Label("Models", icon: .models) }
                    Button { store.send(.settingsTapped) } label: { Label("Settings", icon: .settings) }
                    Button { store.send(.aboutTapped) } label: { Label("About", icon: .info) }
                } label: {
                    Label { Text("More") } icon: { Icon(.more, size: 22) }
                }
                .menuOrder(.fixed)
            }
            ToolbarItem(placement: .bottomBar) {
                Button { searching = true } label: {
                    Label { Text("Search") } icon: { Icon(.search, size: 22) }
                }
            }
            ToolbarSpacer(.flexible, placement: .bottomBar)
            ToolbarItem(placement: .bottomBar) {
                Button { store.send(.chat(.newChatTapped), animation: Motion.settle) } label: {
                    Label { Text("New Chat") } icon: { Icon(.newChat, size: 22) }
                }
            }
            .visibilityPriority(.high)
        }
        .background(Color.sidebar.ignoresSafeArea())
        // Search is a page of its own, so the keyboard never squeezes the drawer.
        .sheet(isPresented: $searching) {
            ChatSearchSheet(onSelect: open)
        }
        .confirmationDialog(
            "Delete this chat?",
            isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
            titleVisibility: .visible,
            presenting: pendingDelete
        ) { conversation in
            Button("Delete Chat", role: .destructive) {
                store.send(.chat(.deleteConfirmed(conversation.id)), animation: Motion.settle)
            }
        } message: { conversation in
            Text("“\(conversation.title)” will be removed from this iPhone.")
        }
    }

    private func open(_ id: UUID) {
        store.send(.chat(.chatOpened(id)), animation: Motion.settle)
    }

    // MARK: - Chats

    private func chatRow(_ conversation: Conversation) -> some View {
        let selected = conversation.id == chats.currentID
        return Button {
            open(conversation.id)
        } label: {
            HStack(spacing: 8) {
                Text(conversation.title)
                    .lineLimit(1)
                    .foregroundStyle(Color.textPrimary)
                Spacer(minLength: 0)
                if let generation = chats.generation, generation.conversationID == conversation.id {
                    UzuCat(mood: UzuCat.Mood(generation.phase), size: 18)
                }
            }
            .font(.body)
            .padding(.horizontal, 12)
            .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
            .background(selected ? Color.rowSelected : .clear, in: .rect(cornerRadius: 12))
            .contentShape(.rect)
        }
        .buttonStyle(.pressable)
        .listRowBackground(Color.clear)
        .listRowSeparator(.hidden)
        .listRowInsets(EdgeInsets(top: 1, leading: 0, bottom: 1, trailing: 0))
        .swipeActions(edge: .trailing) {
            Button(role: .destructive) {
                pendingDelete = conversation
            } label: {
                Label("Delete", icon: .trash)
            }
            .tint(Color.danger)
        }
        .contextMenu {
            Button(role: .destructive) {
                pendingDelete = conversation
            } label: {
                Label { Text("Delete Chat") } icon: { Image.destructive(.trash) }
            }
        }
    }

    private var emptyRecent: some View {
        HStack(spacing: 10) {
            UzuCat(mood: .sleeping, size: 22, animated: false)
            Text("No chats yet")
                .font(.subheadline)
                .foregroundStyle(Color.textMuted)
        }
        .padding(.horizontal, 12)
        .frame(minHeight: 44)
        .listRowBackground(Color.clear)
        .listRowSeparator(.hidden)
        .listRowInsets(EdgeInsets())
    }
}
