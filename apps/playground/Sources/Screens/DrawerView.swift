import SwiftUI

/// The chat list. On top, the cat with search (its own sheet) and Models on glass; in the middle, chats only;
/// at the bottom, settings and About us on the left and New chat, the primary action, on the right.
struct DrawerView: View {
    let onSelect: (UUID) -> Void
    let onNewChat: () -> Void
    let onModels: () -> Void
    let onSettings: () -> Void
    let onAbout: () -> Void
    /// Only animates the cat while the sidebar can be seen.
    var isVisible = true

    @Environment(ChatStore.self) private var chats
    @Environment(ModelStore.self) private var models
    @Environment(\.hasVerticalBar) private var hasVerticalBar
    @State private var searching = false
    @State private var pendingDelete: Conversation?

    var body: some View {
        List {
            // A plain row rather than a section header, so it shares the chat titles' inset exactly.
            Text("Chats")
                .font(.footnote.weight(.medium))
                .foregroundStyle(Color.textMuted)
                .padding(.horizontal, 12)
                .frame(maxWidth: .infinity, minHeight: 32, alignment: .bottomLeading)
                .padding(.bottom, 4)
                .listRowBackground(Color.clear)
                .listRowSeparator(.hidden)
                .listRowInsets(EdgeInsets())
                .accessibilityAddTraits(.isHeader)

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
        // The bars float over the list, as in the chat: chats scroll under them and soften
        // away at the edges instead of being cut off by a solid band.
        .safeAreaBar(edge: .top, spacing: 0) {
            // Lines up with the chat's menu button: 44 pt, flush with the safe area.
            topBar
                .padding(.horizontal, 16)
                .padding(.bottom, 12)
        }
        .safeAreaBar(edge: .bottom, spacing: 0) { bottomBar }
        .scrollEdgeEffectStyle(.soft, for: [.top, .bottom])
        .background(Color.sidebar.ignoresSafeArea())
        // Search is a page of its own, so the keyboard never squeezes the drawer.
        .sheet(isPresented: $searching) {
            ChatSearchSheet(onSelect: onSelect)
        }
        .confirmationDialog(
            "Delete this chat?",
            isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
            titleVisibility: .visible,
            presenting: pendingDelete
        ) { conversation in
            Button("Delete Chat", role: .destructive) {
                withAnimation(Motion.settle) { chats.delete(conversation.id) }
            }
        } message: { conversation in
            Text("“\(conversation.title)” will be removed from this iPhone.")
        }
    }

    // MARK: - Top

    private var topBar: some View {
        HStack(spacing: 8) {
            UzuCat(mood: .idle, size: 36, animated: isVisible)
                .accessibilityHidden(true)
            Spacer()
            Button { searching = true } label: {
                GlassLabel(icon: .search)
            }
            .buttonStyle(.pressable)
            .accessibilityLabel("Search chats")
            Button(action: onModels) {
                GlassLabel(title: "Explore models")
            }
            .buttonStyle(.pressable)
        }
    }

    // MARK: - Chats

    private func chatRow(_ conversation: Conversation) -> some View {
        let selected = conversation.id == chats.currentID
        return Button {
            onSelect(conversation.id)
        } label: {
            HStack(spacing: 8) {
                Text(conversation.title)
                    .lineLimit(1)
                    .foregroundStyle(Color.textPrimary)
                Spacer(minLength: 0)
                if chats.isGenerating && selected {
                    UzuCat(mood: UzuCat.Mood(chats.phase), size: 18)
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

    // MARK: - Bottom

    private var bottomBar: some View {
        HStack(spacing: 8) {
            Button(action: onSettings) { GlassLabel(icon: .settings) }
                .buttonStyle(.pressable)
                .accessibilityLabel("Settings")
            Button(action: onAbout) { GlassLabel(title: "About") }
                .buttonStyle(.pressable)
            Spacer(minLength: 0)
            Button(action: onNewChat) { PrimaryGlassLabel(title: "New chat") }
                .buttonStyle(.pressable)
        }
        .padding(.horizontal, 16)
        // Level with the chat's composer, which sits lower on the Duo.
        .padding(.bottom, hasVerticalBar ? -6 : 8)
    }
}
