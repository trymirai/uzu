import SwiftUI

struct SidebarView: View {
    @Bindable var store: UzuStore
    @State private var renamingChat: FfiConversationSummary?
    @State private var renameDraft = ""

    var body: some View {
        let palette = store.palette
        VStack(spacing: 0) {
            List(selection: Binding(
                get: { store.route },
                set: { next in
                    if let next {
                        if case let .chat(id) = next {
                            Task { await store.selectChat(id) }
                        } else if next == .newChat {
                            Task { await store.openNewChat() }
                        } else {
                            store.route = next
                        }
                    }
                }
            )) {
                Section {
                    sidebarRow(title: "Models", icon: .models, route: .models, palette: palette)
                    sidebarRow(title: "Chats", icon: .chats, route: .chatsList, palette: palette)
                    sidebarRow(title: "Settings", icon: .settings, route: .settings, palette: palette)
                    sidebarRow(title: "New chat", icon: .newChat, route: .newChat, palette: palette)
                }

                if !store.conversations.isEmpty {
                    Section("Recents") {
                        ForEach(store.conversations.prefix(15), id: \.id) { chat in
                            Label {
                                Text(chat.title)
                                    .lineLimit(1)
                                    .foregroundStyle(palette.textPrimary.swiftUIColor)
                            } icon: {
                                EmptyView()
                            }
                            .tag(ActiveRoute.chat(chat.id))
                            .contextMenu {
                                Button("Rename") {
                                    renamingChat = chat
                                    renameDraft = chat.title
                                }
                                Button("Delete", role: .destructive) {
                                    Task { await store.deleteConversation(chat.id) }
                                }
                            }
                        }
                    }
                }
            }
            .listStyle(.sidebar)
            .scrollContentBackground(.hidden)
            .background(palette.sidebarBackground.swiftUIColor)

            if let footer = store.footer, footer.visible {
                HStack(spacing: 8) {
                    Circle()
                        .fill(footerColor(footer.status, palette: palette))
                        .frame(width: 8, height: 8)
                    Text(footer.shortLabel)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(palette.textSecondary.swiftUIColor)
                        .lineLimit(1)
                    Spacer()
                    if footer.canEject {
                        Button {
                            Task { await store.ejectModel() }
                        } label: {
                            AppIconView(icon: .eject, size: 13, color: palette.textSecondary.swiftUIColor)
                        }
                        .buttonStyle(.plain)
                        .help("Eject model from memory")
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
                .background(palette.sidebarBackground.swiftUIColor)
                .overlay(alignment: .top) {
                    Divider()
                }
            }
        }
        .background(palette.sidebarBackground.swiftUIColor)
        .alert("Rename Chat", isPresented: Binding(
            get: { renamingChat != nil },
            set: { if !$0 { renamingChat = nil } }
        )) {
            TextField("Title", text: $renameDraft)
            Button("Save") {
                if let chat = renamingChat {
                    let next = renameDraft.trimmingCharacters(in: .whitespacesAndNewlines)
                    renamingChat = nil
                    if !next.isEmpty {
                        Task { await store.renameConversation(chat.id, title: next) }
                    }
                }
            }
            Button("Cancel", role: .cancel) { renamingChat = nil }
        }
    }

    private func sidebarRow(title: String, icon: FfiIconId, route: ActiveRoute, palette: FfiThemePalette) -> some View {
        HStack(spacing: 10) {
            AppIconView(icon: icon, size: 16, color: palette.textPrimary.swiftUIColor)
            Text(title)
                .font(.subheadline.weight(.medium))
                .foregroundStyle(palette.textPrimary.swiftUIColor)
        }
        .tag(route)
    }

    private func footerColor(_ status: String, palette: FfiThemePalette) -> Color {
        switch status {
        case "ready": palette.success.swiftUIColor
        case "loading": palette.amber.swiftUIColor
        case "ejecting": palette.danger.swiftUIColor
        default: palette.textMuted.swiftUIColor
        }
    }
}
