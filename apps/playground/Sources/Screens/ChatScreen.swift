import SwiftUI

struct ChatScreen: View {
    let openDrawer: () -> Void
    let openModels: () -> Void

    @Environment(ChatStore.self) private var chats
    @Environment(ModelStore.self) private var models
    @Environment(SplashAnchor.self) private var splashAnchor
    /// iPhone Duo puts the bar down the trailing edge: no title row, icon-only buttons there.
    @Environment(\.hasVerticalBar) private var hasVerticalBar
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.reportContentTop) private var reportContentTop
    @State private var titleTopInset: CGFloat = 0
    /// Icon-only bar, no title row: in the Duo's vertical bar, and beside the sidebar, where the
    /// unfolded Duo puts the status bar in the same row and squeezed the title to a few letters.
    /// What Claude and ChatGPT do there too.
    private var iconChrome: Bool { hasVerticalBar || sizeClass == .regular }

    /// More room at the chat's sides on a wide screen, so it doesn't run up against the sidebar.
    private var wideMargin: CGFloat { sizeClass == .regular ? 16 : 0 }

    @State private var petting = CatPetting()
    @State private var draft = ""
    @State private var attachments: [Attachment] = []
    @FocusState private var composerFocused: Bool
    #if os(iOS)
        @Namespace private var imageNamespace
        @Environment(\.accessibilityReduceMotion) private var reduceMotion
        @State private var imageSource: ImageSource?
    #endif
    @State private var position = ScrollPosition(edge: .bottom)
    @State private var atBottom = true
    /// The reader's finger is on the list: don't pull it to the bottom under them.
    @State private var scrolling = false
    @State private var editingSystemPrompt = false
    @State private var renaming = false
    @State private var newTitle = ""
    @State private var confirmingDelete = false

    var body: some View {
        Group {
            if let conversation = chats.current, !conversation.messages.isEmpty {
                messages(conversation)
            } else {
                emptyState
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        // Where the chat starts under its bar, for the drawer to line its top row up with the bar.
        .onGeometryChange(for: CGFloat.self) { $0.frame(in: .global).minY } action: { reportContentTop($0) }
        // Under the keyboard too: its rounded top corners show what's behind them.
        .background(Color.surface.ignoresSafeArea())
        // A bar, not an inset: the chat scrolling under the composer gets the same soft, blurred
        // edge as under the title.
        .safeAreaBar(edge: .bottom, spacing: 0) {
            VStack(spacing: 10) {
                composer
                    .frame(maxWidth: 760)
                    // Floats above the composer instead of taking room in the inset: if it took
                    // room, showing it would move the end of the chat away and keep it showing.
                    .overlay(alignment: .topTrailing) {
                        if !atBottom && chats.current != nil {
                            scrollToBottomButton
                                .offset(y: -54)
                                .transition(.opacity.combined(with: .scale(scale: 0.9)))
                        }
                    }
            }
            .animation(Motion.settle, value: atBottom)
            .padding(.horizontal, 12 + wideMargin)
            // On the Duo the composer sits lower, into the home indicator's margin, as Claude and
            // ChatGPT do there; above the keyboard it keeps its gap.
            .padding(.bottom, hasVerticalBar && !composerFocused ? -6 : 8)
        }
        // Beside the Duo's vertical bar the chat draws its own title (below); the system's sat at
        // the screen's edge and cut off early. Beside the sidebar it would sit centred in the
        // cramped row, so there's none.
        .navigationTitle(iconChrome ? "" : chats.current?.title ?? "")
        .safeAreaBar(edge: .top, spacing: 0) {
            if hasVerticalBar, let conversation = chats.current, !conversation.messages.isEmpty {
                verticalBarTitle(conversation.title)
            }
        }
        // The safe area above the title, so it can stand where the system's title stood,
        // measured from the screen's top: the unfolded Duo insets its corners, the folded one doesn't.
        .onGeometryChange(for: CGFloat.self) { $0.safeAreaInsets.top } action: { titleTopInset = $0 }
        #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            .toolbarVisibility(imageSource == nil ? .automatic : .hidden, for: .navigationBar)
            .overlay {
                if let imageSource {
                    ChatImagePicker(source: imageSource, namespace: imageNamespace) { attachment in
                        withAnimation(reduceMotion ? .easeOut(duration: 0.15) : Motion.settle) {
                            if let attachment { attachments.append(attachment) }
                            self.imageSource = nil
                        }
                    }
                    .transition(.opacity)
                    .zIndex(1)
                }
            }
        #endif
        .toolbar {
            ToolbarItem(placement: .navigation) {
                // Drawn at 22 pt, the size of the drawer's search glyph; the toolbar would draw 24.
                Button(action: openDrawer) {
                    Label { Text("Chats") } icon: { Icon(.menu, size: 22) }
                }

            }
            if iconChrome {
                // A title can't stand on its side: the chat's menu becomes an icon in the bar.
                ToolbarItem(placement: .primaryAction) {
                    Menu {
                        chatMenuContent
                    } label: {
                        Label { Text("Chat Options") } icon: { Icon(.more, size: 22) }
                    }
                    .menuOrder(.fixed)
                }
            } else {
                ToolbarItem(placement: .principal) {
                    chatMenu
                }
                // Plain title text, no glass behind it; it still opens the menu.
                .sharedBackgroundVisibility(.hidden)
            }
            ToolbarItem(placement: .primaryAction) {
                Button {
                    chats.newChat()
                    draft = ""
                } label: {
                    Label { Text("New Chat") } icon: { Icon(.newChat, size: 22) }
                }
                .disabled(chats.current == nil)
            }
        }
        .sheet(isPresented: $editingSystemPrompt) {
            SystemPromptSheet(prompt: chats.systemPrompt ?? "", onSave: chats.setSystemPrompt)
        }
        .alert("Rename Chat", isPresented: $renaming) {
            TextField("Name", text: $newTitle)
            Button("Cancel", role: .cancel) {}
            Button("Rename") {
                if let id = chats.current?.id { chats.rename(id, to: newTitle) }
            }
        }
        .confirmationDialog("Delete this chat?", isPresented: $confirmingDelete, titleVisibility: .visible) {
            Button("Delete Chat", role: .destructive) {
                if let id = chats.current?.id {
                    withAnimation(Motion.settle) { chats.delete(id) }
                }
            }
        } message: {
            Text("“\(chats.current?.title ?? "")” will be removed from this iPhone.")
        }
        .sensoryFeedback(.impact(weight: .light), trigger: chats.sendCount)
        .onChange(of: chats.currentID) {
            atBottom = true
        }
    }

    // MARK: - Chat menu

    /// The chat's name on glass; it opens everything about this chat.
    private var chatMenu: some View {
        let conversation = chats.current
        return Menu {
            chatMenuContent
        } label: {
            Text(conversation?.title ?? "New chat")
                .font(.subheadline.weight(.semibold))
                .lineLimit(1)
                .foregroundStyle(Color.textPrimary)
                .frame(maxWidth: 200)
                .padding(.horizontal, 12)
                .frame(minHeight: 44)
                .contentShape(.rect)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuOrder(.fixed)
        .accessibilityLabel(conversation?.title ?? "New chat")
        .accessibilityHint("Model, system prompt and chat options")
    }

    /// The chat's name beside the Duo's vertical bar: on the message column's leading edge and as
    /// wide as the column, level with the bar's first button row.
    private func verticalBarTitle(_ title: String) -> some View {
        Text(title)
            .font(.headline)
            .foregroundStyle(Color.textPrimary)
            .lineLimit(1)
            .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
            .padding(.horizontal, 20 + wideMargin)
            .frame(maxWidth: 760)
            .frame(maxWidth: .infinity)
            .padding(.top, max(26 - titleTopInset, 0))
            .padding(.bottom, 12)
            .accessibilityAddTraits(.isHeader)
    }

    @ViewBuilder private var chatMenuContent: some View {
        @Bindable var models = models
        let conversation = chats.current
        Section {
            Picker(selection: $models.selectedModelID) {
                ForEach(models.installedModels) { model in
                    Text(model.name).tag(Optional(model.id))
                }
            } label: {
                Text("Model")
                Text(models.selectedModel?.name ?? "None")
                Image(AppIcon.models.name)
            }
            .pickerStyle(.menu)
            .disabled(chats.isGenerating || models.installedModels.isEmpty)

            Button { editingSystemPrompt = true } label: {
                Text("System Prompt")
                Text(chats.systemPrompt ?? "None")
                Image(AppIcon.systemPrompt.name)
            }
        }
        if let conversation {
            Section {
                ShareLink(item: conversation.markdown, subject: Text(conversation.title)) {
                    Label("Export Chat", icon: .export)
                }
                Button {
                    newTitle = conversation.title
                    renaming = true
                } label: {
                    Label("Rename", icon: .rename)
                }
            }
            Section {
                Button(role: .destructive) { confirmingDelete = true } label: {
                    Label { Text("Delete Chat") } icon: { Image.destructive(.trash) }
                }
                .disabled(chats.isGenerating)
            }
        }
    }

    private var composer: some View {
        #if os(iOS)
            Composer(
                draft: $draft, attachments: $attachments, focused: $composerFocused,
                onSend: send, onStop: chats.stop, onManageModels: openModels,
                onPickImage: { source in
                    composerFocused = false
                    withAnimation(Motion.settle) { imageSource = source }
                }, imageNamespace: imageNamespace)
        #else
            Composer(
                draft: $draft, attachments: $attachments, focused: $composerFocused,
                onSend: send, onStop: chats.stop, onManageModels: openModels)
        #endif
    }

    private func send() {
        let text = draft
        let files = attachments
        draft = ""
        attachments = []
        chats.send(text, attachments: files, models: models)
    }

    // MARK: - Messages

    private func messages(_ conversation: Conversation) -> some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 20) {
                ForEach(conversation.messages) { message in
                    switch message.role {
                    case .user:
                        UserBubble(message: message)
                    case .assistant:
                        AssistantMessage(
                            message: message,
                            phase: chats.generatingMessageID == message.id ? chats.phase : nil,
                            modelName: models.model(message.modelID)?.name,
                            onRetry: { modelID in chats.retry(message.id, with: modelID, models: models) },
                            onManageModels: openModels)
                    }
                }
            }
            .padding(.horizontal, 20 + wideMargin)
            .padding(.top, 12)
            .padding(.bottom, 20)
            .frame(maxWidth: 760)
            .frame(maxWidth: .infinity)
        }
        .id(conversation.id)
        .scrollPosition($position)
        .defaultScrollAnchor(.bottom, for: .initialOffset)
        .scrollDismissesKeyboard(.interactively)
        .scrollEdgeEffectStyle(.soft, for: .all)
        .onScrollPhaseChange { _, phase in
            scrolling = phase == .interacting || phase == .decelerating
        }
        .onScrollGeometryChange(for: ScrollEnd.self) { geometry in
            // How far the end of the chat is below the composer: 0 when scrolled to the bottom.
            // visibleRect spans the whole scroll view, under the bars too; the composer covers its bottom.
            let visibleEnd = geometry.visibleRect.maxY - geometry.contentInsets.bottom
            return ScrollEnd(distance: geometry.contentSize.height - visibleEnd, height: geometry.contentSize.height)
        } action: { old, new in
            // Follow the reply as it streams, and the action row it gains at the end,
            // unless the reader has scrolled up.
            if old.distance <= ScrollEnd.slack, new.height > old.height, !scrolling {
                position.scrollTo(edge: .bottom)
                return
            }
            atBottom = new.distance <= ScrollEnd.slack
        }
        // The bars settle after the first layout and leave the list parked past its end:
        // put it back on the last line.
        .task(id: conversation.id) {
            try? await Task.sleep(for: .milliseconds(150))
            position.scrollTo(edge: .bottom)
        }
        .onChange(of: chats.sendCount) {
            withAnimation(Motion.settle) { position.scrollTo(edge: .bottom) }
        }
    }

    private var scrollToBottomButton: some View {
        Button {
            withAnimation(Motion.settle) { position.scrollTo(edge: .bottom) }
        } label: {
            Icon(.arrowDown, size: 18)
                .foregroundStyle(Color.textPrimary)
                .frame(width: 40, height: 40)
                .glassEffect(.regular.interactive(), in: .circle)
                .frame(width: 44, height: 44)
        }
        .buttonStyle(.pressable)
        .accessibilityLabel("Scroll to the latest message")
    }

    // MARK: - New chat

    private var emptyState: some View {
        VStack(spacing: 0) {
            Spacer()
            UzuCat(mood: catMood, size: SplashView.catSize, petted: petting.isPetting, touch: petting.touch)
                // Petted here; the game stays on the small cats in the chat.
                .pettable(petting)
                .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { frame in
                    guard splashAnchor.isActive, frame.minY >= 0 else { return }
                    splashAnchor.catFrame = frame
                }
            Text(emptyTitle)
                .font(.title3.weight(.semibold))
                .foregroundStyle(Color.textPrimary)
                // The cat's frame already has room under its brackets.
                .padding(.top, 6)
            // While petted, uzu purrs here instead.
            Text(petting.line ?? emptySubtitle)
                .contentTransition(.opacity)
                .animation(.easeOut(duration: 0.2), value: petting.line)
                .font(.subheadline)
                .foregroundStyle(Color.textMuted)
                .padding(.top, 6)
            if models.isReady && models.installedModels.isEmpty {
                Button(action: openModels) {
                    PrimaryGlassLabel(title: "Browse Models")
                }
                .buttonStyle(.pressable)
                .padding(.top, 24)
            }
            Spacer()
        }
        .multilineTextAlignment(.center)
        .padding(.horizontal, 32)
        .contentShape(.rect)
        .onTapGesture { composerFocused = false }
    }

    private var catMood: UzuCat.Mood {
        if petting.isPetting { return .happy }
        if !models.isReady { return .loading }
        if models.installedModels.isEmpty { return .sleeping }
        if !draft.isEmpty { return .watching(Double(draft.count) / 40) }
        return .idle
    }

    private var emptyTitle: String {
        if !models.isReady { return "Waking up" }
        if models.installedModels.isEmpty { return "Get a model to start" }
        return "Start a private chat"
    }

    private var emptySubtitle: String {
        if !models.isReady { return "Starting the engine" }
        if models.installedModels.isEmpty { return "Nothing you type leaves your iPhone" }
        return "It stays fully on your device"
    }
}

/// Where the end of the chat sits relative to the bottom of the visible list.
private struct ScrollEnd: Equatable {
    /// Within this of the end still counts as at the bottom.
    static let slack: CGFloat = 32
    var distance: CGFloat
    var height: CGFloat
}
