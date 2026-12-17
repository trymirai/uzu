import ComposableArchitecture
import SwiftUI

struct ChatScreen: View {
    let store: StoreOf<Chat>
    let openModels: () -> Void

    @Shared(.selectedModelID) private var selectedModelID
    @Environment(SplashAnchor.self) private var splashAnchor
    @Environment(\.horizontalSizeClass) private var sizeClass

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
            if let conversation = store.current, !conversation.messages.isEmpty {
                messages(conversation)
            } else {
                emptyState
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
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
                        if !atBottom && store.current != nil {
                            scrollToBottomButton
                                .offset(y: -54)
                                .transition(.opacity.combined(with: .scale(scale: 0.9)))
                        }
                    }
            }
            .animation(Motion.settle, value: atBottom)
            .padding(.horizontal, 12 + wideMargin)
            .padding(.bottom, 8)
        }
        .navigationTitle(store.current?.title ?? "")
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
            ToolbarItem(placement: .primaryAction) {
                Menu {
                    chatMenuContent
                } label: {
                    Label { Text("Chat Options") } icon: { Icon(.more, size: 22) }
                }
                .menuOrder(.fixed)
            }
            ToolbarItem(placement: .primaryAction) {
                Button {
                    store.send(.newChatTapped)
                    draft = ""
                } label: {
                    Label { Text("New Chat") } icon: { Icon(.newChat, size: 22) }
                }
                .disabled(store.current == nil)
            }
            .visibilityPriority(.high)
        }
        .sheet(isPresented: $editingSystemPrompt) {
            SystemPromptSheet(prompt: store.systemPrompt ?? "", onSave: { store.send(.systemPromptSaved($0)) })
        }
        .alert("Rename Chat", isPresented: $renaming) {
            TextField("Name", text: $newTitle)
            Button("Cancel", role: .cancel) {}
            Button("Rename") {
                if let id = store.current?.id { store.send(.renamed(id: id, title: newTitle)) }
            }
        }
        .confirmationDialog("Delete this chat?", isPresented: $confirmingDelete, titleVisibility: .visible) {
            Button("Delete Chat", role: .destructive) {
                if let id = store.current?.id {
                    store.send(.deleteConfirmed(id), animation: Motion.settle)
                }
            }
        } message: {
            Text("“\(store.current?.title ?? "")” will be removed from this iPhone.")
        }
        .sensoryFeedback(.impact(weight: .light), trigger: store.sendCount)
        .onChange(of: store.currentID) {
            atBottom = true
        }
    }

    // MARK: - Chat menu

    @ViewBuilder private var chatMenuContent: some View {
        let conversation = store.current
        Section {
            Picker(selection: Binding($selectedModelID)) {
                ForEach(store.engine.installedModels) { model in
                    Text(model.name).tag(Optional(model.id))
                }
            } label: {
                Text("Model")
                Text(store.engine.model(selectedModelID)?.name ?? "None")
                Image(AppIcon.models.name)
            }
            .pickerStyle(.menu)
            .disabled(store.isGenerating || store.engine.installedModels.isEmpty)

            Button { editingSystemPrompt = true } label: {
                Text("System Prompt")
                Text(store.systemPrompt ?? "None")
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
                .disabled(store.isGenerating)
            }
        }
    }

    private var composer: some View {
        #if os(iOS)
            Composer(
                draft: $draft, attachments: $attachments, focused: $composerFocused,
                onSend: send, onStop: { store.send(.stopTapped) }, onManageModels: openModels,
                onPickImage: { source in
                    composerFocused = false
                    withAnimation(Motion.settle) { imageSource = source }
                }, imageNamespace: imageNamespace)
        #else
            Composer(
                draft: $draft, attachments: $attachments, focused: $composerFocused,
                onSend: send, onStop: { store.send(.stopTapped) }, onManageModels: openModels)
        #endif
    }

    private func send() {
        let text = draft
        let files = attachments
        draft = ""
        attachments = []
        store.send(.sendTapped(text: text, attachments: files))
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
                            phase: store.generation?.messageID == message.id ? store.generation?.phase : nil,
                            modelName: store.engine.model(message.modelID)?.name,
                            onRetry: { modelID in store.send(.retryTapped(messageID: message.id, modelID: modelID)) },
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
            return ScrollEnd(
                distance: geometry.contentSize.height - visibleEnd,
                height: geometry.contentSize.height,
                visibleHeight: visibleEnd - geometry.visibleRect.minY)
        } action: { old, new in
            // Follow the reply as it streams, the action row it gains at the end, and the keyboard
            // or a taller composer covering the end, unless the reader has scrolled up.
            if old.distance <= ScrollEnd.slack, new.height > old.height || new.visibleHeight < old.visibleHeight, !scrolling {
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
        .onChange(of: store.sendCount) {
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
            if store.engine.isReady && store.engine.installedModels.isEmpty {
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
        if !store.engine.isReady { return .loading }
        if store.engine.installedModels.isEmpty { return .sleeping }
        if !draft.isEmpty { return .watching(Double(draft.count) / 40) }
        return .idle
    }

    private var emptyTitle: String {
        if !store.engine.isReady { return "Waking up" }
        if store.engine.installedModels.isEmpty { return "Get a model to start" }
        return "Start a private chat"
    }

    private var emptySubtitle: String {
        if !store.engine.isReady { return "Starting the engine" }
        if store.engine.installedModels.isEmpty { return "Nothing you type leaves your iPhone" }
        return "It stays fully on your device"
    }
}

/// Where the end of the chat sits relative to the bottom of the visible list.
private struct ScrollEnd: Equatable {
    /// Within this of the end still counts as at the bottom.
    static let slack: CGFloat = 32
    var distance: CGFloat
    var height: CGFloat
    var visibleHeight: CGFloat
}
