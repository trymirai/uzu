import SwiftUI
import UniformTypeIdentifiers

struct NewChatDetailView: View {
    @Bindable var store: UzuStore
    @State private var showBird = false

    var body: some View {
        let palette = store.palette
        VStack(spacing: 0) {
            Spacer()
            VStack(spacing: 12) {
                UzuCatView(state: .ready, size: 112, palette: palette, interactive: true)
                    .onLongPressGesture(minimumDuration: 0.7) {
                        showBird = true
                    }
                Text(store.greeting?.title ?? "Start a private chat")
                    .font(.title2.weight(.semibold))
                    .foregroundStyle(palette.textPrimary.swiftUIColor)
                Text(store.greeting?.subtitle ?? "It stays fully on your device")
                    .font(.subheadline)
                    .foregroundStyle(palette.textSecondary.swiftUIColor)
                Button("Play Uzu Bird") {
                    showBird = true
                }
                .buttonStyle(.borderless)
                .font(.caption)
                .foregroundStyle(palette.textMuted.swiftUIColor)
            }
            Spacer()
            ComposerBarView(store: store)
                .frame(maxWidth: CGFloat(store.settings?.chatWidth ?? 1000))
                .padding(.horizontal, 16)
                .padding(.bottom, 16)
        }
        .sheet(isPresented: $showBird) {
            UzuBirdView(
                bestScore: store.settings?.birdBestScore ?? 0,
                palette: palette,
                onNewBestScore: { best in
                    Task { await store.recordBirdScore(best) }
                },
                onClose: { showBird = false }
            )
        }
    }
}

struct ChatDetailView: View {
    @Bindable var store: UzuStore
    @State private var showExportSheet = false
    @State private var exportText = ""

    var body: some View {
        let palette = store.palette
        let width = CGFloat(store.settings?.chatWidth ?? 1000)
        VStack(spacing: 0) {
            HStack {
                Text(store.activeThread?.title ?? "Chat")
                    .font(.headline)
                    .foregroundStyle(palette.textPrimary.swiftUIColor)
                    .lineLimit(1)
                Spacer()
                if let chatId = store.activeThread?.id {
                    Button {
                        if let md = try? store.core?.exportChatMarkdown(id: chatId) {
                            exportText = md
                            showExportSheet = true
                        }
                    } label: {
                        AppIconView(icon: .download, size: 16, color: palette.textSecondary.swiftUIColor)
                    }
                    .buttonStyle(.plain)
                    .help("Export chat as Markdown")
                }
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 10)
            Divider()

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 16) {
                        ForEach(store.activeThread?.messages ?? [], id: \.id) { message in
                            MessageRowView(
                                message: message,
                                palette: palette,
                                onSelectVersion: { idx in
                                    if let chatId = store.activeThread?.id {
                                        Task { await store.selectMessageVersion(chatId: chatId, messageId: message.id, versionIndex: idx) }
                                    }
                                },
                                onRegenerate: {
                                    if let chatId = store.activeThread?.id {
                                        Task { await store.regenerateMessage(chatId: chatId, messageId: message.id) }
                                    }
                                }
                            )
                        }

                        if let live = store.liveStream {
                            LiveAssistantRowView(
                                draft: live,
                                palette: palette
                            )
                            .id("live-bottom")
                        }
                    }
                    .frame(maxWidth: width)
                    .padding(18)
                }
                .onChange(of: store.liveStream?.text) { _, _ in
                    withAnimation(.easeOut(duration: 0.15)) {
                        proxy.scrollTo("live-bottom", anchor: .bottom)
                    }
                }
            }

            ComposerBarView(store: store)
                .frame(maxWidth: width)
                .padding(.horizontal, 16)
                .padding(.bottom, 16)
        }
        .sheet(isPresented: $showExportSheet) {
            NavigationStack {
                ScrollView {
                    Text(exportText)
                        .font(.system(.callout, design: .monospaced))
                        .padding()
                        .textSelection(.enabled)
                }
                .navigationTitle("Export Markdown")
                .toolbar {
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Done") { showExportSheet = false }
                    }
                }
            }
            .frame(minWidth: 500, minHeight: 400)
        }
    }
}

struct MessageRowView: View {
    let message: FfiMessageRowViewModel
    let palette: FfiThemePalette
    let onSelectVersion: (UInt64) -> Void
    let onRegenerate: () -> Void
    @State private var showStats = false

    var body: some View {
        VStack(alignment: message.sender == .user ? .trailing : .leading, spacing: 6) {
            if message.sender == .user {
                HStack {
                    Spacer(minLength: 48)
                    VStack(alignment: .trailing, spacing: 4) {
                        Text(message.text)
                            .foregroundStyle(palette.userBubbleText.swiftUIColor)
                            .textSelection(.enabled)
                        if !message.attachmentHashes.isEmpty {
                            Text("\(message.attachmentHashes.count) attachment(s)")
                                .font(.caption2)
                                .foregroundStyle(palette.textMuted.swiftUIColor)
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(palette.userBubble.swiftUIColor, in: RoundedRectangle(cornerRadius: 16))
                }
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    if let name = message.modelName {
                        Text(name)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(palette.textMuted.swiftUIColor)
                    }

                    if !message.transcript.isEmpty {
                        ForEach(message.transcript.indices, id: \.self) { idx in
                            TranscriptItemView(item: message.transcript[idx], palette: palette)
                        }
                    } else {
                        if let reasoning = message.reasoningText, !reasoning.isEmpty {
                            DisclosureGroup("Thought process") {
                                Text(reasoning)
                                    .font(.callout)
                                    .foregroundStyle(palette.textSecondary.swiftUIColor)
                                    .textSelection(.enabled)
                            }
                        }
                        if !message.text.isEmpty {
                            MarkdownTextView(text: message.text, palette: palette)
                        }
                    }

                    if let err = message.error {
                        Text(err)
                            .font(.callout)
                            .foregroundStyle(palette.danger.swiftUIColor)
                            .padding(8)
                            .background(palette.dangerBg.swiftUIColor, in: RoundedRectangle(cornerRadius: 8))
                    }

                    HStack(spacing: 10) {
                        CopySnippetButton(text: message.text, palette: palette)
                        Button(action: onRegenerate) {
                            AppIconView(icon: .rotateCw, size: 14, color: palette.textSecondary.swiftUIColor)
                        }
                        .buttonStyle(.plain)
                        .help("Regenerate response")

                        if message.versionCount > 1 {
                            HStack(spacing: 4) {
                                Button("<") {
                                    if message.versionIndex > 0 {
                                        onSelectVersion(message.versionIndex - 1)
                                    }
                                }
                                .disabled(message.versionIndex == 0)
                                Text("\(message.versionIndex + 1)/\(message.versionCount)")
                                    .font(.caption2.monospacedDigit())
                                Button(">") {
                                    if message.versionIndex + 1 < message.versionCount {
                                        onSelectVersion(message.versionIndex + 1)
                                    }
                                }
                                .disabled(message.versionIndex + 1 >= message.versionCount)
                            }
                            .buttonStyle(.plain)
                            .foregroundStyle(palette.textSecondary.swiftUIColor)
                        }

                        if let stats = message.stats {
                            Button {
                                showStats.toggle()
                            } label: {
                                Text(String(format: "%.1f tok/s", stats.generateStats.tokensPerSecond))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(palette.textMuted.swiftUIColor)
                            }
                            .buttonStyle(.plain)
                            .popover(isPresented: $showStats) {
                                VStack(alignment: .leading, spacing: 6) {
                                    Text(String(format: "Prefill: %u tok (%.1f tok/s)", stats.prefillStats.tokensCount, stats.prefillStats.tokensPerSecond))
                                    Text(String(format: "Generate: %u tok (%.1f tok/s)", stats.generateStats.tokensCount, stats.generateStats.tokensPerSecond))
                                    Text(String(format: "Total duration: %.2fs", stats.totalStats.duration))
                                }
                                .font(.caption.monospacedDigit())
                                .padding(12)
                            }
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}

struct LiveAssistantRowView: View {
    let draft: LiveStreamDraft
    let palette: FfiThemePalette

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                UzuCatView(state: .writing, size: 28, palette: palette, interactive: false)
                Text("Generating…")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(palette.textMuted.swiftUIColor)
            }
            if !draft.items.isEmpty {
                ForEach(draft.items.indices, id: \.self) { idx in
                    TranscriptItemView(item: draft.items[idx], palette: palette)
                }
            } else if !draft.text.isEmpty {
                MarkdownTextView(text: draft.text, palette: palette)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct TranscriptItemView: View {
    let item: FfiTranscriptItem
    let palette: FfiThemePalette

    var body: some View {
        switch item {
        case let .thinking(text, completed):
            DisclosureGroup(completed ? "Thought process" : "Thinking…") {
                Text(text)
                    .font(.callout)
                    .foregroundStyle(palette.textSecondary.swiftUIColor)
                    .textSelection(.enabled)
            }
        case let .text(text):
            MarkdownTextView(text: text, palette: palette)
        case let .chart(chart):
            ChartMessageView(chart: chart, palette: palette)
        case let .toolCall(name, called, failed):
            HStack(spacing: 6) {
                AppIconView(
                    icon: failed ? .circleAlert : (called ? .circleCheck : .zap),
                    size: 14,
                    color: (failed ? palette.danger : palette.textSecondary).swiftUIColor
                )
                Text(called ? "Used \(name)" : "Calling \(name)…")
                    .font(.caption)
                    .foregroundStyle(palette.textSecondary.swiftUIColor)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(palette.surfaceSoft.swiftUIColor, in: Capsule())
        }
    }
}

struct ComposerBarView: View {
    @Bindable var store: UzuStore
    @State private var inputText = ""
    @State private var attachmentHashes: [String] = []
    @State private var attachmentNames: [String] = []
    @State private var showImporter = false
    @State private var showParamsPopover = false

    var body: some View {
        let palette = store.palette
        VStack(alignment: .leading, spacing: 8) {
            if !attachmentNames.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(attachmentNames.indices, id: \.self) { idx in
                            HStack(spacing: 4) {
                                AppIconView(icon: .fileText, size: 12, color: palette.textSecondary.swiftUIColor)
                                Text(attachmentNames[idx])
                                    .font(.caption)
                                Button("×") {
                                    attachmentNames.remove(at: idx)
                                    attachmentHashes.remove(at: idx)
                                }
                                .buttonStyle(.plain)
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(palette.surfaceSoft.swiftUIColor, in: Capsule())
                        }
                    }
                }
            }

            TextField("Message Uzu…", text: $inputText, axis: .vertical)
                .lineLimit(1...8)
                .textFieldStyle(.plain)
                .padding(.horizontal, 4)
                .onSubmit {
                    submit()
                }

            HStack(spacing: 10) {
                Button {
                    showImporter = true
                } label: {
                    AppIconView(icon: .plus, size: 16, color: palette.textSecondary.swiftUIColor)
                }
                .buttonStyle(.plain)
                .help("Attach text file")

                Picker("Model", selection: Binding(
                    get: { store.selectedModelRepoId ?? "" },
                    set: { store.selectedModelRepoId = $0 }
                )) {
                    ForEach(store.catalog?.rows ?? [], id: \.repoId) { row in
                        Text(row.isReady ? row.name : "\(row.name) (Download required)")
                            .tag(row.repoId)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 260)

                Button {
                    showParamsPopover = true
                } label: {
                    AppIconView(icon: .zap, size: 15, color: palette.textSecondary.swiftUIColor)
                }
                .buttonStyle(.plain)
                .popover(isPresented: $showParamsPopover) {
                    VStack(alignment: .leading, spacing: 10) {
                        Toggle("Tools enabled", isOn: $store.enableTools)
                        Picker("Thinking", selection: Binding(
                            get: { store.selectedEffort ?? .default },
                            set: { store.selectedEffort = $0 }
                        )) {
                            Text("Default").tag(FfiReasoningEffort.default)
                            Text("Off").tag(FfiReasoningEffort.disabled)
                            Text("Low").tag(FfiReasoningEffort.low)
                            Text("Medium").tag(FfiReasoningEffort.medium)
                            Text("High").tag(FfiReasoningEffort.high)
                        }
                    }
                    .padding(14)
                    .frame(width: 240)
                }

                Spacer()

                if store.activeRunId != nil {
                    Button {
                        store.cancelActiveRun()
                    } label: {
                        Circle()
                            .fill(palette.primary.swiftUIColor)
                            .frame(width: 30, height: 30)
                            .overlay {
                                AppIconView(icon: .stopSquare, size: 12, color: palette.primaryContrast.swiftUIColor)
                            }
                    }
                    .buttonStyle(.plain)
                    .help("Stop generating")
                } else {
                    Button(action: submit) {
                        Circle()
                            .fill(canSend ? palette.primary.swiftUIColor : palette.textDisabled.swiftUIColor)
                            .frame(width: 30, height: 30)
                            .overlay {
                                AppIconView(icon: .arrowUp, size: 14, color: palette.primaryContrast.swiftUIColor)
                            }
                    }
                    .buttonStyle(.plain)
                    .disabled(!canSend)
                }
            }
        }
        .padding(12)
        .background(palette.surfaceElevated.swiftUIColor, in: RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(palette.borderStrong.swiftUIColor))
        .fileImporter(
            isPresented: $showImporter,
            allowedContentTypes: [.plainText, .json, .commaSeparatedText, .sourceCode],
            allowsMultipleSelection: true
        ) { result in
            guard case let .success(urls) = result, let core = store.core else { return }
            for url in urls.prefix(5) {
                let accessed = url.startAccessingSecurityScopedResource()
                defer { if accessed { url.stopAccessingSecurityScopedResource() } }
                if let data = try? Data(contentsOf: url),
                   let hash = try? core.storeAttachment(bytes: data)
                {
                    attachmentHashes.append(hash)
                    attachmentNames.append(url.lastPathComponent)
                }
            }
        }
    }

    private var canSend: Bool {
        store.selectedModelRepoId != nil &&
            (!inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !attachmentHashes.isEmpty)
    }

    private func submit() {
        guard canSend else { return }
        let msg = inputText
        let hashes = attachmentHashes
        inputText = ""
        attachmentHashes = []
        attachmentNames = []
        Task { await store.sendMessage(text: msg, attachmentHashes: hashes) }
    }
}

struct ChatsListView: View {
    @Bindable var store: UzuStore
    @State private var query = ""

    var body: some View {
        let palette = store.palette
        let filtered = store.conversations.filter {
            query.isEmpty || $0.title.localizedCaseInsensitiveContains(query)
        }
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Chats")
                    .font(.largeTitle.bold())
                Spacer()
                Button("New Chat") {
                    Task { await store.openNewChat() }
                }
                .buttonStyle(.borderedProminent)
            }
            TextField("Search conversations…", text: $query)
                .textFieldStyle(.roundedBorder)

            List(filtered, id: \.id) { chat in
                Button {
                    Task { await store.selectChat(chat.id) }
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(chat.title)
                                .font(.headline)
                                .foregroundStyle(palette.textPrimary.swiftUIColor)
                            Text("\(chat.messageCount) messages · \(chat.modelName ?? chat.modelRepoId ?? "")")
                                .font(.caption)
                                .foregroundStyle(palette.textMuted.swiftUIColor)
                        }
                        Spacer()
                    }
                    .padding(.vertical, 4)
                }
                .buttonStyle(.plain)
                .swipeActions {
                    Button("Delete", role: .destructive) {
                        Task { await store.deleteConversation(chat.id) }
                    }
                }
            }
        }
        .padding(20)
    }
}
