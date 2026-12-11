import SwiftUI
import UniformTypeIdentifiers

/// The floating glass composer: attached files and text on top; attach, model and Thinking on the
/// left; dictate, send or stop on the right.
struct Composer: View {
    @Binding var draft: String
    @Binding var attachments: [Attachment]
    var focused: FocusState<Bool>.Binding
    let onSend: () -> Void
    let onStop: () -> Void
    let onManageModels: () -> Void

    @Environment(ModelStore.self) private var models
    @Environment(ChatStore.self) private var chats
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var dictation = Dictation()
    @State private var voice = VoiceRecorder()
    @State private var importing = false
    @State private var notice: String?

    private var hasModel: Bool { models.selectedModel != nil }
    private var isEmpty: Bool { draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && attachments.isEmpty }
    private var canSend: Bool { hasModel && !chats.isGenerating && !isEmpty }

    /// Text files only: every model here reads text, none reads images yet.
    private static let maxFileBytes = 32_000

    private var placeholder: String {
        if dictation.state == .listening { return "Listening…" }
        return hasModel ? "Ask anything" : "Get a model to start"
    }

    private var recording: Bool { voice.isActive }

    /// How a control swaps for another in the same spot: a deep scale, a fade and a whisper of
    /// blur on the settle spring. Reduce Motion gets the fade alone.
    private var swap: AnyTransition { reduceMotion ? .opacity : .swap }

    var body: some View {
        composerContent
        .glassEffect(.regular, in: .rect(cornerRadius: 26))
        .animation(Motion.settle, value: recording)
        .animation(Motion.settle, value: models.selectedModelID)
        .animation(Motion.settle, value: attachments)
        .fileImporter(isPresented: $importing, allowedContentTypes: [.text], allowsMultipleSelection: true, onCompletion: attach)
        .alert(
            "Can't do that",
            isPresented: Binding(get: { notice != nil || dictation.problem != nil }, set: { if !$0 { notice = nil; dictation.problem = nil } })
        ) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(notice ?? dictation.problem ?? "")
        }
        .sensoryFeedback(.start, trigger: voice.state == .recording) { _, new in new }
        .onDisappear {
            dictation.stop()
            voice.cancel()
        }
    }

    /// Recording happens inside the composer, not in a bar that replaces it: the field becomes the
    /// waveform, + becomes cancel and the mic becomes done, each in its own spot. Nothing changes
    /// size, so the glass and everything above it stay still.
    private var composerContent: some View {
        VStack(alignment: .leading, spacing: 0) {
            if !attachments.isEmpty {
                attachmentChips
            }
            TextField(placeholder, text: $draft, axis: .vertical)
                .font(.body)
                .lineLimit(1...6)
                .focused(focused)
                .submitLabel(.return)
                .disabled(recording)
                .modifier(Recede(active: recording, reduceMotion: reduceMotion))
                .overlay {
                    if recording {
                        voiceRow
                            .transition(reduceMotion ? .opacity : .recede)
                    }
                }
                .padding(.horizontal, 18)
                .padding(.top, 14)
                .padding(.bottom, 4)

            HStack(spacing: 6) {
                ZStack {
                    if recording {
                        cancelButton.transition(swap)
                    } else {
                        attachMenu.transition(swap)
                    }
                }
                HStack(spacing: 6) {
                    modelMenu
                    if let model = models.selectedModel, model.supportsThinking, model.canDisableThinking {
                        thinkingToggle
                    }
                }
                .modifier(Recede(active: recording, reduceMotion: reduceMotion))
                .allowsHitTesting(!recording)
                .accessibilityHidden(recording)
                Spacer(minLength: 0)
                ZStack {
                    if recording {
                        doneButton.transition(swap)
                    } else {
                        trailingButton.transition(swap)
                    }
                }
            }
            .padding(.leading, 8)
            .padding(.trailing, 4)
            .padding(.bottom, 4)
        }
    }

    // MARK: - Voice

    /// The live waveform where the text goes, with its timer; "Transcribing…" once it's done.
    private var voiceRow: some View {
        HStack(spacing: 12) {
            ZStack {
                if voice.state == .transcribing {
                    Text("Transcribing…")
                        .font(.body)
                        .foregroundStyle(Color.textMuted)
                        .modifier(Shimmer(active: !reduceMotion))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .transition(.opacity)
                } else {
                    VoiceWaveform(levels: voice.levels)
                        .transition(.opacity)
                }
            }
            .frame(maxWidth: .infinity)

            if let startedAt = voice.startedAt, voice.state == .recording {
                TimelineView(.periodic(from: startedAt, by: 1)) { context in
                    Text(Duration.seconds(context.date.timeIntervalSince(startedAt)),
                         format: .time(pattern: .minuteSecond))
                        .font(.subheadline.monospacedDigit())
                        .foregroundStyle(Color.textMuted)
                }
                .transition(.opacity)
                .accessibilityLabel("Recording time")
            }
        }
        .animation(.easeOut(duration: 0.2), value: voice.state)
    }

    private var cancelButton: some View {
        Button { voice.cancel() } label: {
            Icon(.close, size: 18)
                .foregroundStyle(Color.textPrimary)
                .frame(width: 34, height: 34)
                .background(Color.controlFill, in: .circle)
                .frame(width: 44, height: 44)
                .contentShape(.rect)
        }
        .buttonStyle(.pressable)
        .disabled(voice.state == .transcribing)
        .accessibilityLabel("Cancel recording")
    }

    private var doneButton: some View {
        Button { Task { await finishRecording() } } label: {
            ZStack {
                if voice.state == .transcribing {
                    ProgressView()
                        .tint(Color.surface)
                        .transition(swap)
                } else {
                    Icon(.check, size: 18)
                        .foregroundStyle(Color.surface)
                        .transition(swap)
                }
            }
            .animation(Motion.settle, value: voice.state)
            .frame(width: 34, height: 34)
            .background(Color.textPrimary, in: .circle)
            .frame(width: 44, height: 44)
            .contentShape(.rect)
        }
        .buttonStyle(.pressable)
        .disabled(voice.state == .transcribing)
        .accessibilityLabel("Done")
    }

    private func startRecording() {
        focused.wrappedValue = false
        voice.start()
        // The demo speaks one request, about five seconds long, then stops by itself.
        Task {
            try? await Task.sleep(for: .seconds(VoiceRecorder.demoLength))
            if voice.state == .recording { await finishRecording() }
        }
    }

    private func finishRecording() async {
        guard let text = await voice.finish() else { return }
        withAnimation(Motion.settle) {
            draft = draft.isEmpty ? text : draft + " " + text
        }
    }

    // MARK: - Attachments

    private var attachMenu: some View {
        Menu {
            // What this model can't take is shown, dimmed, with the reason, rather than hidden.
            // The native menu sets its own width, so the reason is the section title, not a
            // subtitle that would wrap.
            Section("This model reads text only") {
                Button {} label: {
                    Text("Camera")
                    Text("Not supported")
                    Image(AppIcon.camera.name)
                }
                .disabled(true)
                Button {} label: {
                    Text("Photos")
                    Text("Not supported")
                    Image(AppIcon.photos.name)
                }
                .disabled(true)
                Button { importing = true } label: {
                    Text("Files")
                    Text("Text, code or CSV")
                    Image(AppIcon.files.name)
                }
            }
        } label: {
            Icon(.plus, size: 20)
                .foregroundStyle(Color.textPrimary)
                .frame(width: 34, height: 34)
                .background(Color.controlFill, in: .circle)
                .frame(width: 44, height: 44)
                .contentShape(.rect)
        }
        .menuOrder(.fixed)
        .disabled(!hasModel)
        .accessibilityLabel("Add")
    }

    private var attachmentChips: some View {
        ScrollView(.horizontal) {
            HStack(spacing: 6) {
                ForEach(attachments) { attachment in
                    HStack(spacing: 6) {
                        Icon(.document, size: 16)
                            .foregroundStyle(Color.textSecondary)
                        Text(attachment.name)
                            .font(.footnote.weight(.medium))
                            .lineLimit(1)
                            .frame(maxWidth: 160, alignment: .leading)
                        Button {
                            attachments.removeAll { $0.id == attachment.id }
                        } label: {
                            Icon(.clear, size: 16)
                                .foregroundStyle(Color.textMuted)
                                .frame(width: 28, height: 32)
                                .contentShape(.rect)
                        }
                        .buttonStyle(.pressable)
                        .accessibilityLabel("Remove \(attachment.name)")
                    }
                    .foregroundStyle(Color.textPrimary)
                    .padding(.leading, 10)
                    .frame(height: 32)
                    .background(Color.controlFill, in: .capsule)
                    .transition(.opacity.combined(with: .scale(scale: 0.9)))
                }
            }
            .padding(.horizontal, 12)
        }
        .scrollIndicators(.hidden)
        .padding(.top, 10)
    }

    private func attach(_ result: Result<[URL], Error>) {
        guard case .success(let urls) = result else { return }
        for url in urls {
            let scoped = url.startAccessingSecurityScopedResource()
            defer { if scoped { url.stopAccessingSecurityScopedResource() } }
            let name = url.lastPathComponent
            guard let data = try? Data(contentsOf: url) else {
                notice = "\(name) couldn't be opened."
                continue
            }
            guard data.count <= Self.maxFileBytes else {
                notice = "\(name) is too long for the model to read. Text files up to 32 KB fit."
                continue
            }
            guard let text = String(data: data, encoding: .utf8) else {
                notice = "\(name) isn't a text file, and this model only reads text."
                continue
            }
            attachments.append(Attachment(name: name, text: text))
        }
    }

    // MARK: - Model

    @ViewBuilder
    private var modelMenu: some View {
        @Bindable var models = models
        if models.installedModels.isEmpty {
            Button(action: onManageModels) {
                pill {
                    Icon(.download, size: 18)
                    Text("Get a model")
                }
            }
            .buttonStyle(.pressable)
        } else {
            Menu {
                Picker("Model", selection: $models.selectedModelID) {
                    ForEach(models.installedModels) { model in
                        Text(model.name).tag(Optional(model.id))
                    }
                }
                Divider()
                Button("Download Models", action: onManageModels)
            } label: {
                pill {
                    if let model = models.selectedModel {
                        VendorIcon(vendor: model.vendor, size: 15)
                        Text(model.name)
                            .lineLimit(1)
                    }
                    Icon(.chevronDown, size: 16)
                        .foregroundStyle(Color.textMuted)
                }
            }
            .menuOrder(.fixed)
            .sensoryFeedback(.selection, trigger: models.selectedModelID)
            .accessibilityLabel("Model, \(models.selectedModel?.name ?? "none")")
        }
    }

    private var thinkingToggle: some View {
        @Bindable var models = models
        let isOn = models.thinkingEnabled
        return Button {
            models.thinkingEnabled.toggle()
        } label: {
            pill(filled: isOn) {
                Icon(.think, size: 18)
                Text("Think")
            }
            .foregroundStyle(isOn ? Color.textPrimary : Color.textMuted)
        }
        .buttonStyle(.pressable)
        .sensoryFeedback(.selection, trigger: isOn)
        .accessibilityLabel("Thinking")
        .accessibilityValue(isOn ? "On" : "Off")
        .accessibilityAddTraits(.isToggle)
    }

    private func pill<Content: View>(filled: Bool = true, @ViewBuilder content: () -> Content) -> some View {
        HStack(spacing: 6) { content() }
            .font(.subheadline.weight(.medium))
            .foregroundStyle(Color.textPrimary)
            .padding(.horizontal, 12)
            .frame(height: 34)
            .background(filled ? Color.controlFill : .clear, in: .capsule)
            .overlay { if !filled { Capsule().strokeBorder(Color.hairline) } }
            .frame(minHeight: 44)
            .contentShape(.rect)
    }

    // MARK: - Dictate / send / stop

    /// Dictate while there's nothing to send; send once there is; stop while a reply runs.
    @ViewBuilder
    private var trailingButton: some View {
        if dictation.isActive {
            listeningButton
        } else if isEmpty && !chats.isGenerating && hasModel {
            micButton
        } else {
            sendButton
        }
    }

    private var micButton: some View {
        Button {
            // The demo fakes voice end to end; the real engine dictates on the device.
            if models.isDemo {
                startRecording()
            } else {
                Task { await dictation.start { draft = $0 } }
            }
        } label: {
            Icon(.voice, size: 20)
                .foregroundStyle(Color.surface)
                .frame(width: 34, height: 34)
                .background(Color.textPrimary, in: .circle)
                .frame(width: 44, height: 44)
                .contentShape(.rect)
        }
        .buttonStyle(.pressable)
        .transition(.scale(scale: 0.6).combined(with: .opacity))
        .accessibilityLabel("Dictate")
    }

    private var listeningButton: some View {
        Button { dictation.stop() } label: {
            // Same white circle as the mic, with the stop square: tap to finish.
            RoundedRectangle(cornerRadius: 3, style: .continuous)
                .fill(Color.surface)
                .frame(width: 11, height: 11)
                .frame(width: 34, height: 34)
                .background(Color.textPrimary, in: .circle)
                .background {
                    if !reduceMotion {
                        Circle()
                            .fill(Color.textPrimary.opacity(0.18))
                            .phaseAnimator([false, true]) { ring, grown in
                                ring.scaleEffect(grown ? 1.3 : 1)
                            } animation: { _ in .easeInOut(duration: 0.8) }
                    }
                }
                .frame(width: 44, height: 44)
                .opacity(dictation.state == .starting ? 0.5 : 1)
        }
        .buttonStyle(.pressable)
        .transition(.scale(scale: 0.6).combined(with: .opacity))
        .sensoryFeedback(.start, trigger: dictation.state == .listening) { _, new in new }
        .accessibilityLabel("Stop dictating")
    }

    private var sendButton: some View {
        let generating = chats.isGenerating
        let active = canSend || generating
        return Button(action: generating ? onStop : { dictation.stop(); onSend() }) {
            ZStack {
                if generating {
                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                        .frame(width: 11, height: 11)
                        .transition(.scale(scale: 0.6).combined(with: .opacity))
                } else {
                    Icon(.arrowUp, size: 18)
                        .transition(.scale(scale: 0.6).combined(with: .opacity))
                }
            }
                .foregroundStyle(active ? Color.surface : Color.textMuted)
                .animation(Motion.press, value: generating)
                .frame(width: 34, height: 34)
                .background(active ? Color.textPrimary : Color.controlFill, in: .circle)
                .frame(width: 44, height: 44)
        }
        .buttonStyle(.pressable)
        .disabled(!active)
        .animation(Motion.press, value: active)
        .accessibilityLabel(generating ? "Stop" : "Send")
    }
}

/// A control stepping back while recording: it fades, softens and shrinks a touch, but keeps
/// its place so nothing around it moves.
private struct Recede: ViewModifier {
    let active: Bool
    let reduceMotion: Bool

    func body(content: Content) -> some View {
        content
            .opacity(active ? 0 : 1)
            .blur(radius: active && !reduceMotion ? 4 : 0)
            .scaleEffect(active && !reduceMotion ? 0.96 : 1, anchor: .leading)
    }
}

private struct SwapEffect: ViewModifier {
    let scale: CGFloat
    let blur: CGFloat
    let opacity: Double

    func body(content: Content) -> some View {
        content.scaleEffect(scale).blur(radius: blur).opacity(opacity)
    }
}

private extension AnyTransition {
    /// Icon swap: from 0.3 scale, transparent and 3 pt blurred, to rest.
    static var swap: AnyTransition {
        .modifier(active: SwapEffect(scale: 0.3, blur: 3, opacity: 0), identity: SwapEffect(scale: 1, blur: 0, opacity: 1))
    }

    /// Larger content: a gentler scale, so a whole row doesn't shrink to a dot.
    static var recede: AnyTransition {
        .modifier(active: SwapEffect(scale: 0.96, blur: 4, opacity: 0), identity: SwapEffect(scale: 1, blur: 0, opacity: 1))
    }
}

/// The live input level as bars, newest on the right, scrolling left as you speak.
private struct VoiceWaveform: View {
    let levels: [CGFloat]

    var body: some View {
        Canvas { context, size in
            let bar: CGFloat = 3
            let gap: CGFloat = 3
            let count = min(levels.count, Int((size.width + gap) / (bar + gap)))
            let recent = levels.suffix(count)
            var x = size.width - CGFloat(count) * (bar + gap) + gap
            for level in recent {
                let height = max(bar, level * size.height)
                let rect = CGRect(x: x, y: (size.height - height) / 2, width: bar, height: height)
                context.fill(Path(roundedRect: rect, cornerRadius: bar / 2), with: .foreground)
                x += bar + gap
            }
        }
        .foregroundStyle(Color.textPrimary)
        .frame(height: 28)
        .animation(.linear(duration: 0.07), value: levels)
        .accessibilityHidden(true)
    }
}

/// A soft light sweeping across text, for work in progress.
private struct Shimmer: ViewModifier {
    let active: Bool

    func body(content: Content) -> some View {
        if active {
            content
                .overlay {
                    TimelineView(.animation) { context in
                        let t = context.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 1.4) / 1.4
                        LinearGradient(
                            colors: [.clear, Color.textPrimary.opacity(0.9), .clear],
                            startPoint: UnitPoint(x: t * 2 - 1, y: 0.5),
                            endPoint: UnitPoint(x: t * 2, y: 0.5))
                    }
                    .mask(content)
                }
        } else {
            content
        }
    }
}
