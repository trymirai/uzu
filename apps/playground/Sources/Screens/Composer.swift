import ComposableArchitecture
import SwiftUI
import UniformTypeIdentifiers
#if os(iOS)
    import AVFoundation
    import Synchronization
    import ImageIO
    import Photos
    import UIKit
#endif

/// The floating glass composer: attached files and text on top; attach, model and Thinking on the
/// left; dictate, send or stop on the right.
struct Composer: View {
    @Binding var draft: String
    @Binding var attachments: [Attachment]
    var focused: FocusState<Bool>.Binding
    let onSend: () -> Void
    let onStop: () -> Void
    let onManageModels: () -> Void
    var onPickImage: ((ImageSource) -> Void)?
    var imageNamespace: Namespace.ID?

    @Shared(.selectedModelID) private var selectedModelID
    @Shared(.thinkingEnabled) private var thinkingEnabled
    @SharedReader(.engine) private var engine
    @SharedReader(.generation) private var generation
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var dictation = Dictation()
    @State private var voice = VoiceRecorder()
    @State private var importing = false
    @State private var notice: String?

    private var selectedModel: CatalogModel? { engine.model(selectedModelID) }
    private var isGenerating: Bool { generation != nil }
    private var hasModel: Bool { selectedModel != nil }
    private var isEmpty: Bool { draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && attachments.isEmpty }
    private var canSend: Bool { hasModel && !isGenerating && !isEmpty }

    private var supportsVision: Bool { selectedModel?.supportsVision == true }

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
        .animation(Motion.settle, value: selectedModelID)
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
                    if let model = selectedModel, model.supportsThinking, model.canDisableThinking {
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
            if let onPickImage {
                Section(supportsVision ? "Images" : "This model reads text only") {
                    Button {
                        onPickImage(.camera)
                    } label: {
                        Label("Camera", icon: .camera)
                    }
                    .disabled(!supportsVision)
                    Button {
                        onPickImage(.gallery)
                    } label: {
                        Label("Photos", icon: .photos)
                    }
                    .disabled(!supportsVision)
                }
            }
            Button {
                importing = true
            } label: {
                Text("Files")
                Text("Text, code or CSV")
                Image(AppIcon.files.name)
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
                        if let image = attachment.image, let imageNamespace {
                            AttachmentImage(data: image)
                                .frame(width: 48, height: 48)
                                .clipShape(.rect(cornerRadius: 10))
                                .matchedGeometryEffect(id: attachment.id, in: imageNamespace)
                                .accessibilityLabel(attachment.name)
                        } else {
                            Icon(.document, size: 16)
                                .foregroundStyle(Color.textSecondary)
                            Text(attachment.name)
                                .font(.footnote.weight(.medium))
                                .lineLimit(1)
                                .frame(maxWidth: 160, alignment: .leading)
                        }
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
                    .frame(height: attachment.image == nil ? 32 : 56)
                    .background(Color.controlFill, in: .rect(cornerRadius: 16))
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
        if engine.installedModels.isEmpty {
            Button(action: onManageModels) {
                pill {
                    Icon(.download, size: 18)
                    Text("Get a model")
                }
            }
            .buttonStyle(.pressable)
        } else {
            Menu {
                Picker("Model", selection: Binding($selectedModelID)) {
                    ForEach(engine.installedModels) { model in
                        Text(model.name).tag(Optional(model.id))
                    }
                }
                Divider()
                Button("Download Models", action: onManageModels)
            } label: {
                pill {
                    if let model = selectedModel {
                        VendorIcon(vendor: model.vendor, size: 15)
                        Text(model.name)
                            .lineLimit(1)
                    }
                    Icon(.chevronDown, size: 16)
                        .foregroundStyle(Color.textMuted)
                }
            }
            .menuOrder(.fixed)
            .sensoryFeedback(.selection, trigger: selectedModelID)
            .accessibilityLabel("Model, \(selectedModel?.name ?? "none")")
        }
    }

    private var thinkingToggle: some View {
        let isOn = thinkingEnabled
        return Button {
            $thinkingEnabled.withLock { $0.toggle() }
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
        } else if isEmpty && !isGenerating && hasModel {
            micButton
        } else {
            sendButton
        }
    }

    private var micButton: some View {
        Button {
            // The demo fakes voice end to end; the real engine dictates on the device.
            if engine.isDemo {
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
        let generating = isGenerating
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

enum ImageSource {
    case camera, gallery
}

struct AttachmentImage: View {
    let data: Data

    var body: some View {
        GeometryReader { proxy in
            #if os(iOS)
                if let image = UIImage(data: data) {
                    Image(uiImage: image).resizable().scaledToFill()
                        .frame(width: proxy.size.width, height: proxy.size.height)
                }
            #else
                if let image = NSImage(data: data) {
                    Image(nsImage: image).resizable().scaledToFill()
                        .frame(width: proxy.size.width, height: proxy.size.height)
                }
            #endif
        }
        .clipped()
    }
}

#if os(iOS)
    struct ChatImagePicker: View {
        let source: ImageSource
        let namespace: Namespace.ID
        let finish: (Attachment?) -> Void

        @Environment(\.accessibilityReduceMotion) private var reduceMotion
        @State private var camera = ChatCapture()
        @State private var assets: [PHAsset] = []
        @State private var review: Attachment?
        @State private var problem: String?
        @State private var loading = true
        @State private var photoRequest: PHImageRequestID?

        var body: some View {
            VStack(spacing: 16) {
                HStack {
                    Button("Cancel") { finish(nil) }
                    Spacer()
                    Text(source == .camera ? "Camera" : "Photos").font(.headline)
                    Spacer()
                    if review != nil {
                        Button("Use Photo") { finish(review) }.fontWeight(.semibold)
                    }
                }
                .padding(.horizontal)
                if let review, let data = review.image, let image = UIImage(data: data) {
                    Image(uiImage: image).resizable().scaledToFit()
                        .clipShape(.rect(cornerRadius: 18))
                        .matchedGeometryEffect(id: review.id, in: namespace)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    Button(source == .camera ? "Retake" : "Choose Another") {
                        withAnimation(reduceMotion ? nil : Motion.settle) { self.review = nil }
                    }
                } else if let problem {
                    ContentUnavailableView(
                        problem, systemImage: source == .camera ? "camera" : "photo")
                } else if loading {
                    ProgressView().frame(maxHeight: .infinity)
                } else if source == .camera {
                    ChatCameraPreview(session: camera.session)
                        .clipShape(.rect(cornerRadius: 20))
                    Button {
                        Task {
                            if let data = await camera.capture() {
                                accept(data)
                            } else {
                                problem = "The photo couldn’t be captured."
                            }
                        }
                    } label: {
                        Circle().strokeBorder(Color.textPrimary, lineWidth: 3)
                            .overlay { Circle().fill(Color.textPrimary).padding(7) }
                            .frame(width: 66, height: 66)
                    }
                    .buttonStyle(.pressable)
                    .accessibilityLabel("Take Photo")
                } else {
                    ScrollView {
                        LazyVGrid(
                            columns: [GridItem(.adaptive(minimum: 92), spacing: 3)], spacing: 3
                        ) {
                            ForEach(assets, id: \.localIdentifier) { asset in
                                Button {
                                    select(asset)
                                } label: {
                                    ChatPhotoCell(asset: asset)
                                }
                                .buttonStyle(.plain)
                                .disabled(photoRequest != nil)
                                .accessibilityLabel(
                                    asset.creationDate?.formatted(
                                        date: .abbreviated, time: .shortened) ?? "Photo")
                            }
                        }
                    }
                }
            }
            .padding(.vertical, 12)
            .padding(.horizontal, 8)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color.surface.ignoresSafeArea())
            .task { await prepare() }
            .onDisappear {
                if let photoRequest { PHImageManager.default().cancelImageRequest(photoRequest) }
                photoRequest = nil
                Task { [camera] in await camera.stop() }
            }
        }

        private func prepare() async {
            defer { loading = false }
            if source == .camera {
                guard await AVCaptureDevice.requestAccess(for: .video) else {
                    problem = "Allow camera access in Settings to take photos."
                    return
                }
                if !Task.isCancelled, !(await camera.start()) {
                    problem = "The camera is unavailable."
                }
                if Task.isCancelled { await camera.stop() }
            } else {
                let status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
                guard status == .authorized || status == .limited else {
                    problem = "Allow photo access in Settings to choose photos."
                    return
                }
                let options = PHFetchOptions()
                options.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: false)]
                let result = PHAsset.fetchAssets(with: .image, options: options)
                assets = result.objects(at: IndexSet(integersIn: 0..<result.count))
                if assets.isEmpty { problem = "There are no photos to choose." }
            }
        }

        private func select(_ asset: PHAsset) {
            let options = PHImageRequestOptions()
            options.isNetworkAccessAllowed = true
            options.deliveryMode = .highQualityFormat
            photoRequest = PHImageManager.default().requestImageDataAndOrientation(
                for: asset, options: options
            ) {
                data, _, _, info in
                guard info?[PHImageCancelledKey] as? Bool != true else { return }
                Task { @MainActor in
                    guard photoRequest != nil else { return }
                    photoRequest = nil
                    if let data { accept(data) } else { problem = "The photo couldn’t be opened." }
                }
            }
        }

        private func accept(_ data: Data) {
            guard let source = CGImageSourceCreateWithData(data as CFData, nil),
                let preview = CGImageSourceCreateThumbnailAtIndex(
                    source, 0,
                    [
                        kCGImageSourceCreateThumbnailFromImageAlways: true,
                        kCGImageSourceCreateThumbnailWithTransform: true,
                        kCGImageSourceThumbnailMaxPixelSize: 1536,
                    ] as CFDictionary),
                let jpeg = UIImage(cgImage: preview).jpegData(compressionQuality: 0.86)
            else {
                problem = "The photo couldn’t be opened."
                return
            }
            withAnimation(reduceMotion ? nil : Motion.settle) {
                review = Attachment(name: "Photo", image: jpeg)
            }
        }
    }

    private struct ChatPhotoCell: View {
        let asset: PHAsset
        @State private var thumbnail: UIImage?
        @State private var request: PHImageRequestID?

        var body: some View {
            Color.controlFill
                .aspectRatio(1, contentMode: .fit)
                .overlay {
                    if let thumbnail { Image(uiImage: thumbnail).resizable().scaledToFill() }
                }
                .clipped()
                .onAppear {
                    request = PHImageManager.default().requestImage(
                        for: asset, targetSize: CGSize(width: 260, height: 260),
                        contentMode: .aspectFill, options: nil
                    ) { image, _ in
                        Task { @MainActor in thumbnail = image }
                    }
                }
                .onDisappear {
                    if let request { PHImageManager.default().cancelImageRequest(request) }
                }
        }
    }

    private struct ChatCameraPreview: UIViewRepresentable {
        let session: AVCaptureSession

        func makeUIView(context: Context) -> Preview {
            let view = Preview()
            view.previewLayer.videoGravity = .resizeAspectFill
            view.previewLayer.session = session
            return view
        }

        func updateUIView(_ view: Preview, context: Context) {}

        final class Preview: UIView {
            override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
            var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
        }
    }

    // Capture sessions block while they start, so the session lives on its own serial queue,
    // which is also this actor's executor. The preview layer reads the session on the main actor;
    // AVFoundation synchronises that internally, but the type isn't marked Sendable.
    private actor ChatCapture {
        nonisolated(unsafe) let session = AVCaptureSession()
        private let output = AVCapturePhotoOutput()
        private let queue = DispatchSerialQueue(label: "uzu.chat.camera")
        private var pending: PhotoDelegate?

        nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

        func start() -> Bool {
            if session.inputs.isEmpty {
                guard let device = AVCaptureDevice.default(for: .video),
                    let input = try? AVCaptureDeviceInput(device: device),
                    session.canAddInput(input), session.canAddOutput(output)
                else { return false }
                session.beginConfiguration()
                session.sessionPreset = .photo
                session.addInput(input)
                session.addOutput(output)
                session.commitConfiguration()
            }
            session.startRunning()
            return session.isRunning
        }

        func stop() {
            pending?.finish(nil)
            pending = nil
            session.stopRunning()
        }

        func capture() async -> Data? {
            guard pending == nil, session.isRunning else { return nil }
            let data = await withCheckedContinuation { continuation in
                let delegate = PhotoDelegate(continuation)
                pending = delegate
                output.capturePhoto(with: AVCapturePhotoSettings(), delegate: delegate)
            }
            pending = nil
            return data
        }
    }

    private final class PhotoDelegate: NSObject, AVCapturePhotoCaptureDelegate, Sendable {
        private let continuation: Mutex<CheckedContinuation<Data?, Never>?>

        init(_ continuation: CheckedContinuation<Data?, Never>) {
            self.continuation = Mutex(continuation)
        }

        func finish(_ data: Data?) {
            continuation.withLock { $0.take() }?.resume(returning: data)
        }

        func photoOutput(
            _ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto,
            error: Error?
        ) {
            finish(error == nil ? photo.fileDataRepresentation() : nil)
        }
    }
#endif
