import ComposableArchitecture
import SwiftUI

struct UserBubble: View {
    let message: StoredMessage

    var body: some View {
        VStack(alignment: .trailing, spacing: 6) {
            ForEach(message.attachments ?? []) { attachment in
                if let image = attachment.image {
                    AttachmentImage(data: image)
                        .frame(width: 180, height: 140)
                        .clipShape(.rect(cornerRadius: 14))
                        .accessibilityLabel(attachment.name)
                } else if let text = attachment.text {
                    HStack(spacing: 8) {
                        Icon(.document, size: 18)
                            .foregroundStyle(Color.textSecondary)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(attachment.name)
                                .font(.subheadline.weight(.medium))
                                .foregroundStyle(Color.textPrimary)
                                .lineLimit(1)
                            Text("\(text.count.formatted()) characters")
                                .font(.caption)
                                .foregroundStyle(Color.textMuted)
                                .monospacedDigit()
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(Color.hairline) }
                }
            }
            if !message.text.isEmpty {
                Text(message.text)
                    .foregroundStyle(Color.textPrimary)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
                    .background(Color.userBubble, in: .rect(cornerRadius: 20))
                    .contextMenu {
                        Button { Clipboard.copy(message.text) } label: { Label("Copy", icon: .copy) }
                    }
            }
        }
        .padding(.leading, 56)
        .frame(maxWidth: .infinity, alignment: .trailing)
    }
}

struct AssistantMessage: View {
    let message: StoredMessage
    let phase: Generation.Phase?
    let modelName: String?
    let onRetry: (String?) -> Void
    let onManageModels: () -> Void

    @SharedReader(.engine) private var engine

    @State private var showsReasoning = false
    @State private var showsStats = false
    @State private var copied = false

    private var isLive: Bool { phase != nil }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            if showsReasoning, let reasoning = message.reasoning {
                Text(reasoning)
                    .font(.subheadline)
                    .foregroundStyle(Color.textSecondary)
                    .lineSpacing(2)
                    .detailCard()
                    .transition(.detailCard)
            }
            if !message.text.isEmpty {
                MarkdownText(source: message.text)
                    .foregroundStyle(Color.textPrimary)
            }
            if let error = message.error {
                errorView(error)
            }
            if !isLive && message.error == nil && !message.text.isEmpty {
                footer
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var doneThinking: Bool {
        message.reasoning != nil && (phase == nil || phase == .writing)
    }

    private var header: some View {
        HStack(spacing: 8) {
            UzuCat(
                mood: doneThinking && showsReasoning ? .lines : phase.map(UzuCat.Mood.init) ?? .idle,
                size: 28, animated: isLive,
                color: doneThinking ? (showsReasoning ? Color.textSecondary : Color.textMuted) : Color.textPrimary)
                .opensUzuBird()
            if let status {
                if doneThinking {
                    Button {
                        withAnimation(Motion.reveal) { showsReasoning.toggle() }
                    } label: {
                        Text(status)
                            .font(.subheadline)
                            .foregroundStyle(showsReasoning ? Color.textSecondary : Color.textMuted)
                            .lineLimit(1)
                            .fixedSize()
                            .frame(minHeight: 44)
                            .contentShape(.rect)
                    }
                    .buttonStyle(.pressable)
                    .accessibilityAddTraits(showsReasoning ? .isSelected : [])
                    .accessibilityHint(showsReasoning ? "Hides the reasoning" : "Shows the reasoning")
                } else {
                    ShimmerText(text: status, active: isLive)
                        .font(.subheadline)
                        .lineLimit(1)
                        .fixedSize()
                        .frame(minHeight: 44, alignment: .leading)
                }
            }
        }
        .frame(minHeight: 44)
        .padding(.bottom, -8)
    }

    private var status: String? {
        switch phase {
        case .loadingModel: return "Loading \(modelName ?? "model")…"
        case .reading: return "Reading…"
        case .thinking: return "Thinking…"
        case .writing, nil:
            guard message.reasoning != nil else { return nil }
            if let seconds = message.thinkingSeconds { return "Thought for \(Format.seconds(seconds))" }
            return "Thought"
        }
    }

    private var footer: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 0) {
                IconButton(icon: copied ? .check : .copy, label: "Copy") {
                    Clipboard.copy(message.text)
                    copied = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copied = false
                    }
                }
                .sensoryFeedback(.success, trigger: copied) { _, new in new }
                retryMenu
                if let stats = message.stats {
                    TextToggle(isOn: showsStats) {
                        withAnimation(Motion.reveal) { showsStats.toggle() }
                    } label: {
                        Text("\(stats.tokensPerSecond, format: .number.precision(.fractionLength(0))) tok/s")
                    }
                    .padding(.leading, 4)
                    .accessibilityHint("Shows how the reply ran on this device")
                }
            }
            .padding(.leading, -10)

            if showsStats, let stats = message.stats {
                StatsGrid(stats: stats, modelName: modelName)
                    .transition(.detailCard)
            }
        }
    }

    private var retryMenu: some View {
        Menu {
            Section("Try again with") {
                ForEach(engine.installedModels) { model in
                    Button { onRetry(model.id) } label: {
                        if model.id == message.modelID {
                            Label(model.name, icon: .check)
                        } else {
                            Text(model.name)
                        }
                    }
                }
            }
            Button(action: onManageModels) {
                Label("Download Models", icon: .download)
            }
        } label: {
            Icon(.retry, size: 18)
                .foregroundStyle(Color.textMuted)
                .frame(width: 44, height: 44)
                .contentShape(.rect)
        }
        .menuOrder(.fixed)
        .buttonStyle(.plain)
        .accessibilityLabel("Regenerate")
    }

    private func errorView(_ error: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(error)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button("Retry") { onRetry(nil) }
                .fontWeight(.medium)
                .frame(minHeight: 44)
        }
        .font(.subheadline)
        .foregroundStyle(Color.danger)
    }
}

private struct StatsGrid: View {
    let stats: ReplyStats
    let modelName: String?

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
            if let modelName { row("Model", modelName) }
            row("Speed", "\(stats.tokensPerSecond.formatted(.number.precision(.fractionLength(1)))) tok/s")
            row("First token", Format.seconds(stats.timeToFirstToken))
            if let tokens = stats.outputTokens { row("Tokens", tokens.formatted()) }
            if let memory = stats.memoryUsedBytes { row("Memory", Format.bytes(memory)) }
            if let energy = stats.energyJoules {
                row("Energy", "\(energy.formatted(.number.precision(.fractionLength(1)))) J")
            }
            row("Total", Format.seconds(stats.totalTime))
        }
        .font(.footnote)
        .detailCard()
    }

    private func row(_ label: String, _ value: String) -> some View {
        GridRow {
            Text(label).foregroundStyle(Color.textMuted)
            Text(value).foregroundStyle(Color.textSecondary).monospacedDigit()
        }
    }
}

private struct TextToggle<Label: View>: View {
    let isOn: Bool
    let action: () -> Void
    @ViewBuilder let label: Label

    var body: some View {
        Button(action: action) {
            label
                .font(.subheadline)
                .monospacedDigit()
                .foregroundStyle(isOn ? Color.textSecondary : Color.textMuted)
                .padding(.horizontal, 8)
                .frame(minHeight: 44)
                .contentShape(.rect)
        }
        .buttonStyle(.pressable)
        .accessibilityAddTraits(isOn ? .isSelected : [])
    }
}

private extension View {
    func detailCard() -> some View {
        padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.controlFill, in: .rect(cornerRadius: 16))
    }
}

private extension AnyTransition {
    static var detailCard: AnyTransition {
        .opacity.combined(with: .scale(scale: 0.98, anchor: .top)).combined(with: .offset(y: -4))
    }
}

struct ShimmerText: View {
    let text: String
    let active: Bool

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        if active && !reduceMotion {
            TimelineView(.animation) { timeline in
                let t = timeline.date.timeIntervalSinceReferenceDate
                let x = (t * 0.7).truncatingRemainder(dividingBy: 1) * 2.4 - 0.7
                Text(text)
                    .foregroundStyle(
                        LinearGradient(
                            stops: [
                                .init(color: .textMuted, location: x - 0.3),
                                .init(color: .textPrimary, location: x),
                                .init(color: .textMuted, location: x + 0.3),
                            ],
                            startPoint: .leading, endPoint: .trailing))
            }
        } else {
            Text(text).foregroundStyle(Color.textMuted)
        }
    }
}
