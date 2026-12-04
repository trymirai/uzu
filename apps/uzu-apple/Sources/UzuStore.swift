import Foundation
import SwiftUI

enum ActiveRoute: Hashable {
    case newChat
    case chat(String)
    case chatsList
    case models
    case settings
}

struct LiveStreamDraft: Equatable {
    let chatId: String
    let runId: String
    var items: [FfiTranscriptItem]
    var text: String
}

@Observable
@MainActor
final class UzuStore {
    private(set) var core: FfiAppCore?
    private(set) var startupError: String?
    private(set) var isInitialized = false

    var route: ActiveRoute = .newChat
    var settings: FfiSettingsViewModel?
    var palette: FfiThemePalette = ffiThemePalette(mode: .system, systemDark: false)
    var conversations: [FfiConversationSummary] = []
    var activeThread: FfiChatThreadViewModel?
    var liveStream: LiveStreamDraft?
    var catalog: FfiCatalogViewModel?
    var footer: FfiFooterViewModel?
    var activeRunId: String?
    var selectedModelRepoId: String?
    var selectedEffort: FfiReasoningEffort?
    var selectedSampling: FfiSamplingPolicy = .default
    var enableTools = true
    var greeting: FfiChatGreeting?
    var cleanupPreview: FfiCleanupPreview?
    var cliStatus: FfiCliInstallStatus = .unavailable
    var bannerMessage: String?

    private var eventsTask: Task<Void, Never>?
    private var lastSystemDark = false

    func start(systemDark: Bool) async {
        lastSystemDark = systemDark
        guard core == nil else { return }
        do {
            let bundledCli = Bundle.main.url(forResource: "mirai", withExtension: nil, subdirectory: "bin") != nil
            let opened = try await FfiAppCore.openWithPaths(
                cacheDir: nil,
                dataDir: nil,
                localModelDir: nil,
                localOnly: false,
                bundledCliAvailable: bundledCli
            )
            self.core = opened
            self.isInitialized = true
            await reloadAll(systemDark: systemDark)
            listenEvents(opened)
        } catch {
            self.startupError = error.localizedDescription
        }
    }

    func updateSystemAppearance(systemDark: Bool) {
        lastSystemDark = systemDark
        let mode = settings?.theme ?? .system
        palette = ffiThemePalette(mode: mode, systemDark: systemDark)
    }

    func reloadAll(systemDark: Bool) async {
        guard let core else { return }
        lastSystemDark = systemDark
        do {
            let loadedSettings = try core.settingsViewModel(systemDark: systemDark)
            settings = loadedSettings
            palette = loadedSettings.palette
            conversations = try core.listConversations()
            selectedModelRepoId = loadedSettings.defaultModelRepoId ?? selectedModelRepoId
            catalog = try await core.catalogView(scope: .chat)
            if selectedModelRepoId == nil {
                selectedModelRepoId = catalog?.rows.first(where: { $0.isReady })?.repoId
                    ?? catalog?.rows.first?.repoId
            }
            footer = try await core.footerViewModel(isAppleHost: true)
            cliStatus = core.cliStatus()
            if greeting == nil {
                greeting = try core.nextGreeting(seed: UInt64(Date().timeIntervalSince1970))
            }
            await refreshActiveThread()
        } catch {
            bannerMessage = error.localizedDescription
        }
    }

    func handleScenePhase(_ phase: ScenePhase) async {
        guard let core else { return }
        switch phase {
        case .background:
            _ = try? await core.suspendDownloadsForOs()
        case .active:
            try? await core.resumeOsSuspendedDownloads()
            await refreshCatalogAndFooter()
        default:
            break
        }
    }

    func selectChat(_ chatId: String) async {
        route = .chat(chatId)
        await refreshActiveThread()
    }

    func openNewChat() async {
        route = .newChat
        activeThread = nil
        if let core {
            greeting = try? core.nextGreeting(seed: UInt64.random(in: 1...UInt64.max))
        }
    }

    func sendMessage(text: String, attachmentHashes: [String]) async {
        guard let core, let repoId = selectedModelRepoId else { return }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !attachmentHashes.isEmpty else { return }

        let targetChatId: String? = if case let .chat(id) = route { id } else { nil }
        let runId = UUID().uuidString
        activeRunId = runId
        liveStream = LiveStreamDraft(chatId: targetChatId ?? "", runId: runId, items: [], text: "")

        let req = FfiSendMessageRequest(
            runId: runId,
            chatId: targetChatId,
            modelRef: repoId,
            userText: trimmed,
            attachmentHashes: attachmentHashes,
            samplingPolicy: selectedSampling,
            reasoningEffort: selectedEffort,
            modelChatNamingEnabled: settings?.modelChatNamingEnabled,
            dateTimeToolEnabled: true,
            chartToolEnabled: true,
            enableTools: enableTools,
            seed: nil,
            persist: true
        )
        do {
            let completion = try await core.sendMessage(request: req)
            activeRunId = nil
            liveStream = nil
            route = .chat(completion.chatId)
            conversations = try core.listConversations()
            await refreshActiveThread()
            footer = try await core.footerViewModel(isAppleHost: true)
        } catch {
            activeRunId = nil
            liveStream = nil
            bannerMessage = error.localizedDescription
        }
    }

    func regenerateMessage(chatId: String, messageId: String?) async {
        guard let core, let repoId = selectedModelRepoId ?? activeThread?.modelRepoId else { return }
        let runId = UUID().uuidString
        activeRunId = runId
        liveStream = LiveStreamDraft(chatId: chatId, runId: runId, items: [], text: "")
        let req = FfiRegenerateRequest(
            runId: runId,
            chatId: chatId,
            assistantMessageId: messageId,
            modelRef: repoId,
            samplingPolicy: selectedSampling,
            reasoningEffort: selectedEffort,
            modelChatNamingEnabled: settings?.modelChatNamingEnabled,
            dateTimeToolEnabled: true,
            chartToolEnabled: true,
            enableTools: enableTools,
            seed: nil
        )
        do {
            _ = try await core.regenerateMessage(request: req)
            activeRunId = nil
            liveStream = nil
            await refreshActiveThread()
        } catch {
            activeRunId = nil
            liveStream = nil
            bannerMessage = error.localizedDescription
        }
    }

    func cancelActiveRun() {
        guard let core, let runId = activeRunId else { return }
        core.cancelRun(runId: runId)
    }

    func selectMessageVersion(chatId: String, messageId: String, versionIndex: UInt64) async {
        guard let core else { return }
        do {
            try core.selectMessageVersion(chatId: chatId, messageId: messageId, versionIndex: versionIndex)
            await refreshActiveThread()
        } catch {
            bannerMessage = error.localizedDescription
        }
    }

    func renameConversation(_ id: String, title: String) async {
        guard let core else { return }
        do {
            _ = try core.renameConversation(id: id, title: title)
            conversations = try core.listConversations()
            await refreshActiveThread()
        } catch {
            bannerMessage = error.localizedDescription
        }
    }

    func deleteConversation(_ id: String) async {
        guard let core else { return }
        do {
            try core.deleteConversation(id: id)
            conversations = try core.listConversations()
            if case let .chat(activeId) = route, activeId == id {
                route = .newChat
                activeThread = nil
            }
        } catch {
            bannerMessage = error.localizedDescription
        }
    }

    func downloadAction(_ repoId: String, command: FfiDownloadCommand) async {
        guard let core else { return }
        do {
            try await core.downloadCommand(reference: repoId, command: command)
            await refreshCatalogAndFooter()
        } catch {
            bannerMessage = error.localizedDescription
        }
    }

    func refreshModels() async {
        guard let core else { return }
        do {
            try await core.refreshCatalog()
            await refreshCatalogAndFooter()
        } catch {
            bannerMessage = error.localizedDescription
        }
    }

    func ejectModel() async {
        guard let core else { return }
        _ = await core.ejectModel()
        footer = try? await core.footerViewModel(isAppleHost: true)
    }

    func patchSettings(_ values: [String: Any]) async {
        guard let core else { return }
        do {
            let data = try JSONSerialization.data(withJSONObject: values)
            let json = String(decoding: data, as: UTF8.self)
            try core.patchSettingsJson(patchJson: json)
            let updated = try core.settingsViewModel(systemDark: lastSystemDark)
            settings = updated
            palette = updated.palette
        } catch {
            bannerMessage = error.localizedDescription
        }
    }

    func recordBirdScore(_ score: UInt32) async {
        guard let core else { return }
        if let best = try? core.recordBirdScore(score: score), let current = settings {
            settings = FfiSettingsViewModel(
                theme: current.theme,
                palette: current.palette,
                chatWidth: current.chatWidth,
                zoom: current.zoom,
                analyticsEnabled: current.analyticsEnabled,
                modelChatNamingEnabled: current.modelChatNamingEnabled,
                autoEjectEnabled: current.autoEjectEnabled,
                autoEjectMinutes: current.autoEjectMinutes,
                globalInstructions: current.globalInstructions,
                birdBestScore: best,
                welcomeSeen: current.welcomeSeen,
                defaultModelRepoId: current.defaultModelRepoId
            )
        }
    }

    func loadCleanupPreview() async {
        guard let core else { return }
        cleanupPreview = await core.cleanupPreview(extraSkipIds: [])
    }

    func executeCleanup(_ categories: [FfiCleanupCategory]) async {
        guard let core else { return }
        do {
            _ = try await core.cleanupExecute(categories: categories, extraSkipIds: [])
            await reloadAll(systemDark: lastSystemDark)
            cleanupPreview = await core.cleanupPreview(extraSkipIds: [])
        } catch {
            bannerMessage = error.localizedDescription
        }
    }

    func installCli() async {
        guard let core else { return }
        do {
            _ = try core.installCli()
            cliStatus = core.cliStatus()
        } catch {
            bannerMessage = error.localizedDescription
        }
    }

    func refreshActiveThread() async {
        guard let core, case let .chat(chatId) = route else {
            activeThread = nil
            return
        }
        let catState: FfiCatState = activeRunId != nil ? .writing : .ready
        activeThread = try? core.chatThreadView(id: chatId, isGenerating: activeRunId != nil, catState: catState)
    }

    func refreshCatalogAndFooter() async {
        guard let core else { return }
        catalog = try? await core.catalogView(scope: .chat)
        footer = try? await core.footerViewModel(isAppleHost: true)
    }

    private func listenEvents(_ core: FfiAppCore) {
        eventsTask?.cancel()
        let stream = core.subscribeEvents()
        eventsTask = Task {
            while let envelope = await stream.nextEvent() {
                if Task.isCancelled { break }
                switch envelope.event {
                case .catalogUpdated, .downloadUpdated:
                    await refreshCatalogAndFooter()
                case .runtimeSessionUpdated:
                    footer = try? await core.footerViewModel(isAppleHost: true)
                case let .streamDelta(chatId, runId, itemIndex, delta):
                    if var draft = liveStream, draft.runId == runId {
                        let idx = Int(itemIndex)
                        if idx < draft.items.count {
                            switch draft.items[idx] {
                            case let .text(existing):
                                draft.items[idx] = .text(text: existing + delta)
                            case let .thinking(existing, completed):
                                draft.items[idx] = .thinking(text: existing + delta, completed: completed)
                            default:
                                break
                            }
                        } else {
                            draft.text += delta
                        }
                        liveStream = LiveStreamDraft(chatId: chatId, runId: runId, items: draft.items, text: draft.text)
                    }
                case let .streamTranscript(chatId, runId, items):
                    liveStream = LiveStreamDraft(chatId: chatId, runId: runId, items: items, text: liveStream?.text ?? "")
                case .streamChatName:
                    conversations = (try? core.listConversations()) ?? conversations
                    await refreshActiveThread()
                case .streamFinished, .streamFailed:
                    if case let .streamFailed(_, _, error) = envelope.event {
                        bannerMessage = error
                    }
                    activeRunId = nil
                    liveStream = nil
                    conversations = (try? core.listConversations()) ?? conversations
                    await refreshActiveThread()
                    footer = try? await core.footerViewModel(isAppleHost: true)
                case .conversationsUpdated, .conversationUpdated:
                    conversations = (try? core.listConversations()) ?? conversations
                    await refreshActiveThread()
                case .settingsUpdated, .zoomUpdated:
                    if let updated = try? core.settingsViewModel(systemDark: lastSystemDark) {
                        settings = updated
                        palette = updated.palette
                    }
                case .storageChanged:
                    await reloadAll(systemDark: lastSystemDark)
                }
            }
        }
    }
}
