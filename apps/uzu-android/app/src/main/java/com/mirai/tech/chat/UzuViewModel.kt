package com.mirai.tech.chat

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import uniffi.uzu_app_ffi.FfiAppCore
import uniffi.uzu_app_ffi.FfiAppEvent
import uniffi.uzu_app_ffi.FfiCatalogViewModel
import uniffi.uzu_app_ffi.FfiCatState
import uniffi.uzu_app_ffi.FfiChatGreeting
import uniffi.uzu_app_ffi.FfiChatThreadViewModel
import uniffi.uzu_app_ffi.FfiCleanupCategory
import uniffi.uzu_app_ffi.FfiCleanupPreview
import uniffi.uzu_app_ffi.FfiConversationSummary
import uniffi.uzu_app_ffi.FfiDownloadCommand
import uniffi.uzu_app_ffi.FfiFooterViewModel
import uniffi.uzu_app_ffi.FfiModelScope
import uniffi.uzu_app_ffi.FfiReasoningEffort
import uniffi.uzu_app_ffi.FfiRegenerateRequest
import uniffi.uzu_app_ffi.FfiSamplingPolicy
import uniffi.uzu_app_ffi.FfiSendMessageRequest
import uniffi.uzu_app_ffi.FfiSettingsViewModel
import uniffi.uzu_app_ffi.FfiThemeMode
import uniffi.uzu_app_ffi.FfiThemePalette
import uniffi.uzu_app_ffi.FfiTranscriptItem
import uniffi.uzu_app_ffi.ffiThemePalette
import java.util.UUID

enum class AppScreen {
    Welcome,
    Chat,
    Models,
    Settings
}

data class LiveStreamState(
    val chatId: String,
    val runId: String,
    val items: List<FfiTranscriptItem>,
    val text: String
)

data class PendingAttachment(
    val hash: String,
    val label: String
)

data class UzuUiState(
    val isReady: Boolean = false,
    val startupError: String? = null,
    val screen: AppScreen = AppScreen.Chat,
    val settings: FfiSettingsViewModel? = null,
    val palette: FfiThemePalette = ffiThemePalette(FfiThemeMode.SYSTEM, false),
    val conversations: List<FfiConversationSummary> = emptyList(),
    val activeChatId: String? = null,
    val activeThread: FfiChatThreadViewModel? = null,
    val liveStream: LiveStreamState? = null,
    val catalog: FfiCatalogViewModel? = null,
    val footer: FfiFooterViewModel? = null,
    val selectedModelRepoId: String? = null,
    val selectedEffort: FfiReasoningEffort? = null,
    val selectedSampling: FfiSamplingPolicy = FfiSamplingPolicy.Default,
    val enableTools: Boolean = true,
    val activeRunId: String? = null,
    val pendingAttachments: List<PendingAttachment> = emptyList(),
    val greeting: FfiChatGreeting? = null,
    val cleanupPreview: FfiCleanupPreview? = null,
    val logsText: String = "",
    val showBirdGame: Boolean = false,
    val bannerMessage: String? = null
)

class UzuViewModel(application: Application) : AndroidViewModel(application), DefaultLifecycleObserver {

    private val _uiState = MutableStateFlow(UzuUiState())
    val uiState: StateFlow<UzuUiState> = _uiState.asStateFlow()

    private var core: FfiAppCore? = null
    private var lastSystemDark = false

    fun initialize(systemDark: Boolean) {
        lastSystemDark = systemDark
        if (core != null) return
        viewModelScope.launch {
            runCatching {
                val app = getApplication<Application>()
                val opened = FfiAppCore.openWithPaths(
                    cacheDir = app.noBackupFilesDir.resolve("mirai").absolutePath,
                    dataDir = app.filesDir.resolve("mirai").absolutePath,
                    localModelDir = null,
                    localOnly = false,
                    bundledCliAvailable = false
                )
                core = opened
                reloadAll(systemDark)
                collectEvents(opened)
            }.onFailure { err ->
                _uiState.update { it.copy(startupError = err.message ?: "Failed to initialize Uzu") }
            }
        }
    }

    fun onSystemDarkChanged(systemDark: Boolean) {
        lastSystemDark = systemDark
        val mode = _uiState.value.settings?.theme ?: FfiThemeMode.SYSTEM
        _uiState.update { it.copy(palette = ffiThemePalette(mode, systemDark)) }
    }

    override fun onStop(owner: LifecycleOwner) {
        val currentCore = core ?: return
        viewModelScope.launch {
            runCatching { currentCore.suspendDownloadsForOs() }
        }
    }

    override fun onStart(owner: LifecycleOwner) {
        val currentCore = core ?: return
        viewModelScope.launch {
            runCatching {
                currentCore.resumeOsSuspendedDownloads()
                refreshCatalogAndFooter()
            }
        }
    }

    private fun collectEvents(opened: FfiAppCore) {
        val stream = opened.subscribeEvents()
        viewModelScope.launch {
            while (true) {
                val envelope = stream.nextEvent() ?: break
                handleEvent(envelope.event)
            }
        }
    }

    private suspend fun handleEvent(event: FfiAppEvent) {
        when (event) {
            is FfiAppEvent.CatalogUpdated,
            is FfiAppEvent.DownloadUpdated,
            is FfiAppEvent.RuntimeSessionUpdated -> refreshCatalogAndFooter()

            is FfiAppEvent.StreamDelta -> {
                _uiState.update { current ->
                    val existing = current.liveStream
                    val updated = if (existing != null && existing.runId == event.runId) {
                        existing.copy(text = existing.text + event.delta)
                    } else {
                        LiveStreamState(event.chatId, event.runId, emptyList(), event.delta)
                    }
                    current.copy(liveStream = updated)
                }
            }

            is FfiAppEvent.StreamTranscript -> {
                _uiState.update { current ->
                    val existing = current.liveStream
                    val updated = if (existing != null && existing.runId == event.runId) {
                        existing.copy(items = event.items)
                    } else {
                        LiveStreamState(event.chatId, event.runId, event.items, "")
                    }
                    current.copy(liveStream = updated)
                }
            }

            is FfiAppEvent.StreamChatName,
            is FfiAppEvent.ConversationsUpdated -> refreshConversationsAndThread()

            is FfiAppEvent.ConversationUpdated -> {
                refreshConversationsAndThread()
            }

            is FfiAppEvent.StreamFinished -> {
                _uiState.update { current ->
                    if (current.activeRunId == event.runId) {
                        current.copy(activeRunId = null, liveStream = null)
                    } else {
                        current
                    }
                }
                refreshConversationsAndThread()
                refreshCatalogAndFooter()
            }

            is FfiAppEvent.StreamFailed -> {
                _uiState.update { current ->
                    current.copy(
                        activeRunId = if (current.activeRunId == event.runId) null else current.activeRunId,
                        liveStream = if (current.liveStream?.runId == event.runId) null else current.liveStream,
                        bannerMessage = event.error
                    )
                }
                refreshConversationsAndThread()
            }

            is FfiAppEvent.SettingsUpdated -> reloadSettings()
            is FfiAppEvent.ZoomUpdated -> reloadSettings()
            is FfiAppEvent.StorageChanged -> {
                refreshCatalogAndFooter()
                refreshConversationsAndThread()
                refreshCleanupPreview()
            }
        }
    }

    private suspend fun reloadAll(systemDark: Boolean) {
        val currentCore = core ?: return
        lastSystemDark = systemDark
        val loadedSettings = currentCore.settingsViewModel(systemDark = systemDark)
        val conversations = currentCore.listConversations()
        val catalog = currentCore.catalogView(scope = FfiModelScope.CHAT)
        val footer = currentCore.footerViewModel(isAppleHost = false)
        val defaultRepo = loadedSettings.defaultModelRepoId
            ?: _uiState.value.selectedModelRepoId
            ?: catalog.rows.firstOrNull { it.isReady }?.repoId
            ?: catalog.rows.firstOrNull()?.repoId
        val greeting = _uiState.value.greeting
            ?: currentCore.nextGreeting(seed = (System.currentTimeMillis() / 1000L).toULong())
        val startScreen = if (loadedSettings.welcomeSeen) AppScreen.Chat else AppScreen.Welcome

        _uiState.update {
            it.copy(
                isReady = true,
                screen = startScreen,
                settings = loadedSettings,
                palette = loadedSettings.palette,
                conversations = conversations,
                catalog = catalog,
                footer = footer,
                selectedModelRepoId = defaultRepo,
                greeting = greeting
            )
        }
        refreshActiveThread()
    }

    private fun reloadSettings() {
        val currentCore = core ?: return
        runCatching { currentCore.settingsViewModel(lastSystemDark) }
            .onSuccess { loaded ->
                _uiState.update { it.copy(settings = loaded, palette = loaded.palette) }
            }
    }

    private suspend fun refreshCatalogAndFooter() {
        val currentCore = core ?: return
        runCatching {
            val catalog = currentCore.catalogView(FfiModelScope.CHAT)
            val footer = currentCore.footerViewModel(isAppleHost = false)
            _uiState.update { state ->
                val selected = state.selectedModelRepoId
                    ?: catalog.rows.firstOrNull { it.isReady }?.repoId
                    ?: catalog.rows.firstOrNull()?.repoId
                state.copy(catalog = catalog, footer = footer, selectedModelRepoId = selected)
            }
        }
    }

    private fun refreshConversationsAndThread() {
        val currentCore = core ?: return
        runCatching {
            val conversations = currentCore.listConversations()
            _uiState.update { it.copy(conversations = conversations) }
            refreshActiveThread()
        }
    }

    private fun refreshActiveThread() {
        val currentCore = core ?: return
        val state = _uiState.value
        val chatId = state.activeChatId
        if (chatId == null) {
            _uiState.update { it.copy(activeThread = null) }
            return
        }
        val catState = if (state.activeRunId != null) FfiCatState.THINKING else FfiCatState.IDLE
        val thread = currentCore.chatThreadView(
            id = chatId,
            isGenerating = state.activeRunId != null,
            catState = catState
        )
        _uiState.update { it.copy(activeThread = thread) }
    }

    fun completeWelcome() {
        patchSettings(buildJsonObject { put("welcomeSeen", JsonPrimitive(true)) })
        _uiState.update { it.copy(screen = AppScreen.Chat) }
    }

    fun navigate(screen: AppScreen) {
        _uiState.update { it.copy(screen = screen) }
        if (screen == AppScreen.Settings) {
            refreshCleanupPreview()
            refreshLogs()
        }
    }

    fun openNewChat() {
        val greeting = runCatching {
            core?.nextGreeting(seed = (System.currentTimeMillis() / 1000L).toULong())
        }.getOrNull()
        _uiState.update {
            it.copy(
                screen = AppScreen.Chat,
                activeChatId = null,
                activeThread = null,
                greeting = greeting ?: it.greeting
            )
        }
    }

    fun selectConversation(chatId: String) {
        _uiState.update { it.copy(screen = AppScreen.Chat, activeChatId = chatId) }
        refreshActiveThread()
    }

    fun deleteConversation(chatId: String) {
        val currentCore = core ?: return
        runCatching {
            currentCore.deleteConversation(chatId)
            _uiState.update { state ->
                if (state.activeChatId == chatId) {
                    state.copy(activeChatId = null, activeThread = null)
                } else {
                    state
                }
            }
            refreshConversationsAndThread()
        }.onFailure { err ->
            _uiState.update { it.copy(bannerMessage = err.message) }
        }
    }

    fun selectModel(repoId: String) {
        _uiState.update { it.copy(selectedModelRepoId = repoId, selectedEffort = null) }
        patchSettings(buildJsonObject { put("defaultModelRepoId", JsonPrimitive(repoId)) })
    }

    fun selectEffort(effort: FfiReasoningEffort?) {
        _uiState.update { it.copy(selectedEffort = effort) }
    }

    fun selectSampling(policy: FfiSamplingPolicy) {
        _uiState.update { it.copy(selectedSampling = policy) }
    }

    fun toggleTools(enabled: Boolean) {
        _uiState.update { it.copy(enableTools = enabled) }
    }

    fun attachUri(uri: Uri, displayName: String) {
        val currentCore = core ?: return
        viewModelScope.launch {
            runCatching {
                val bytes = withContext(Dispatchers.IO) {
                    getApplication<Application>().contentResolver.openInputStream(uri)?.use { it.readBytes() }
                        ?: ByteArray(0)
                }
                if (bytes.isNotEmpty()) {
                    val hash = currentCore.storeAttachment(bytes)
                    _uiState.update { state ->
                        state.copy(pendingAttachments = state.pendingAttachments + PendingAttachment(hash, displayName))
                    }
                }
            }.onFailure { err ->
                _uiState.update { it.copy(bannerMessage = err.message) }
            }
        }
    }

    fun removeAttachment(hash: String) {
        _uiState.update { state ->
            state.copy(pendingAttachments = state.pendingAttachments.filterNot { it.hash == hash })
        }
    }

    fun sendMessage(rawText: String) {
        val currentCore = core ?: return
        val text = rawText.trim()
        val state = _uiState.value
        val modelRef = state.selectedModelRepoId ?: run {
            _uiState.update { it.copy(bannerMessage = "Download and select a model first.") }
            return
        }
        if (text.isEmpty() && state.pendingAttachments.isEmpty()) return

        viewModelScope.launch {
            runCatching {
                val chatId = state.activeChatId ?: currentCore.createConversation(
                    id = null,
                    title = null,
                    modelRepoId = modelRef,
                    modelName = state.catalog?.rows?.firstOrNull { it.repoId == modelRef }?.name
                ).id
                val runId = UUID.randomUUID().toString()
                val hashes = state.pendingAttachments.map { it.hash }
                _uiState.update {
                    it.copy(
                        screen = AppScreen.Chat,
                        activeChatId = chatId,
                        activeRunId = runId,
                        pendingAttachments = emptyList(),
                        liveStream = LiveStreamState(chatId, runId, emptyList(), "")
                    )
                }
                refreshConversationsAndThread()
                currentCore.sendMessage(
                    FfiSendMessageRequest(
                        runId = runId,
                        chatId = chatId,
                        modelRef = modelRef,
                        userText = text,
                        attachmentHashes = hashes,
                        samplingPolicy = state.selectedSampling,
                        reasoningEffort = state.selectedEffort,
                        modelChatNamingEnabled = null,
                        dateTimeToolEnabled = null,
                        chartToolEnabled = null,
                        enableTools = state.enableTools,
                        seed = null,
                        persist = true
                    )
                )
            }.onFailure { err ->
                _uiState.update { it.copy(activeRunId = null, liveStream = null, bannerMessage = err.message) }
                refreshConversationsAndThread()
            }
        }
    }

    fun regenerateLastResponse(assistantMessageId: String? = null) {
        val currentCore = core ?: return
        val state = _uiState.value
        val chatId = state.activeChatId ?: return
        val modelRef = state.selectedModelRepoId ?: return
        val runId = UUID.randomUUID().toString()
        viewModelScope.launch {
            runCatching {
                _uiState.update {
                    it.copy(activeRunId = runId, liveStream = LiveStreamState(chatId, runId, emptyList(), ""))
                }
                currentCore.regenerateMessage(
                    FfiRegenerateRequest(
                        runId = runId,
                        chatId = chatId,
                        assistantMessageId = assistantMessageId,
                        modelRef = modelRef,
                        samplingPolicy = state.selectedSampling,
                        reasoningEffort = state.selectedEffort,
                        modelChatNamingEnabled = null,
                        dateTimeToolEnabled = null,
                        chartToolEnabled = null,
                        enableTools = state.enableTools,
                        seed = null
                    )
                )
            }.onFailure { err ->
                _uiState.update { it.copy(activeRunId = null, liveStream = null, bannerMessage = err.message) }
            }
        }
    }

    fun selectMessageVersion(messageId: String, versionIndex: ULong) {
        val currentCore = core ?: return
        val chatId = _uiState.value.activeChatId ?: return
        runCatching {
            currentCore.selectMessageVersion(chatId, messageId, versionIndex)
            refreshActiveThread()
        }
    }

    fun stopGeneration() {
        val currentCore = core ?: return
        val runId = _uiState.value.activeRunId ?: return
        currentCore.cancelRun(runId)
    }

    fun triggerDownloadCommand(repoId: String, command: FfiDownloadCommand) {
        val currentCore = core ?: return
        viewModelScope.launch {
            runCatching {
                if (command == FfiDownloadCommand.RESUME) {
                    ModelDownloadWorker.enqueue(getApplication(), repoId)
                }
                currentCore.downloadCommand(reference = repoId, command = command)
                refreshCatalogAndFooter()
            }.onFailure { err ->
                _uiState.update { it.copy(bannerMessage = err.message) }
            }
        }
    }

    fun refreshCatalog() {
        val currentCore = core ?: return
        viewModelScope.launch {
            runCatching {
                currentCore.refreshCatalog()
                refreshCatalogAndFooter()
            }
        }
    }

    fun ejectActiveModel() {
        val currentCore = core ?: return
        viewModelScope.launch {
            currentCore.ejectModel()
            refreshCatalogAndFooter()
        }
    }

    fun setTheme(mode: FfiThemeMode) {
        val value = when (mode) {
            FfiThemeMode.SYSTEM -> "system"
            FfiThemeMode.LIGHT -> "light"
            FfiThemeMode.DARK -> "dark"
        }
        patchSettings(buildJsonObject { put("theme", JsonPrimitive(value)) })
    }

    fun setAnalyticsEnabled(enabled: Boolean) {
        patchSettings(buildJsonObject { put("analyticsEnabled", JsonPrimitive(enabled)) })
    }

    fun setAutoEject(enabled: Boolean, minutes: Double) {
        patchSettings(
            buildJsonObject {
                put("autoEjectEnabled", JsonPrimitive(enabled))
                put("autoEjectMinutes", JsonPrimitive(minutes))
            }
        )
    }

    fun saveGlobalInstructions(instructions: String) {
        patchSettings(buildJsonObject { put("globalInstructions", JsonPrimitive(instructions)) })
    }

    fun toggleBirdGame(open: Boolean) {
        _uiState.update { it.copy(showBirdGame = open) }
    }

    fun recordBirdScore(score: UInt) {
        runCatching { core?.recordBirdScore(score) }
        reloadSettings()
    }

    fun refreshCleanupPreview() {
        val currentCore = core ?: return
        viewModelScope.launch {
            runCatching {
                val preview = currentCore.cleanupPreview(emptyList())
                _uiState.update { it.copy(cleanupPreview = preview) }
            }
        }
    }

    fun runCleanup(categories: List<FfiCleanupCategory>) {
        val currentCore = core ?: return
        viewModelScope.launch {
            runCatching {
                currentCore.cleanupExecute(categories, emptyList())
                refreshCleanupPreview()
                refreshCatalogAndFooter()
                refreshConversationsAndThread()
            }.onFailure { err ->
                _uiState.update { it.copy(bannerMessage = err.message) }
            }
        }
    }

    fun refreshLogs() {
        val currentCore = core ?: return
        runCatching {
            val text = currentCore.readLogs()
            _uiState.update { it.copy(logsText = text) }
        }
    }

    fun clearLogs() {
        val currentCore = core ?: return
        runCatching {
            currentCore.clearLogs()
            _uiState.update { it.copy(logsText = "") }
        }
    }

    fun exportAllChatsZipToUri(uri: Uri) {
        val currentCore = core ?: return
        viewModelScope.launch {
            runCatching {
                val bytes = currentCore.exportAllChatsZip() ?: return@runCatching
                withContext(Dispatchers.IO) {
                    getApplication<Application>().contentResolver.openOutputStream(uri)?.use { out ->
                        out.write(bytes)
                    }
                }
            }.onFailure { err ->
                _uiState.update { it.copy(bannerMessage = err.message) }
            }
        }
    }

    fun dismissBanner() {
        _uiState.update { it.copy(bannerMessage = null) }
    }

    private fun patchSettings(patch: JsonObject) {
        val currentCore = core ?: return
        runCatching {
            currentCore.patchSettingsJson(Json.encodeToString(JsonObject.serializer(), patch))
            reloadSettings()
        }.onFailure { err ->
            _uiState.update { it.copy(bannerMessage = err.message) }
        }
    }
}
