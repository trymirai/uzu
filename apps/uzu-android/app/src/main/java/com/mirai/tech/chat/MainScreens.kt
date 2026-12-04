package com.mirai.tech.chat

import android.content.Intent
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import uniffi.uzu_app_ffi.FfiCatalogModelRowViewModel
import uniffi.uzu_app_ffi.FfiCatState
import uniffi.uzu_app_ffi.FfiChartDatum
import uniffi.uzu_app_ffi.FfiChartSpec
import uniffi.uzu_app_ffi.FfiChartType
import uniffi.uzu_app_ffi.FfiCleanupCategory
import uniffi.uzu_app_ffi.FfiDownloadCommand
import uniffi.uzu_app_ffi.FfiDownloadPhase
import uniffi.uzu_app_ffi.FfiIconId
import uniffi.uzu_app_ffi.FfiMessageRowViewModel
import uniffi.uzu_app_ffi.FfiMessageSender
import uniffi.uzu_app_ffi.FfiReasoningEffort
import uniffi.uzu_app_ffi.FfiReasoningSupport
import uniffi.uzu_app_ffi.FfiSamplingPolicy
import uniffi.uzu_app_ffi.FfiThemeMode
import uniffi.uzu_app_ffi.FfiThemePalette
import uniffi.uzu_app_ffi.FfiTranscriptItem
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun UzuRootScreen(
    state: UzuUiState,
    viewModel: UzuViewModel
) {
    val palette = state.palette
    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(state.bannerMessage) {
        val msg = state.bannerMessage ?: return@LaunchedEffect
        snackbarHostState.showSnackbar(msg)
        viewModel.dismissBanner()
    }

    if (state.startupError != null) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(palette.background.toComposeColor())
                .padding(24.dp),
            contentAlignment = Alignment.Center
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(12.dp)) {
                UzuCoreIcon(icon = FfiIconId.CIRCLE_ALERT, tint = palette.danger.toComposeColor(), size = 36.dp)
                Text(
                    text = state.startupError,
                    color = palette.textPrimary.toComposeColor(),
                    style = MaterialTheme.typography.bodyLarge
                )
            }
        }
        return
    }

    if (!state.isReady) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(palette.background.toComposeColor()),
            contentAlignment = Alignment.Center
        ) {
            UzuCatCanvas(catState = FfiCatState.LOADING, palette = palette, size = 104.dp, interactive = false)
        }
        return
    }

    if (state.screen == AppScreen.Welcome) {
        WelcomeScreen(
            palette = palette,
            analyticsEnabled = state.settings?.analyticsEnabled ?: false,
            onToggleAnalytics = viewModel::setAnalyticsEnabled,
            onGetStarted = viewModel::completeWelcome
        )
        return
    }

    val drawerState = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()

    ModalNavigationDrawer(
        drawerState = drawerState,
        drawerContent = {
            ModalDrawerSheet(
                drawerContainerColor = palette.sidebarBackground.toComposeColor(),
                modifier = Modifier.width(304.dp)
            ) {
                SidebarContent(
                    state = state,
                    onSelectScreen = { target ->
                        viewModel.navigate(target)
                        scope.launch { drawerState.close() }
                    },
                    onNewChat = {
                        viewModel.openNewChat()
                        scope.launch { drawerState.close() }
                    },
                    onSelectChat = { chatId ->
                        viewModel.selectConversation(chatId)
                        scope.launch { drawerState.close() }
                    },
                    onDeleteChat = viewModel::deleteConversation,
                    onEject = viewModel::ejectActiveModel
                )
            }
        }
    ) {
        Scaffold(
            containerColor = palette.background.toComposeColor(),
            snackbarHost = { SnackbarHost(snackbarHostState) },
            topBar = {
                TopHeaderBar(
                    title = when (state.screen) {
                        AppScreen.Welcome -> "Uzu"
                        AppScreen.Chat -> state.activeThread?.title ?: "Uzu"
                        AppScreen.Models -> "Models"
                        AppScreen.Settings -> "Settings"
                    },
                    palette = palette,
                    onOpenDrawer = { scope.launch { drawerState.open() } },
                    onNewChat = viewModel::openNewChat,
                    onOpenBirdGame = { viewModel.toggleBirdGame(true) }
                )
            }
        ) { innerPadding ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
            ) {
                when (state.screen) {
                    AppScreen.Welcome -> Unit
                    AppScreen.Chat -> ChatScreen(state = state, viewModel = viewModel)
                    AppScreen.Models -> ModelsScreen(state = state, viewModel = viewModel)
                    AppScreen.Settings -> SettingsScreen(state = state, viewModel = viewModel)
                }

                if (state.showBirdGame) {
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .background(Color.Black.copy(alpha = 0.45f)),
                        contentAlignment = Alignment.Center
                    ) {
                        UzuBirdGameSheet(
                            palette = palette,
                            initialBestScore = state.settings?.birdBestScore ?: 0u,
                            onBestScoreChanged = viewModel::recordBirdScore,
                            onDismiss = { viewModel.toggleBirdGame(false) }
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun TopHeaderBar(
    title: String,
    palette: FfiThemePalette,
    onOpenDrawer: () -> Unit,
    onNewChat: () -> Unit,
    onOpenBirdGame: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .statusBarsPadding()
            .height(52.dp)
            .padding(horizontal = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        IconButton(onClick = onOpenDrawer) {
            UzuCoreIcon(icon = FfiIconId.SIDEBAR, tint = palette.textPrimary.toComposeColor(), size = 20.dp)
        }
        Text(
            text = title,
            color = palette.textPrimary.toComposeColor(),
            style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.SemiBold,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier
                .weight(1f)
                .padding(horizontal = 8.dp)
                .clickable(onClick = onOpenBirdGame)
        )
        IconButton(onClick = onNewChat) {
            UzuCoreIcon(icon = FfiIconId.NEW_CHAT, tint = palette.textPrimary.toComposeColor(), size = 20.dp)
        }
    }
}

@Composable
private fun SidebarContent(
    state: UzuUiState,
    onSelectScreen: (AppScreen) -> Unit,
    onNewChat: () -> Unit,
    onSelectChat: (String) -> Unit,
    onDeleteChat: (String) -> Unit,
    onEject: () -> Unit
) {
    val palette = state.palette
    var searchQuery by remember { mutableStateOf("") }
    val filteredChats = remember(state.conversations, searchQuery) {
        if (searchQuery.isBlank()) {
            state.conversations
        } else {
            val q = searchQuery.trim()
            state.conversations.filter { it.title.contains(q, ignoreCase = true) }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = "Uzu",
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold,
                color = palette.textPrimary.toComposeColor()
            )
            OutlinedButton(
                onClick = onNewChat,
                shape = RoundedCornerShape(999.dp)
            ) {
                UzuCoreIcon(icon = FfiIconId.NEW_CHAT, tint = palette.textPrimary.toComposeColor(), size = 16.dp)
                Spacer(modifier = Modifier.width(6.dp))
                Text("New Chat", color = palette.textPrimary.toComposeColor())
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
            NavPillButton(
                label = "Chats",
                icon = FfiIconId.CHATS,
                selected = state.screen == AppScreen.Chat,
                palette = palette,
                onClick = { onSelectScreen(AppScreen.Chat) },
                modifier = Modifier.weight(1f)
            )
            NavPillButton(
                label = "Models",
                icon = FfiIconId.MODELS,
                selected = state.screen == AppScreen.Models,
                palette = palette,
                onClick = { onSelectScreen(AppScreen.Models) },
                modifier = Modifier.weight(1f)
            )
            NavPillButton(
                label = "Settings",
                icon = FfiIconId.SETTINGS,
                selected = state.screen == AppScreen.Settings,
                palette = palette,
                onClick = { onSelectScreen(AppScreen.Settings) },
                modifier = Modifier.weight(1f)
            )
        }

        OutlinedTextField(
            value = searchQuery,
            onValueChange = { searchQuery = it },
            placeholder = { Text("Search chats") },
            singleLine = true,
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        )

        LazyColumn(
            modifier = Modifier.weight(1f),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            items(filteredChats, key = { it.id }) { convo ->
                val selected = state.activeChatId == convo.id && state.screen == AppScreen.Chat
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(10.dp))
                        .background(
                            if (selected) palette.sidebarItemSelected.toComposeColor() else Color.Transparent
                        )
                        .clickable { onSelectChat(convo.id) }
                        .padding(horizontal = 10.dp, vertical = 9.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = convo.title,
                        color = palette.textPrimary.toComposeColor(),
                        style = MaterialTheme.typography.bodyMedium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(onClick = { onDeleteChat(convo.id) }, modifier = Modifier.size(24.dp)) {
                        UzuCoreIcon(icon = FfiIconId.CLOSE, tint = palette.textMuted.toComposeColor(), size = 14.dp)
                    }
                }
            }
        }

        val footer = state.footer
        if (footer != null && footer.visible) {
            Surface(
                color = palette.surfaceElevated.toComposeColor(),
                shape = RoundedCornerShape(14.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = footer.shortLabel,
                            color = palette.textPrimary.toComposeColor(),
                            style = MaterialTheme.typography.labelLarge,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = footer.status,
                            color = palette.textMuted.toComposeColor(),
                            style = MaterialTheme.typography.labelSmall
                        )
                    }
                    if (footer.canEject) {
                        IconButton(onClick = onEject) {
                            UzuCoreIcon(icon = FfiIconId.EJECT, tint = palette.textPrimary.toComposeColor(), size = 18.dp)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun NavPillButton(
    label: String,
    icon: FfiIconId,
    selected: Boolean,
    palette: FfiThemePalette,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        color = if (selected) palette.sidebarItemSelected.toComposeColor() else palette.controlFill.toComposeColor(),
        shape = RoundedCornerShape(10.dp),
        modifier = modifier
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            UzuCoreIcon(icon = icon, tint = palette.textPrimary.toComposeColor(), size = 15.dp)
            Spacer(modifier = Modifier.width(4.dp))
            Text(
                text = label,
                color = palette.textPrimary.toComposeColor(),
                style = MaterialTheme.typography.labelMedium,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun WelcomeScreen(
    palette: FfiThemePalette,
    analyticsEnabled: Boolean,
    onToggleAnalytics: (Boolean) -> Unit,
    onGetStarted: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(palette.background.toComposeColor())
            .padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        UzuCatCanvas(
            catState = FfiCatState.WELCOME,
            palette = palette,
            size = 136.dp,
            interactive = true
        )
        Spacer(modifier = Modifier.height(16.dp))
        Text(
            text = "Welcome to Uzu",
            style = MaterialTheme.typography.headlineMedium,
            fontWeight = FontWeight.SemiBold,
            color = palette.textPrimary.toComposeColor()
        )
        Spacer(modifier = Modifier.height(8.dp))
        Text(
            text = "Private, local intelligence running directly on your device with Vulkan acceleration.",
            style = MaterialTheme.typography.bodyLarge,
            color = palette.textSecondary.toComposeColor()
        )
        Spacer(modifier = Modifier.height(28.dp))
        Button(
            onClick = onGetStarted,
            colors = ButtonDefaults.buttonColors(
                containerColor = palette.primary.toComposeColor(),
                contentColor = palette.primaryContrast.toComposeColor()
            ),
            shape = RoundedCornerShape(999.dp),
            modifier = Modifier
                .widthIn(min = 220.dp)
                .height(48.dp)
        ) {
            Text("Get started", style = MaterialTheme.typography.titleSmall)
        }
        Spacer(modifier = Modifier.height(14.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Checkbox(checked = analyticsEnabled, onCheckedChange = onToggleAnalytics)
            Text(
                text = "Share anonymous usage data",
                style = MaterialTheme.typography.bodySmall,
                color = palette.textMuted.toComposeColor()
            )
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ChatScreen(
    state: UzuUiState,
    viewModel: UzuViewModel
) {
    val palette = state.palette
    val context = LocalContext.current
    var draft by remember { mutableStateOf("") }
    var showModelSheet by remember { mutableStateOf(false) }
    var showOptionsSheet by remember { mutableStateOf(false) }

    val filePicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            runCatching {
                context.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            var name = uri.lastPathSegment ?: "attachment"
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) name = cursor.getString(idx) ?: name
                }
            }
            viewModel.attachUri(uri, name)
        }
    }

    val thread = state.activeThread
    val readyModels = state.catalog?.rows?.filter { it.isReady }.orEmpty()
    val activeModel = state.catalog?.rows?.firstOrNull { it.repoId == state.selectedModelRepoId }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .imePadding()
            .navigationBarsPadding()
    ) {
        if (thread == null && state.liveStream == null) {
            Column(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .padding(24.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                UzuCatCanvas(
                    catState = if (readyModels.isEmpty()) FfiCatState.RESTING else FfiCatState.READY,
                    palette = palette,
                    size = 116.dp
                )
                Spacer(modifier = Modifier.height(14.dp))
                val greeting = state.greeting
                Text(
                    text = greeting?.title ?: "Ready when you are",
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.SemiBold,
                    color = palette.textPrimary.toComposeColor()
                )
                Spacer(modifier = Modifier.height(6.dp))
                Text(
                    text = if (readyModels.isEmpty()) {
                        "Download a local model in the Models tab to begin."
                    } else {
                        greeting?.subtitle ?: "Everything runs privately on this device."
                    },
                    style = MaterialTheme.typography.bodyMedium,
                    color = palette.textSecondary.toComposeColor()
                )
                if (readyModels.isEmpty()) {
                    Spacer(modifier = Modifier.height(16.dp))
                    Button(onClick = { viewModel.navigate(AppScreen.Models) }, shape = RoundedCornerShape(999.dp)) {
                        Text("Browse Models")
                    }
                }
            }
        } else {
            LazyColumn(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                items(thread?.messages.orEmpty(), key = { it.id }) { message ->
                    MessageRowCard(
                        message = message,
                        palette = palette,
                        onSelectVersion = { idx -> viewModel.selectMessageVersion(message.id, idx) },
                        onRegenerate = { viewModel.regenerateLastResponse(message.id) }
                    )
                }

                val live = state.liveStream
                if (live != null && live.chatId == state.activeChatId) {
                    item(key = "live-stream") {
                        LiveStreamCard(live = live, palette = palette)
                    }
                }
                item { Spacer(modifier = Modifier.height(8.dp)) }
            }
        }

        // Floating pill composer matching mirai-gui layout
        Surface(
            color = palette.surfaceElevated.toComposeColor(),
            shape = RoundedCornerShape(24.dp),
            tonalElevation = 2.dp,
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp)
                .border(1.dp, palette.borderDefault.toComposeColor(), RoundedCornerShape(24.dp))
        ) {
            Column(modifier = Modifier.padding(10.dp)) {
                if (state.pendingAttachments.isNotEmpty()) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState())
                            .padding(bottom = 6.dp),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        for (att in state.pendingAttachments) {
                            FilterChip(
                                selected = true,
                                onClick = { viewModel.removeAttachment(att.hash) },
                                label = { Text("${att.label} ×", maxLines = 1) }
                            )
                        }
                    }
                }

                TextField(
                    value = draft,
                    onValueChange = { draft = it },
                    placeholder = { Text("Ask anything...", color = palette.textMuted.toComposeColor()) },
                    colors = TextFieldDefaults.colors(
                        focusedContainerColor = Color.Transparent,
                        unfocusedContainerColor = Color.Transparent,
                        focusedIndicatorColor = Color.Transparent,
                        unfocusedIndicatorColor = Color.Transparent,
                        focusedTextColor = palette.textPrimary.toComposeColor(),
                        unfocusedTextColor = palette.textPrimary.toComposeColor()
                    ),
                    maxLines = 6,
                    modifier = Modifier.fillMaxWidth()
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        IconButton(onClick = { filePicker.launch(arrayOf("text/*", "image/*", "application/json")) }) {
                            UzuCoreIcon(icon = FfiIconId.PLUS, tint = palette.textSecondary.toComposeColor(), size = 18.dp)
                        }
                        Surface(
                            onClick = { showModelSheet = true },
                            color = palette.controlFill.toComposeColor(),
                            shape = RoundedCornerShape(999.dp)
                        ) {
                            Text(
                                text = activeModel?.shortName ?: "Select model",
                                color = palette.textPrimary.toComposeColor(),
                                style = MaterialTheme.typography.labelMedium,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier
                                    .widthIn(max = 160.dp)
                                    .padding(horizontal = 10.dp, vertical = 6.dp)
                            )
                        }
                        IconButton(onClick = { showOptionsSheet = true }) {
                            UzuCoreIcon(icon = FfiIconId.ZAP, tint = palette.textSecondary.toComposeColor(), size = 17.dp)
                        }
                    }

                    val isGenerating = state.activeRunId != null
                    Surface(
                        onClick = {
                            if (isGenerating) {
                                viewModel.stopGeneration()
                            } else {
                                val textToSend = draft
                                draft = ""
                                viewModel.sendMessage(textToSend)
                            }
                        },
                        color = palette.primary.toComposeColor(),
                        shape = CircleShape,
                        modifier = Modifier.size(38.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            UzuCoreIcon(
                                icon = if (isGenerating) FfiIconId.STOP_SQUARE else FfiIconId.ARROW_UP,
                                tint = palette.primaryContrast.toComposeColor(),
                                size = 18.dp
                            )
                        }
                    }
                }
            }
        }
    }

    if (showModelSheet) {
        ModalBottomSheet(onDismissRequest = { showModelSheet = false }) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text("Select Model", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                val models = state.catalog?.rows.orEmpty()
                if (models.isEmpty()) {
                    Text("No models loaded yet.")
                } else {
                    models.forEach { model ->
                        Surface(
                            onClick = {
                                if (model.isReady) {
                                    viewModel.selectModel(model.repoId)
                                    showModelSheet = false
                                }
                            },
                            color = if (model.repoId == state.selectedModelRepoId) {
                                palette.sidebarItemSelected.toComposeColor()
                            } else {
                                palette.surfaceSecondary.toComposeColor()
                            },
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Row(
                                modifier = Modifier.padding(12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(model.shortName, fontWeight = FontWeight.Medium)
                                    Text(
                                        text = listOfNotNull(model.variantBadge, model.sizeLabel).joinToString(" • "),
                                        style = MaterialTheme.typography.labelSmall,
                                        color = palette.textMuted.toComposeColor()
                                    )
                                }
                                Text(
                                    text = if (model.isReady) "Ready" else "Not downloaded",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = if (model.isReady) palette.successStrong.toComposeColor() else palette.textMuted.toComposeColor()
                                )
                            }
                        }
                    }
                }
                Spacer(modifier = Modifier.height(12.dp))
            }
        }
    }

    if (showOptionsSheet) {
        ModalBottomSheet(onDismissRequest = { showOptionsSheet = false }) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Text("Thinking & Sampling", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                when (val support = activeModel?.reasoning) {
                    is FfiReasoningSupport.Levels -> {
                        Text("Reasoning Effort", style = MaterialTheme.typography.labelLarge)
                        Row(modifier = Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            support.efforts.forEach { effort ->
                                FilterChip(
                                    selected = state.selectedEffort == effort,
                                    onClick = { viewModel.selectEffort(effort) },
                                    label = { Text(effort.name.lowercase().replaceFirstChar { it.uppercase() }) }
                                )
                            }
                        }
                    }
                    is FfiReasoningSupport.Toggle -> {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("Enable Thinking")
                            Switch(
                                checked = state.selectedEffort != FfiReasoningEffort.DISABLED,
                                onCheckedChange = { enabled ->
                                    viewModel.selectEffort(if (enabled) FfiReasoningEffort.DEFAULT else FfiReasoningEffort.DISABLED)
                                }
                            )
                        }
                    }
                    else -> Unit
                }

                Text("Sampling Mode", style = MaterialTheme.typography.labelLarge)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FilterChip(
                        selected = state.selectedSampling is FfiSamplingPolicy.Default,
                        onClick = { viewModel.selectSampling(FfiSamplingPolicy.Default) },
                        label = { Text("Default") }
                    )
                    FilterChip(
                        selected = state.selectedSampling is FfiSamplingPolicy.Greedy,
                        onClick = { viewModel.selectSampling(FfiSamplingPolicy.Greedy) },
                        label = { Text("Precise") }
                    )
                    FilterChip(
                        selected = state.selectedSampling is FfiSamplingPolicy.Stochastic,
                        onClick = {
                            viewModel.selectSampling(
                                FfiSamplingPolicy.Stochastic(
                                    temperature = 0.8,
                                    topK = 40L,
                                    topP = 0.95,
                                    minP = null,
                                    repetitionPenalty = null,
                                    suffixRepetitionLength = null
                                )
                            )
                        },
                        label = { Text("Creative") }
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text("Built-in Tools (Date, Chart, Naming)")
                    Switch(checked = state.enableTools, onCheckedChange = viewModel::toggleTools)
                }
                Spacer(modifier = Modifier.height(12.dp))
            }
        }
    }
}

@Composable
private fun MessageRowCard(
    message: FfiMessageRowViewModel,
    palette: FfiThemePalette,
    onSelectVersion: (ULong) -> Unit,
    onRegenerate: () -> Unit
) {
    if (message.sender == FfiMessageSender.USER) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
            Surface(
                color = palette.userBubble.toComposeColor(),
                shape = RoundedCornerShape(18.dp),
                modifier = Modifier.widthIn(max = 310.dp)
            ) {
                Text(
                    text = message.text,
                    color = palette.userBubbleText.toComposeColor(),
                    style = MaterialTheme.typography.bodyLarge,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp)
                )
            }
        }
        return
    }

    var reasoningExpanded by remember { mutableStateOf(false) }

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        val reasoning = message.reasoningText
        if (!reasoning.isNullOrBlank()) {
            Surface(
                onClick = { reasoningExpanded = !reasoningExpanded },
                color = palette.surfaceSecondary.toComposeColor(),
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(10.dp)) {
                    Text(
                        text = if (reasoningExpanded) "Reasoning (hide)" else "Reasoning (show)",
                        style = MaterialTheme.typography.labelMedium,
                        color = palette.textSecondary.toComposeColor(),
                        fontWeight = FontWeight.Medium
                    )
                    if (reasoningExpanded) {
                        Spacer(modifier = Modifier.height(6.dp))
                        Text(
                            text = reasoning,
                            style = MaterialTheme.typography.bodySmall,
                            color = palette.textSecondary.toComposeColor()
                        )
                    }
                }
            }
        }

        message.transcript.forEach { item ->
            when (item) {
                is FfiTranscriptItem.Chart -> ChartCanvasCard(spec = item.chart, palette = palette)
                is FfiTranscriptItem.ToolCall -> Surface(
                    color = palette.surfaceSoft.toComposeColor(),
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Text(
                        text = "Tool: ${item.name} (${if (item.failed) "failed" else if (item.called) "done" else "running"})",
                        style = MaterialTheme.typography.labelSmall,
                        color = palette.textMuted.toComposeColor(),
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                    )
                }
                else -> Unit
            }
        }

        if (message.text.isNotEmpty()) {
            MarkdownDocumentView(documentJson = message.documentJson, fallbackText = message.text, palette = palette)
        }

        if (message.error != null) {
            Text(
                text = message.error!!,
                color = palette.danger.toComposeColor(),
                style = MaterialTheme.typography.bodySmall
            )
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            val stats = message.stats
            val statsText = if (stats != null) {
                String.format("%.1f tok/s • %d tok", stats.generateStats.tokensPerSecond, stats.totalStats.tokensCountOutput.toInt())
            } else {
                ""
            }
            Text(
                text = statsText,
                style = MaterialTheme.typography.labelSmall,
                color = palette.textMuted.toComposeColor()
            )
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                if (message.versionCount > 1uL) {
                    TextButton(
                        enabled = message.versionIndex > 0uL,
                        onClick = { onSelectVersion(message.versionIndex - 1uL) }
                    ) { Text("<") }
                    Text(
                        text = "${message.versionIndex + 1uL}/${message.versionCount}",
                        style = MaterialTheme.typography.labelSmall,
                        color = palette.textMuted.toComposeColor()
                    )
                    TextButton(
                        enabled = message.versionIndex + 1uL < message.versionCount,
                        onClick = { onSelectVersion(message.versionIndex + 1uL) }
                    ) { Text(">") }
                }
                IconButton(onClick = onRegenerate, modifier = Modifier.size(26.dp)) {
                    UzuCoreIcon(icon = FfiIconId.ROTATE_CW, tint = palette.textMuted.toComposeColor(), size = 14.dp)
                }
            }
        }
    }
}

@Composable
private fun LiveStreamCard(live: LiveStreamState, palette: FfiThemePalette) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.fillMaxWidth()) {
        live.items.forEach { item ->
            when (item) {
                is FfiTranscriptItem.Thinking -> Surface(
                    color = palette.surfaceSecondary.toComposeColor(),
                    shape = RoundedCornerShape(10.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        text = item.text,
                        style = MaterialTheme.typography.bodySmall,
                        color = palette.textSecondary.toComposeColor(),
                        modifier = Modifier.padding(10.dp)
                    )
                }
                is FfiTranscriptItem.Text -> Text(
                    text = item.text,
                    style = MaterialTheme.typography.bodyLarge,
                    color = palette.textPrimary.toComposeColor()
                )
                is FfiTranscriptItem.Chart -> ChartCanvasCard(spec = item.chart, palette = palette)
                is FfiTranscriptItem.ToolCall -> Text(
                    text = "Running ${item.name}...",
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.textMuted.toComposeColor()
                )
            }
        }
        if (live.items.isEmpty() && live.text.isNotEmpty()) {
            Text(
                text = live.text,
                style = MaterialTheme.typography.bodyLarge,
                color = palette.textPrimary.toComposeColor()
            )
        }
    }
}

@Composable
private fun MarkdownDocumentView(documentJson: String, fallbackText: String, palette: FfiThemePalette) {
    val root = remember(documentJson) {
        runCatching { Json.parseToJsonElement(documentJson).jsonObject }.getOrNull()
    }
    val blocks = root?.get("blocks")?.let { it as? JsonArray }
    if (blocks == null || blocks.isEmpty()) {
        Text(
            text = fallbackText,
            style = MaterialTheme.typography.bodyLarge,
            color = palette.textPrimary.toComposeColor()
        )
        return
    }

    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        blocks.forEach { elem ->
            val obj = elem.jsonObject
            val kind = obj["kind"]?.jsonPrimitive?.contentOrNull
            when (kind) {
                "heading" -> {
                    val level = obj["level"]?.jsonPrimitive?.intOrNull ?: 2
                    val text = extractInlineText(obj["spans"])
                    val style = if (level <= 1) MaterialTheme.typography.titleLarge else MaterialTheme.typography.titleMedium
                    Text(text = text, style = style, fontWeight = FontWeight.SemiBold, color = palette.textPrimary.toComposeColor())
                }
                "codeBlock" -> {
                    val code = obj["code"]?.jsonPrimitive?.contentOrNull.orEmpty()
                    val lang = obj["language"]?.jsonPrimitive?.contentOrNull
                    Surface(
                        color = palette.surfaceSoft.toComposeColor(),
                        shape = RoundedCornerShape(10.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(modifier = Modifier.padding(10.dp)) {
                            if (!lang.isNullOrBlank()) {
                                Text(lang, style = MaterialTheme.typography.labelSmall, color = palette.textMuted.toComposeColor())
                                Spacer(modifier = Modifier.height(4.dp))
                            }
                            Text(
                                text = code,
                                fontFamily = FontFamily.Monospace,
                                style = MaterialTheme.typography.bodySmall,
                                color = palette.textPrimary.toComposeColor()
                            )
                        }
                    }
                }
                "mathBlock" -> {
                    val latex = obj["latex"]?.jsonPrimitive?.contentOrNull.orEmpty()
                    Surface(
                        color = palette.surfaceSoft.toComposeColor(),
                        shape = RoundedCornerShape(10.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            text = latex,
                            fontFamily = FontFamily.Monospace,
                            style = MaterialTheme.typography.bodyMedium,
                            color = palette.textPrimary.toComposeColor(),
                            modifier = Modifier.padding(10.dp)
                        )
                    }
                }
                "list" -> {
                    val ordered = obj["ordered"]?.jsonPrimitive?.contentOrNull == "true"
                    val listItems = obj["items"]?.jsonArray.orEmpty()
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp), modifier = Modifier.padding(start = 8.dp)) {
                        listItems.forEachIndexed { idx, item ->
                            val itemObj = item.jsonObject
                            val prefix = if (ordered) "${idx + 1}." else "•"
                            val text = extractInlineText(itemObj["spans"])
                            Text(
                                text = "$prefix $text",
                                style = MaterialTheme.typography.bodyLarge,
                                color = palette.textPrimary.toComposeColor()
                            )
                        }
                    }
                }
                "thematicBreak" -> HorizontalDivider(color = palette.borderDefault.toComposeColor())
                else -> {
                    val text = extractInlineText(obj["spans"])
                    if (text.isNotEmpty()) {
                        Text(
                            text = text,
                            style = MaterialTheme.typography.bodyLarge,
                            color = palette.textPrimary.toComposeColor()
                        )
                    }
                }
            }
        }
    }
}

private fun extractInlineText(spansElem: JsonElement?): String {
    val arr = spansElem as? JsonArray ?: return ""
    return buildString {
        arr.forEach { elem ->
            val obj = elem as? JsonObject ?: return@forEach
            val text = obj["text"]?.jsonPrimitive?.contentOrNull
                ?: obj["code"]?.jsonPrimitive?.contentOrNull
                ?: obj["latex"]?.jsonPrimitive?.contentOrNull
                ?: obj["label"]?.jsonPrimitive?.contentOrNull
            if (text != null) append(text)
        }
    }
}

@Composable
private fun ChartCanvasCard(spec: FfiChartSpec, palette: FfiThemePalette) {
    val seriesColors = palette.chartSeries.map { it.toComposeColor() }
    Surface(
        color = palette.surfaceElevated.toComposeColor(),
        shape = RoundedCornerShape(14.dp),
        modifier = Modifier
            .fillMaxWidth()
            .border(1.dp, palette.borderDefault.toComposeColor(), RoundedCornerShape(14.dp))
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(spec.title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold, color = palette.textPrimary.toComposeColor())
            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(180.dp)
            ) {
                val values = spec.datasets.firstOrNull()?.data.orEmpty().map { datum ->
                    when (datum) {
                        is FfiChartDatum.Number -> datum.value.toFloat()
                        is FfiChartDatum.Point -> datum.point.y.toFloat()
                    }
                }
                if (values.isEmpty()) return@Canvas
                val maxVal = (values.maxOrNull() ?: 1f).coerceAtLeast(1f)
                when (spec.kind) {
                    FfiChartType.PIE,
                    FfiChartType.DOUGHNUT,
                    FfiChartType.POLAR_AREA -> {
                        val total = values.sumOf { it.toDouble() }.toFloat().coerceAtLeast(1f)
                        val diameter = min(size.width, size.height) * 0.85f
                        val topLeft = Offset((size.width - diameter) / 2f, (size.height - diameter) / 2f)
                        var startAngle = -90f
                        values.forEachIndexed { idx, v ->
                            val sweep = (v / total) * 360f
                            drawArc(
                                color = seriesColors[idx % seriesColors.size],
                                startAngle = startAngle,
                                sweepAngle = sweep,
                                useCenter = true,
                                topLeft = topLeft,
                                size = Size(diameter, diameter)
                            )
                            startAngle += sweep
                        }
                    }
                    FfiChartType.LINE -> {
                        val stepX = if (values.size > 1) size.width / (values.size - 1) else size.width
                        val lineColor = seriesColors.first()
                        for (i in 0 until values.size - 1) {
                            val p1 = Offset(i * stepX, size.height * (1f - (values[i] / maxVal).coerceIn(0f, 1f)))
                            val p2 = Offset((i + 1) * stepX, size.height * (1f - (values[i + 1] / maxVal).coerceIn(0f, 1f)))
                            drawLine(color = lineColor, start = p1, end = p2, strokeWidth = 5f, cap = StrokeCap.Round)
                        }
                    }
                    else -> {
                        val slot = size.width / values.size.coerceAtLeast(1)
                        val barW = slot * 0.58f
                        values.forEachIndexed { idx, v ->
                            val frac = (v / maxVal).coerceIn(0f, 1f)
                            val h = size.height * frac
                            drawRect(
                                color = seriesColors[idx % seriesColors.size],
                                topLeft = Offset(idx * slot + (slot - barW) / 2f, size.height - h),
                                size = Size(barW, h)
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ModelsScreen(
    state: UzuUiState,
    viewModel: UzuViewModel
) {
    val palette = state.palette
    var query by remember { mutableStateOf("") }
    val rows = remember(state.catalog, query) {
        val all = state.catalog?.rows.orEmpty()
        if (query.isBlank()) all else all.filter {
            it.name.contains(query, ignoreCase = true) || it.familyName.contains(query, ignoreCase = true)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .navigationBarsPadding()
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(
                value = query,
                onValueChange = { query = it },
                placeholder = { Text("Search models") },
                singleLine = true,
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.weight(1f)
            )
            IconButton(onClick = viewModel::refreshCatalog) {
                UzuCoreIcon(icon = FfiIconId.ROTATE_CW, tint = palette.textPrimary.toComposeColor(), size = 20.dp)
            }
        }

        LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            items(rows, key = { it.identifier }) { row ->
                ModelCatalogCard(
                    row = row,
                    isSelected = row.repoId == state.selectedModelRepoId,
                    palette = palette,
                    onSelect = { viewModel.selectModel(row.repoId) },
                    onDownload = { viewModel.triggerDownloadCommand(row.repoId, FfiDownloadCommand.RESUME) },
                    onPause = { viewModel.triggerDownloadCommand(row.repoId, FfiDownloadCommand.PAUSE) },
                    onDelete = { viewModel.triggerDownloadCommand(row.repoId, FfiDownloadCommand.DELETE) }
                )
            }
        }
    }
}

@Composable
private fun ModelCatalogCard(
    row: FfiCatalogModelRowViewModel,
    isSelected: Boolean,
    palette: FfiThemePalette,
    onSelect: () -> Unit,
    onDownload: () -> Unit,
    onPause: () -> Unit,
    onDelete: () -> Unit
) {
    Surface(
        onClick = { if (row.isReady) onSelect() },
        color = palette.surfaceElevated.toComposeColor(),
        shape = RoundedCornerShape(14.dp),
        modifier = Modifier
            .fillMaxWidth()
            .border(
                width = if (isSelected) 1.5.dp else 1.dp,
                color = if (isSelected) palette.primary.toComposeColor() else palette.borderDefault.toComposeColor(),
                shape = RoundedCornerShape(14.dp)
            )
    ) {
        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(row.shortName, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold, color = palette.textPrimary.toComposeColor())
                    Text(
                        text = listOfNotNull(row.vendor, row.variantBadge, row.sizeLabel).joinToString(" • "),
                        style = MaterialTheme.typography.labelSmall,
                        color = palette.textMuted.toComposeColor()
                    )
                }
                when (row.downloadPhase) {
                    FfiDownloadPhase.DOWNLOADED -> {
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                            UzuCoreIcon(icon = FfiIconId.CIRCLE_CHECK, tint = palette.successStrong.toComposeColor(), size = 18.dp)
                            if (row.isDownloadable) {
                                IconButton(onClick = onDelete, modifier = Modifier.size(28.dp)) {
                                    UzuCoreIcon(icon = FfiIconId.CLOSE, tint = palette.textMuted.toComposeColor(), size = 16.dp)
                                }
                            }
                        }
                    }
                    FfiDownloadPhase.DOWNLOADING,
                    FfiDownloadPhase.INITIALIZING -> {
                        IconButton(onClick = onPause) {
                            UzuCoreIcon(icon = FfiIconId.PAUSE, tint = palette.progress.toComposeColor(), size = 18.dp)
                        }
                    }
                    else -> {
                        IconButton(onClick = onDownload) {
                            UzuCoreIcon(icon = FfiIconId.DOWNLOAD, tint = palette.primary.toComposeColor(), size = 18.dp)
                        }
                    }
                }
            }

            if (row.downloadPhase == FfiDownloadPhase.DOWNLOADING || row.downloadPhase == FfiDownloadPhase.PAUSED) {
                val progress = if (row.totalBytes > 0uL) {
                    (row.downloadedBytes.toFloat() / row.totalBytes.toFloat()).coerceIn(0f, 1f)
                } else {
                    0f
                }
                LinearProgressIndicator(
                    progress = { progress },
                    color = palette.progress.toComposeColor(),
                    modifier = Modifier.fillMaxWidth()
                )
            }
            if (row.downloadError != null) {
                Text(row.downloadError!!, style = MaterialTheme.typography.labelSmall, color = palette.danger.toComposeColor())
            }
        }
    }
}

@Composable
private fun SettingsScreen(
    state: UzuUiState,
    viewModel: UzuViewModel
) {
    val palette = state.palette
    val settings = state.settings
    var instructions by remember(settings?.globalInstructions) {
        mutableStateOf(settings?.globalInstructions.orEmpty())
    }
    var showCleanupConfirm by remember { mutableStateOf(false) }

    val zipExporter = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
        if (uri != null) viewModel.exportAllChatsZipToUri(uri)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .navigationBarsPadding()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Text("Appearance", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold, color = palette.textPrimary.toComposeColor())
        val modes = listOf(FfiThemeMode.SYSTEM to "System", FfiThemeMode.LIGHT to "Light", FfiThemeMode.DARK to "Dark")
        SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
            modes.forEachIndexed { idx, (mode, label) ->
                SegmentedButton(
                    selected = settings?.theme == mode,
                    onClick = { viewModel.setTheme(mode) },
                    shape = SegmentedButtonDefaults.itemShape(idx, modes.size)
                ) {
                    Text(label)
                }
            }
        }

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Column(modifier = Modifier.weight(1f)) {
                Text("Share anonymous usage analytics", color = palette.textPrimary.toComposeColor())
                Text("Never collects chat content or file paths", style = MaterialTheme.typography.labelSmall, color = palette.textMuted.toComposeColor())
            }
            Switch(checked = settings?.analyticsEnabled == true, onCheckedChange = viewModel::setAnalyticsEnabled)
        }

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Column(modifier = Modifier.weight(1f)) {
                Text("Auto-eject idle models", color = palette.textPrimary.toComposeColor())
                Text("Timeout: ${(settings?.autoEjectMinutes ?: 15.0).toInt()} min", style = MaterialTheme.typography.labelSmall, color = palette.textMuted.toComposeColor())
            }
            Switch(
                checked = settings?.autoEjectEnabled == true,
                onCheckedChange = { enabled -> viewModel.setAutoEject(enabled, settings?.autoEjectMinutes ?: 15.0) }
            )
        }

        Text("Global System Instructions", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold, color = palette.textPrimary.toComposeColor())
        OutlinedTextField(
            value = instructions,
            onValueChange = { instructions = it },
            minLines = 3,
            maxLines = 6,
            modifier = Modifier.fillMaxWidth()
        )
        Button(onClick = { viewModel.saveGlobalInstructions(instructions) }) {
            Text("Save Instructions")
        }

        HorizontalDivider(color = palette.borderDefault.toComposeColor())
        Text("Storage & Export", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold, color = palette.textPrimary.toComposeColor())
        val preview = state.cleanupPreview
        if (preview != null) {
            Text(
                text = "Chats: ${preview.dialogs.count} • Models: ${preview.models.count} • Logs: ${preview.logsSizeBytes / 1024uL} KB",
                style = MaterialTheme.typography.bodySmall,
                color = palette.textSecondary.toComposeColor()
            )
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { zipExporter.launch("uzu-chats.zip") }) {
                Text("Export Chats ZIP")
            }
            OutlinedButton(onClick = { showCleanupConfirm = true }) {
                Text("Clear Cached Data")
            }
        }
    }

    if (showCleanupConfirm) {
        AlertDialog(
            onDismissRequest = { showCleanupConfirm = false },
            title = { Text("Clear Uzu Data") },
            text = { Text("Delete saved chats, downloaded models (excluding active resident model), and logs?") },
            confirmButton = {
                TextButton(onClick = {
                    showCleanupConfirm = false
                    viewModel.runCleanup(listOf(FfiCleanupCategory.DIALOGS, FfiCleanupCategory.MODELS, FfiCleanupCategory.LOGS))
                }) { Text("Clear", color = palette.danger.toComposeColor()) }
            },
            dismissButton = {
                TextButton(onClick = { showCleanupConfirm = false }) { Text("Cancel") }
            }
        )
    }
}
