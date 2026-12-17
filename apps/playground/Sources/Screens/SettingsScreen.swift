import ComposableArchitecture
import SwiftUI

#if DEBUG
    import FirebaseCrashlytics
#endif

/// The top level only says where things are: a share card, then one row per page.
struct SettingsScreen: View {
    let store: StoreOf<Settings>

    @State private var sharing = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    ShareCard { sharing = true }
                }
                .settingsRows()

                Section {
                    NavigationLink { ModelsScreen(store: store.scope(state: \.models, action: \.models)) } label: {
                        SettingsRow("Models", icon: .models, value: store.models.engine.model(store.models.selectedModelID)?.family)
                    }
                    NavigationLink { ChatSettingsScreen(store: store) } label: {
                        SettingsRow("Chats", icon: .chats, value: store.conversations.count.formatted())
                    }
                    NavigationLink { PrivacyScreen() } label: {
                        SettingsRow("Privacy", icon: .privacy)
                    }
                }
                .settingsRows()

                Section {
                    NavigationLink {
                        DeveloperScreen(store: store)
                    } label: {
                        SettingsRow("Developer", icon: .developer, value: store.demoEngine ? "Demo" : nil)
                    }
                    NavigationLink { AboutScreen() } label: {
                        SettingsRow("About", icon: .info)
                    }
                }
                .settingsRows()
            }
            .settingsPage("Settings")
            .navigationDestination(isPresented: $sharing) { ShareScreen() }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { CloseButton() }
            }
        }
        .presentationDragIndicator(.visible)
    }
}

/// The one ask on the page, as ChatGPT puts its plan up top: tell a friend.
private struct ShareCard: View {
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 14) {
                UzuCat(mood: .happy, size: 44, animated: false)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Share uzu")
                        .font(.headline)
                        .foregroundStyle(Color.textPrimary)
                    Text("Send it to a friend")
                        .font(.subheadline)
                        .foregroundStyle(Color.textMuted)
                }
                Spacer(minLength: 8)
                Text("Share")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(Color.surface)
                    .padding(.horizontal, 16)
                    .frame(height: 34)
                    .background(Color.textPrimary, in: .capsule)
            }
            .padding(.vertical, 6)
            .contentShape(.rect)
        }
        .buttonStyle(.pressable)
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Share uzu")
        .accessibilityHint("Send a friend a link to the app")
    }
}

// MARK: - Chats

struct ChatSettingsScreen: View {
    let store: StoreOf<Settings>
    @State private var confirmingDelete = false

    var body: some View {
        Form {
            Section {
                Toggle("Think before answering", isOn: Binding(get: { store.thinkingEnabled }, set: { store.send(.thinkingToggled($0)) }))
            } footer: {
                Text("Thinking models show their reasoning first.")
            }
            .settingsRows()

            Section {
                Button("Delete All Chats", role: .destructive) { confirmingDelete = true }
                    .disabled(store.conversations.isEmpty)
            } footer: {
                Text(store.conversations.isEmpty
                     ? "No chats on this iPhone."
                     : "\(store.conversations.count) chats, saved only on this iPhone.")
            }
            .settingsRows()
        }
        .settingsPage("Chats")
        .confirmationDialog("Delete all chats?", isPresented: $confirmingDelete, titleVisibility: .visible) {
            Button("Delete All Chats", role: .destructive) { store.send(.deleteAllConfirmed) }
        } message: {
            Text("They can't be brought back.")
        }
        .sensoryFeedback(.success, trigger: store.conversations.isEmpty) { old, new in !old && new }
    }
}

// MARK: - Privacy

struct PrivacyScreen: View {
    var body: some View {
        Form {
            Section {
                SettingsHero(
                    mood: .onDevice,
                    title: "Stays on your iPhone",
                    text: "What you type never leaves this iPhone.")
            }

            Section {
                fact(.chats, "Chats are saved only here", "Deleting the app deletes them")
                fact(.models, "Models run offline", "Internet only to download a model")
                fact(.voice, "Dictation stays on device", "Voice becomes text on this iPhone")
                fact(.info, "Crash reports", "Sent to us, never with your chats")
            }
            .settingsRows()
        }
        .settingsPage("Privacy")
    }

    private func fact(_ icon: AppIcon, _ title: String, _ detail: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 14) {
            Icon(icon, size: 22)
                .foregroundStyle(Color.textPrimary)
                .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 5 }
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .foregroundStyle(Color.textPrimary)
                Text(detail)
                    .font(.subheadline)
                    .foregroundStyle(Color.textMuted)
            }
        }
        .padding(.vertical, 4)
        .accessibilityElement(children: .combine)
    }
}

// MARK: - Developer

/// The demo engine and the tools for recording the app.
struct DeveloperScreen: View {
    let store: StoreOf<Settings>
    @State private var confirmingSamples = false
    @State private var samplesLoaded = 0

    var body: some View {
        Form {
            Section {
                Toggle("Demo engine", isOn: Binding(get: { store.demoEngine }, set: { store.send(.demoEngineToggled($0)) }))
            } footer: {
                Text("Scripted answers and instant downloads.")
            }
            .settingsRows()

            Section {
                Button("Replay Launch Animation") { store.send(.replayLaunchTapped) }
                    .foregroundStyle(Color.textPrimary)
                Button("Load Sample Chats") { confirmingSamples = true }
                    .foregroundStyle(Color.textPrimary)
            } header: {
                Text("Recording")
            } footer: {
                Text("Sample chats and the launch, for recordings.")
            }
            .settingsRows()

            #if DEBUG
                Section("Debug") {
                    Button("Test Crashlytics", role: .destructive) {
                        Crashlytics.crashlytics().log("User triggered test crash")
                        fatalError("Test crash triggered from Settings")
                    }
                }
                .settingsRows()
            #endif
        }
        .settingsPage("Developer")
        .confirmationDialog("Replace all chats with samples?", isPresented: $confirmingSamples, titleVisibility: .visible) {
            Button("Replace Chats", role: .destructive) {
                store.send(.samplesConfirmed)
                samplesLoaded += 1
            }
        } message: {
            Text("Your chats are replaced by seven examples.")
        }
        .sensoryFeedback(.success, trigger: samplesLoaded)
    }
}

enum AppSettings {
    /// The simulator can't run real models usefully, so it starts in demo mode.
    static var demoEngineDefault: Bool {
        #if targetEnvironment(simulator)
            true
        #else
            false
        #endif
    }

    static var version: String {
        let info = Bundle.main.infoDictionary
        let short = info?["CFBundleShortVersionString"] as? String ?? "?"
        let build = info?["CFBundleVersion"] as? String ?? "?"
        return "\(short) (\(build))"
    }
}
