import SwiftUI

/// Who makes uzu, and where to find them: the Mac app's About, on iPhone.
/// Pushed from Settings, or in its own sheet from the sidebar.
struct AboutScreen: View {
    private static let connect: [Link] = [
        Link("Website", "https://trymirai.com/"),
        Link("About us", "https://trymirai.com/about-us"),
        Link("GitHub", "https://github.com/trymirai"),
        Link("Hugging Face", "https://huggingface.co/trymirai"),
        Link("Discord", "https://discord.gg/trymirai"),
    ]

    private static let more: [Link] = [
        Link("Metrics", "https://trymirai.com/metrics", "uzu vs MLX, MTPLX and llama.cpp"),
        Link("Models", "https://trymirai.com/models", "25 checkpoints with benchmarks"),
        Link("Command-line interface", "https://github.com/trymirai/uzu#cli", "Chat in Terminal or run a server"),
        Link("Rust inference engine", "https://github.com/trymirai/uzu", "Runs models on their own hardware"),
        Link("Careers", "https://trymirai.com/careers", "Explore open positions"),
    ]

    private static let legal: [Link] = [
        Link("Terms of Service", "https://artifacts.trymirai.com/legal/Mirai_Tech_Terms_of_Use.pdf"),
        Link("Privacy Policy", "https://artifacts.trymirai.com/legal/Mirai_Tech_Privacy_Policy.pdf"),
    ]

    var body: some View {
        Form {
            Section {
                VStack(spacing: 12) {
                    UzuCat(mood: .hello, size: SplashView.catSize)
                    // The Mac app's line in full.
                    Text("Built by a small, senior team building the full on-device stack to achieve realtime local intelligence.")
                        .font(.body.weight(.medium))
                        .foregroundStyle(Color.textPrimary)
                        .multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, 16)
                    SwiftUI.Link(destination: URL(string: "https://x.com/trymirai")!) {
                        GlassLabel(title: "Connect with us on X")
                    }
                    .padding(.top, 4)
                }
                .frame(maxWidth: .infinity)
                .listRowBackground(Color.clear)
                .listRowInsets(EdgeInsets(top: 8, leading: 0, bottom: 0, trailing: 0))
            }

            section("Connect", Self.connect)
            section("More from Mirai Labs", Self.more)
            section("Legal", Self.legal, footer: "Version \(AppSettings.version)")
        }
        .contentMargins(.top, 0, for: .scrollContent)
        .settingsPage("About")
    }

    private func section(_ title: String, _ links: [Link], footer: String? = nil) -> some View {
        Section {
            ForEach(links, id: \.url) { link in
                ExternalRow(title: link.title, url: link.url, detail: link.detail)
            }
        } header: {
            Text(title)
        } footer: {
            if let footer {
                Text(footer)
                    .monospacedDigit()
                    .frame(maxWidth: .infinity)
                    .padding(.top, 16)
            }
        }
        .settingsRows()
    }

    private struct Link {
        let title: String
        let url: String
        let detail: String?

        init(_ title: String, _ url: String, _ detail: String? = nil) {
            self.title = title
            self.url = url
            self.detail = detail
        }
    }
}

/// About on its own, for the sidebar's button.
struct AboutSheet: View {
    var body: some View {
        NavigationStack {
            AboutScreen()
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) { CloseButton() }
                }
        }
        .presentationDragIndicator(.visible)
    }
}

/// A row that leaves the app: Safari or Mail, marked with the arrow out.
struct ExternalRow: View {
    let title: String
    let url: String
    var detail: String?

    var body: some View {
        Link(destination: URL(string: url)!) {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .foregroundStyle(Color.textPrimary)
                    if let detail {
                        Text(detail)
                            .font(.subheadline)
                            .foregroundStyle(Color.textMuted)
                    }
                }
                Spacer(minLength: 8)
                Icon(.external, size: 16)
                    .foregroundStyle(Color.textMuted)
            }
            .frame(minHeight: 44)
            .contentShape(.rect)
        }
    }
}
