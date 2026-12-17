import SwiftUI

struct SettingsRow: View {
    let title: String
    let icon: AppIcon
    var value: String?

    init(_ title: String, icon: AppIcon, value: String? = nil) {
        self.title = title
        self.icon = icon
        self.value = value
    }

    var body: some View {
        HStack(spacing: 14) {
            Icon(icon, size: 22)
                .foregroundStyle(Color.textPrimary)
            Text(title)
                .foregroundStyle(Color.textPrimary)
            Spacer(minLength: 8)
            if let value {
                Text(value)
                    .foregroundStyle(Color.textMuted)
                    .lineLimit(1)
            }
        }
        .frame(minHeight: 44)
    }
}

struct SettingsHero: View {
    let mood: UzuCat.Mood
    let title: String
    let text: String

    var body: some View {
        VStack(spacing: 10) {
            UzuCat(mood: mood, size: 88)
            Text(title)
                .font(.title3.weight(.semibold))
                .foregroundStyle(Color.textPrimary)
            Text(text)
                .font(.subheadline)
                .foregroundStyle(Color.textMuted)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 4)
        .listRowBackground(Color.clear)
        .accessibilityElement(children: .combine)
    }
}

struct CloseButton: View {
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        Button { dismiss() } label: { Label("Close", icon: .close) }
    }
}

extension View {
    func settingsRows() -> some View {
        listRowBackground(Color.controlFill.opacity(0.5))
    }

    func settingsPage(_ title: String) -> some View {
        scrollContentBackground(.hidden)
            .background(Color.surface)
            .navigationTitle(title)
        #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
        #endif
    }
}
