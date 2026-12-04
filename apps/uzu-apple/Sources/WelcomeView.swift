import SwiftUI

struct WelcomeView: View {
    @Bindable var store: UzuStore
    @State private var shareTelemetry = false

    var body: some View {
        let palette = store.palette
        VStack(spacing: 24) {
            Spacer()
            UzuCatView(state: .welcome, size: 120, palette: palette, interactive: true)
            VStack(spacing: 8) {
                Text("Welcome to Uzu")
                    .font(.largeTitle.weight(.semibold))
                    .foregroundStyle(palette.textPrimary.swiftUIColor)
                Text("Private AI that runs on your device.")
                    .font(.body)
                    .foregroundStyle(palette.textSecondary.swiftUIColor)
            }

            Button {
                Task {
                    await store.patchSettings([
                        "welcomeSeen": true,
                        "analyticsEnabled": shareTelemetry,
                    ])
                }
            } label: {
                Text("Get Started")
                    .font(.headline)
                    .padding(.horizontal, 28)
                    .padding(.vertical, 12)
                    .foregroundStyle(palette.primaryContrast.swiftUIColor)
                    .background(palette.primary.swiftUIColor, in: Capsule())
            }
            .buttonStyle(.plain)

            Toggle(isOn: $shareTelemetry) {
                Text("Help improve engine speed")
                    .font(.subheadline)
                    .foregroundStyle(palette.textSecondary.swiftUIColor)
            }
            .toggleStyle(.checkboxOrSwitch)
            .fixedSize()

            Spacer()
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.background.swiftUIColor)
    }
}

private extension ToggleStyle where Self == SwitchToggleStyle {
    static var checkboxOrSwitch: SwitchToggleStyle { .switch }
}
