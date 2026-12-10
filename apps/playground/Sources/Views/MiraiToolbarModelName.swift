import SwiftUI

struct MiraiToolbarModelName: ToolbarContent {

    let identifier: String

    var body: some ToolbarContent {
        #if os(macOS)
        ToolbarItem(placement: .automatic) {
            label
        }
        #else
        ToolbarItem(placement: .topBarTrailing) {
            label
        }
        #endif
    }

    private var label: some View {
        Text(identifier)
            .font(.monoCaption12Semibold)
            .foregroundColor(.secondary)
            .lineLimit(1)
            .truncationMode(.middle)
            .padding(.horizontal, 18)
            .padding(.vertical, 6)
    }
}
