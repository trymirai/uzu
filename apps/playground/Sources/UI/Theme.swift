import SwiftUI

#if os(iOS)
    import UIKit
#else
    import AppKit
#endif

/// Colours from the Mac app's theme (apps/mirai-gui/client/src/styles/theme.css), light and dark.
extension Color {
    static let surface = Color("Background")
    static let sidebar = Color("Sidebar")
    static let textPrimary = Color("TextPrimary")
    static let textSecondary = Color("TextSecondary")
    static let textMuted = Color("TextMuted")
    static let userBubble = Color("UserBubble")
    static let rowSelected = Color("RowSelected")
    static let hairline = Color("Hairline")
    static let controlFill = Color("ControlFill")
    static let success = Color("Success")
    static let danger = Color("Danger")
}

enum Motion {
    /// Press feedback: on the finger landing, short and ease-out.
    static let press = Animation.easeOut(duration: 0.12)
    /// Drawer, rows and state swaps: a critically damped spring, so nothing bounces.
    static let settle = Animation.spring(duration: 0.34, bounce: 0)
    /// Small reveals (thinking text, stats).
    static let reveal = Animation.easeOut(duration: 0.2)
}

/// Scales to 0.96 the moment a finger lands; fades instead when Reduce Motion is on.
struct PressableStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .contentShape(.rect)
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.96 : 1)
            .opacity(configuration.isPressed && reduceMotion ? 0.6 : 1)
            .animation(Motion.press, value: configuration.isPressed)
    }
}

extension ButtonStyle where Self == PressableStyle {
    static var pressable: PressableStyle { PressableStyle() }
}

/// The app's interface icons: outlined, 2 pt round strokes on a 24 pt grid, matching the Mac app.
/// Each is a template SVG in Assets.xcassets/Icons named after its raw value.
enum AppIcon: String {
    // Places
    case models, chats, settings, privacy, developer
    // Actions
    case newChat = "new-chat"
    case menu, search, copy, retry, rename, export, share, trash, clear, close, download, eject, pause
    case plus, voice, camera, photos, files, think
    case systemPrompt = "system-prompt"
    // Signs
    case check, info, document, external, more
    case arrowUp = "arrow-up"
    case arrowDown = "arrow-down"
    case chevronDown = "chevron-down"

    var name: String { rawValue }
}

#if os(iOS)
    extension Image {
        /// Menus don't tint custom icons for destructive actions, so this one comes red already.
        static func destructive(_ icon: AppIcon) -> Image {
            let image = UIImage(named: icon.name) ?? UIImage()
            return Image(uiImage: image.withTintColor(.systemRed, renderingMode: .alwaysOriginal))
        }
    }
#endif

/// The one primary action on a surface: a light glass pill with dark text (inverted in light mode),
/// so the label always contrasts with its fill.
struct PrimaryGlassLabel: View {
    let title: String
    var icon: AppIcon?
    var height: CGFloat = 44
    /// A set width, for stacked buttons that should match.
    var width: CGFloat?

    var body: some View {
        HStack(spacing: 8) {
            if let icon { Icon(icon, size: 18) }
            Text(title)
                .lineLimit(1)
        }
        .font(.subheadline.weight(.semibold))
        .foregroundStyle(Color.surface)
        .fixedSize()
        .padding(.horizontal, 16)
        .frame(width: width, height: height)
        .glassEffect(.regular.tint(Color.textPrimary).interactive(), in: .capsule)
    }
}

/// A secondary action on glass: a circle with an icon, or a capsule with a label.
struct GlassLabel: View {
    var title: String?
    var icon: AppIcon?
    var height: CGFloat = 44
    var width: CGFloat?

    var body: some View {
        HStack(spacing: 8) {
            if let icon { Icon(icon, size: title == nil ? 22 : 18) }
            if let title { Text(title).lineLimit(1) }
        }
        .font(.subheadline.weight(.medium))
        .foregroundStyle(Color.textPrimary)
        .fixedSize()
        .padding(.horizontal, title == nil ? 0 : 16)
        .frame(width: title == nil ? height : width, height: height)
        .glassEffect(.regular.interactive(), in: title == nil ? AnyShape(.circle) : AnyShape(.capsule))
    }
}

struct Icon: View {
    let icon: AppIcon
    var size: CGFloat = 20

    init(_ icon: AppIcon, size: CGFloat = 20) {
        self.icon = icon
        self.size = size
    }

    var body: some View {
        Image(icon.name)
            .renderingMode(.template)
            .resizable()
            .scaledToFit()
            .frame(width: size, height: size)
    }
}

extension Label where Title == Text, Icon == Image {
    init(_ title: String, icon: AppIcon) {
        self.init(title, image: icon.name)
    }
}

/// A small icon control with a 44 pt hit area around a smaller glyph.
struct IconButton: View {
    let icon: AppIcon
    let label: String
    var size: CGFloat = 18
    var tint: Color = .textMuted
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Icon(icon, size: size)
                .foregroundStyle(tint)
                .frame(width: 44, height: 44)
        }
        .buttonStyle(.pressable)
        .accessibilityLabel(label)
    }
}

enum Format {
    static func bytes(_ value: Int64) -> String {
        value.formatted(.byteCount(style: .file, allowedUnits: [.mb, .gb], spellsOutZero: false))
    }

    static func seconds(_ value: Double) -> String {
        value < 10 ? value.formatted(.number.precision(.fractionLength(1))) + " s" : "\(Int(value.rounded())) s"
    }
}

enum Clipboard {
    static func copy(_ text: String) {
        #if os(iOS)
            UIPasteboard.general.string = text
        #else
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
        #endif
    }
}
