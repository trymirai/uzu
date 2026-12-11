import SwiftUI

#if os(iOS)
import UIKit

/// Reports whether the system puts the status bar and toolbars in a vertical bar (the iPhone Duo).
///
/// SwiftUI's `toolbarVerticalEdge` follows whether the bar is showing right now, so it blinks off
/// for a frame while the chat's bars rebuild (opening the sidebar, launch, unfolding), and anything
/// keyed on it flashes: the title row, the "…" button. UIKit's `verticalBarEdge` trait is the
/// system's preferred edge, steady through those moments.
struct VerticalBarProbe: UIViewRepresentable {
    @Binding var hasVerticalBar: Bool

    func makeUIView(context: Context) -> ProbeView {
        let view = ProbeView()
        view.isUserInteractionEnabled = false
        view.onChange = { value in
            if hasVerticalBar != value { hasVerticalBar = value }
        }
        return view
    }

    func updateUIView(_ view: ProbeView, context: Context) {
        view.onChange = { value in
            if hasVerticalBar != value { hasVerticalBar = value }
        }
        view.report()
    }

    final class ProbeView: UIView {
        var onChange: ((Bool) -> Void)?

        override func didMoveToWindow() {
            super.didMoveToWindow()
            report()
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            report()
        }

        override func traitCollectionDidChange(_ previous: UITraitCollection?) {
            super.traitCollectionDidChange(previous)
            report()
        }

        func report() {
            guard window != nil else { return }
            let value: Bool
            if #available(iOS 27.1, *) {
                value = traitCollection.verticalBarEdge != .unspecified
            } else {
                value = false
            }
            // Out of the update pass that called us: SwiftUI state can't change mid-update.
            DispatchQueue.main.async { [weak self] in self?.onChange?(value) }
        }
    }
}
#endif
