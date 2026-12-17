import SwiftUI

struct MiraiToolbarLogo: ToolbarContent {

    struct Configuration {
        let topPadding: CGFloat
        let bottomPadding: CGFloat

        static let `default` = Configuration(topPadding: 0, bottomPadding: 0)
    }

    let configuration: Configuration

    init(configuration: Configuration = .default) {
        self.configuration = configuration
    }

    var body: some ToolbarContent {
        ToolbarItem(placement: .principal) {
            Image(asset: MiraiAsset.logo)
                .padding(.top, configuration.topPadding)
                .padding(.bottom, configuration.bottomPadding)
        }
        .sharedBackgroundVisibility(.hidden)
    }
}
