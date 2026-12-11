import SwiftUI

/// The vendor's mark from the model registry, or its initial when the app doesn't carry one.
struct VendorIcon: View {
    let vendor: String
    var size: CGFloat = 18

    private var assetName: String? {
        switch vendor.lowercased() {
        case let name where name.contains("alibaba") || name.contains("qwen"): "VendorAlibaba"
        case let name where name.contains("liquid"): "VendorLiquidAI"
        case let name where name.contains("meta"): "VendorMeta"
        case let name where name.contains("google"): "VendorGoogle"
        default: nil
        }
    }

    var body: some View {
        Group {
            if let assetName {
                Image(assetName)
                    .resizable()
                    .scaledToFit()
            } else {
                Text(vendor.prefix(1).uppercased())
                    .font(.system(size: size * 0.55, weight: .semibold))
                    .foregroundStyle(Color.textSecondary)
                    .frame(width: size, height: size)
                    .background(Color.controlFill, in: .rect(cornerRadius: size * 0.28))
            }
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}
