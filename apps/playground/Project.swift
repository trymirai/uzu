import ProjectDescription

let projectName = "Mirai"

let packages: [Package] = [
    .package(path: "../../crates/legacy/uzu/bindings/swift"),
    .package(url: "https://github.com/Rspoon3/SFSymbols", .exact("2.6.1")),
    .package(url: "https://github.com/firebase/firebase-ios-sdk", .exact("11.15.0")),
]

let settings: Settings = .settings(
    base: [
        "ARCHS": "arm64",
        "ONLY_ACTIVE_ARCH": "YES",
        "PRODUCT_BUNDLE_IDENTIFIER": "com.mirai.tech.playground",
        "PRODUCT_NAME": "Mirai",
        "CODE_SIGN_STYLE": "Automatic",
        "DEVELOPMENT_TEAM": "C39GZ239GY",
        "TARGETED_DEVICE_FAMILY": "1,2",
        "SUPPORTS_MAC_DESIGNED_FOR_IPHONE_IPAD": "NO",
        "MARKETING_VERSION": "0.7.5",
        "CURRENT_PROJECT_VERSION": "2",
    ],
    configurations: [
        .debug(
            name: "Debug",
            settings: [
                "DEBUG_INFORMATION_FORMAT": "dwarf-with-dsym",
                "SWIFT_COMPILATION_MODE": "incremental",
                "GCC_OPTIMIZATION_LEVEL": "0",
            ]),
        .release(
            name: "Release",
            settings: [
                "DEBUG_INFORMATION_FORMAT": "dwarf-with-dsym",
                "SWIFT_COMPILATION_MODE": "wholemodule",
                "GCC_OPTIMIZATION_LEVEL": "s",
            ]),
    ]
)

let crashlyticsScript = TargetScript.post(
    script: """
        # Upload dSYM files to Crashlytics for crash symbolication
        SCRIPT="${BUILD_DIR%/Build/*}/SourcePackages/checkouts/firebase-ios-sdk/Crashlytics/run"

        # Only run for Release builds or if explicitly requested
        if [ "$CONFIGURATION" = "Release" ] || [ "${UPLOAD_SYMBOLS_TO_CRASHLYTICS:-NO}" = "YES" ]; then
            if [ -f "$SCRIPT" ]; then
                echo "Uploading dSYM to Crashlytics..."
                "$SCRIPT" || echo "Warning: Crashlytics upload script failed"
            else
                echo "Crashlytics run script not found at: $SCRIPT"
            fi
        else
            echo "Skipping Crashlytics dSYM upload for $CONFIGURATION build"
        fi
        """,
    name: "Crashlytics dSYM Upload",
    inputPaths: [
        "$(DWARF_DSYM_FOLDER_PATH)/$(DWARF_DSYM_FILE_NAME)/Contents/Resources/DWARF/$(TARGET_NAME)",
        "$(BUILT_PRODUCTS_DIR)/$(INFOPLIST_PATH)",
    ],
    basedOnDependencyAnalysis: false
)

let appTarget: Target = .target(
    name: projectName,
    destinations: [.iPhone, .iPad, .mac],
    product: .app,
    bundleId: "com.mirai.tech.playground",
    deploymentTargets: .multiplatform(iOS: "26.4", macOS: "26.4"),
    infoPlist: .extendingDefault(with: [
        "CFBundleShortVersionString": "$(MARKETING_VERSION)",
        "CFBundleVersion": "$(CURRENT_PROJECT_VERSION)",
        "ITSAppUsesNonExemptEncryption": false,
        "LSApplicationCategoryType": "public.app-category.utilities",
        "LSRequiresIPhoneOS": true,
        "NSSupportsLiveActivities": true,
        "UIApplicationSupportsIndirectInputEvents": true,
        "UILaunchStoryboardName": "LaunchScreen",
        "UIRequiresFullScreen": true,
        "UIRequiredDeviceCapabilities": ["arm64"],
        "UISupportedInterfaceOrientations": [
            "UIInterfaceOrientationPortrait"
        ],
    ]),
    sources: ["Sources/**"],
    resources: [.glob(pattern: "Resources/**", excluding: ["Resources/Playground.entitlements", "Resources/Playground-macOS.entitlements"])],
    scripts: [crashlyticsScript],
    dependencies: [
        .package(product: "Uzu"),
        .package(product: "SFSymbols"),
        .package(product: "FirebaseCrashlytics"),
        .package(product: "FirebaseAnalytics"),
        .sdk(name: "Metal", type: .framework),
    ],
    settings: .settings(base: [
        "CODE_SIGN_ENTITLEMENTS": "Resources/Playground.entitlements",
        // macOS needs to be unsandboxed to read IOReport/SMC power; iOS stays sandboxed.
        "CODE_SIGN_ENTITLEMENTS[sdk=macosx*]": "Resources/Playground-macOS.entitlements",
        "DERIVED_SOURCES_DIR": "$(SRCROOT)/Generated",
        // Generate debug symbols for both the stub and the debug dylib
        "COPY_PHASE_STRIP": "NO",
        "STRIP_INSTALLED_PRODUCT": "NO",
    ])
)

let watchName = "MiraiWatch"

let watchTarget: Target = .target(
    name: watchName,
    destinations: [.appleWatch],
    product: .app,
    bundleId: "com.mirai.tech.playground.watch",
    deploymentTargets: .watchOS("27.0"),
    infoPlist: .extendingDefault(with: [
        "CFBundleDisplayName": "Mirai",
        "CFBundleShortVersionString": "$(MARKETING_VERSION)",
        "CFBundleVersion": "$(CURRENT_PROJECT_VERSION)",
        "ITSAppUsesNonExemptEncryption": false,
        "WKApplication": true,
        "WKWatchOnly": true,
        "WKBackgroundModes": ["mindfulness"],
    ]),
    sources: [
        "Watch/Sources/**",
        "Sources/ViewModels/ChatModel.swift",
        "Sources/ViewModels/Message.swift",
        "Sources/ViewModels/ReplyStats.swift",
    ],
    resources: ["Watch/Resources/**"],
    dependencies: [
        .package(product: "Uzu")
    ],
    settings: .settings(base: [
        "FRAMEWORK_SEARCH_PATHS[sdk=watchos*]": "$(inherited) $(SRCROOT)/PrivateSDK/watchos",
        "OTHER_LDFLAGS[sdk=watchos*]": "$(inherited) -framework Metal",
    ])
)

func scheme(name: String) -> Scheme {
    .scheme(
        name: name,
        buildAction: .buildAction(
            targets: [.init(stringLiteral: name)],
            preActions: [
                .executionAction(
                    title: "Update Uzu Package",
                    scriptText: """
                        set -euo pipefail
                        [ -d "$HOME/.cargo/bin" ] && export PATH="$HOME/.cargo/bin:$PATH"
                        [ -d "/opt/homebrew/bin" ] && export PATH="/opt/homebrew/bin:$PATH"
                        unset SDKROOT DEVELOPER_DIR_OVERRIDE \
                              SWIFT_DEBUG_INFORMATION_FORMAT SWIFT_DEBUG_INFORMATION_VERSION \
                              DEBUG_INFORMATION_FORMAT
                        case "${PLATFORM_NAME:-macosx}" in
                          iphonesimulator) TARGET=ios-sim ;;
                          iphoneos)        TARGET=ios ;;
                          watchsimulator)  TARGET=watchos-sim ;;
                          watchos)         TARGET=watchos ;;
                          *)               TARGET=macos ;;
                        esac
                        CONFIGURATION_VALUE=release
                        [ "${CONFIGURATION:-Release}" = "Debug" ] && CONFIGURATION_VALUE=debug
                        cd "$PROJECT_DIR/../.."
                        cargo tools build swift "$CONFIGURATION_VALUE" --targets "$TARGET"
                        """,
                    target: .init(stringLiteral: name)
                )
            ]
        ),
        runAction: .runAction(configuration: .release),
        archiveAction: .archiveAction(configuration: .release),
        profileAction: .profileAction(configuration: .release),
        analyzeAction: .analyzeAction(configuration: .debug)
    )
}

let project = Project(
    name: projectName,
    organizationName: "Mirai",
    packages: packages,
    settings: settings,
    targets: [appTarget, watchTarget],
    schemes: [scheme(name: projectName), scheme(name: watchName)],
    resourceSynthesizers: [
        .assets(),
        .plists(),
        .fonts(),
        .strings(),
        .files(extensions: ["json", "txt", "md"]),
    ]
)
