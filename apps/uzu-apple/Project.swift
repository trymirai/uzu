import ProjectDescription

let project = Project(
    name: "Uzu",
    organizationName: "Mirai Tech Inc.",
    settings: .settings(
        base: [
            "MARKETING_VERSION": "0.7.6",
            "CURRENT_PROJECT_VERSION": "1",
            "SWIFT_VERSION": "6.0",
            "SWIFT_STRICT_CONCURRENCY": "complete",
            "PRODUCT_NAME": "Uzu",
            "DISPLAY_NAME": "Uzu",
        ]
    ),
    targets: [
        .target(
            name: "Uzu",
            destinations: [.iPhone, .iPad, .mac],
            product: .app,
            bundleId: "com.mirai.tech.chat",
            deploymentTargets: .multiplatform(iOS: "26.4", macOS: "26.4"),
            infoPlist: .extendingDefault(with: [
                "CFBundleDisplayName": "Uzu",
                "CFBundleName": "Uzu",
                "UILaunchScreen": [:],
            ]),
            sources: [
                "Sources/**",
                "Generated/*.swift",
            ],
            headers: .headers(
                project: ["Generated/**"]
            ),
            entitlements: .file(path: "Resources/Uzu.entitlements"),
            scripts: [
                .pre(
                    path: "Scripts/build_ffi.sh",
                    name: "Build uzu-app-ffi & Generate UniFFI Bindings",
                    basedOnDependencyAnalysis: false
                )
            ],
            settings: .settings(
                base: [
                    "LIBRARY_SEARCH_PATHS": ["$(inherited)", "$(PROJECT_DIR)/Generated/lib"],
                    "SWIFT_INCLUDE_PATHS": ["$(inherited)", "$(PROJECT_DIR)/Generated"],
                    "OTHER_LDFLAGS": ["$(inherited)", "-luzu_app_ffi", "-lc++"],
                ],
                configurations: [
                    .debug(name: .debug),
                    .release(name: .release),
                ]
            )
        )
    ]
)
