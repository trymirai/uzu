import SwiftUI

/// Compact width (an iPhone, the Duo's outer screen): the chat sits on top and the chat list slides
/// out from under it, as in the Claude app. Swipe right anywhere on the chat (or tap the menu
/// button) to open; swipe left on the chat or tap it to close. The drawer itself takes no drag, so
/// its rows keep swipe-to-delete.
///
/// Regular width (the Duo opened, an iPad, a wide window): the list stays beside the chat as a
/// sidebar, and the menu button shows or hides it. Both layouts are one view tree, so unfolding
/// mid-sentence keeps the draft, the scroll position and anything pushed.
struct RootView: View {
    enum Destination: Hashable {
        case models
    }

    @Environment(ChatStore.self) private var chats
    @State private var drawerOpen = false
    /// The sidebar at regular width; the drawer above is the compact layout's own.
    @State private var sidebarShown = true
    /// The sidebar's width, set by dragging its edge (as ChatGPT's was on the Duo), kept between launches.
    @AppStorage("sidebarWidth") private var sidebarWidth: Double = 320
    @State private var sidebarDrag: CGFloat = 0
    @Environment(\.horizontalSizeClass) private var sizeClass
    /// The Duo's outer screen: the status bar and the chat's buttons sit in a bar on one side, so
    /// the drawer leaves a wider strip of the chat showing; otherwise only the bar would be left.
    /// iPhone Duo: the status bar and toolbars stand in a vertical bar on one side.
    @State private var hasVerticalBar = false
    @State private var safeWidth: CGFloat = .infinity
    /// The safe area the edge-to-edge layout gave up, handed back to the drawer.
    @State private var safeInsets = EdgeInsets()
    /// Where the chat starts under its bar, for the drawer to line its top row up with the bar.
    @State private var chatContentTop: CGFloat?
    @State private var drag: CGFloat = 0
    @State private var axisLocked: Bool?
    @State private var path: [Destination] = []
    @State private var showsSettings = false
    @State private var showsAbout = false
    @State private var showsSplash = true
    @Environment(\.scenePhase) private var scenePhase
    /// Set when the app goes to the background, so coming back from the Home Screen plays the splash.
    @State private var wasBackgrounded = false
    @State private var splashPlaying = true
    /// Bumps to play the launch animation again (Settings).
    @State private var splashRun = 0
    @State private var splashAnchor = SplashAnchor()
    @State private var bird = UzuBirdHost()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.displayScale) private var displayScale

    var body: some View {
        GeometryReader { geometry in
            let split = sizeClass == .regular
            let width = split
                ? Self.clampedSidebar(sidebarWidth + sidebarDrag, in: geometry.size.width)
                // On the Duo, as ChatGPT does there: the drawer takes everything up to the vertical
                // bar, so the bar's buttons stand centred in the strip of chat that's left.
                : hasVerticalBar ? min(safeWidth, geometry.size.width) : min(geometry.size.width * 0.84, 340)
            let offset = min(max((drawerOpen ? width : 0) + drag, 0), width)
            // How far the compact drawer is out; the sidebar never dims or rounds the chat.
            let progress = split ? 0 : offset / width
            let listShown = split ? sidebarShown : progress > 0
            // The chat steps aside as a rounded card on an iPhone; beside the Duo's vertical bar
            // it stays square, a strip under the bar.
            let cardRadius = hasVerticalBar ? 0 : 36 * progress

            ZStack(alignment: .leading) {
                DrawerView(
                    onSelect: { id in
                        chats.open(id)
                        close()
                    },
                    onNewChat: {
                        chats.newChat()
                        close()
                    },
                    onModels: {
                        path = [.models]
                        close()
                    },
                    onSettings: { showsSettings = true },
                    onAbout: { showsAbout = true },
                    isVisible: listShown
                )
                // The layout ignores the safe area so the chat can reach the edges; the drawer's
                // top and bottom rows still keep clear of the status bar and home indicator, its
                // top row level with the chat's bar.
                .safeAreaPadding(EdgeInsets(top: drawerTop, leading: safeInsets.leading, bottom: safeInsets.bottom, trailing: 0))
                // Nothing here takes typing, so a keyboard (the search sheet's, still up as the
                // sheet slides away) never lifts the bottom bar.
                .ignoresSafeArea(.keyboard)
                .frame(width: width)
                .overlay(alignment: .trailing) {
                    if split {
                        sidebarEdge(in: geometry.size.width)
                    }
                }
                .offset(x: split ? (sidebarShown ? 0 : -width) : (progress - 1) * width * 0.3)
                .allowsHitTesting(split ? sidebarShown : drawerOpen)
                .accessibilityHidden(!listShown)

                NavigationStack(path: $path) {
                    ChatScreen(openDrawer: toggleList, openModels: { path = [.models] })
                        .navigationDestination(for: Destination.self) { destination in
                            switch destination {
                            case .models: ModelsScreen()
                            }
                        }
                }
                // Edge to edge, so the compact clip never cuts the chat off at the status bar or
                // home indicator; the chat's own bars still sit inside the safe area. The keyboard
                // inset stays while the chat is in front. With the drawer open nothing here takes
                // typing, so the search sheet's keyboard can't lift the composer.
                .ignoresSafeArea(drawerOpen && !split ? [.container, .keyboard] : .container)
                // Clip only while the drawer shows: at rest the chat's background must reach under the keyboard.
                .clipShape(progress > 0 ? AnyShape(.rect(cornerRadius: cardRadius)) : AnyShape(Rectangle().inset(by: -1000)))
                .simultaneousGesture(dragGesture(width: width), including: !split && path.isEmpty && !drawerOpen ? .all : .subviews)
                // Dimmed while it steps aside, so the sidebar is clearly in front. No shadow: a shadow
                // painted a third colour in the gap between the two.
                .overlay {
                    Color.black.opacity(0.3 * progress)
                        .clipShape(.rect(cornerRadius: cardRadius))
                        .contentShape(.rect)
                        .allowsHitTesting(drawerOpen && !split)
                        .onTapGesture(perform: close)
                        .gesture(dragGesture(width: width), including: drawerOpen && !split ? .all : .none)
                        .accessibilityLabel("Close chats")
                        .accessibilityAddTraits(.isButton)
                        .accessibilityHidden(split)
                }
                .offset(x: split ? 0 : offset)
                // Beside the sidebar, the chat takes the rest of the width instead of sliding over.
                .padding(.leading, split && sidebarShown ? width : 0)
                .accessibilityHidden(drawerOpen && !split)
            }
            .background(Color.sidebar.ignoresSafeArea())
        }
        // The whole layout edge to edge: on the iPhone Duo, the chat alone ignoring the safe area
        // still stopped at the home indicator and the vertical bar, leaving a band under the card
        // while the drawer was open. The drawer's and the chat's own bars stay in the safe area.
        .ignoresSafeArea(.container)
        // The width the safe area leaves, for the drawer to keep a strip of chat beside the bar.
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { safeWidth = $0 }
        .onGeometryChange(for: EdgeInsets.self) { $0.safeAreaInsets } action: { safeInsets = $0 }
        .environment(\.reportContentTop) { top in
            if top > 0, chatContentTop != top { chatContentTop = top }
        }
        .overlay {
            if showsSplash {
                SplashView(playing: splashPlaying)
                    .transition(.opacity)
            }
        }
        #if os(iOS)
        .background(VerticalBarProbe(hasVerticalBar: $hasVerticalBar))
        #endif
        .environment(\.hasVerticalBar, hasVerticalBar)
        // Every open from the Home Screen gets the launch animation, not only a cold start.
        // The reader keeps their place: the splash plays over whatever they had open.
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .background:
                // Cover the app now, before the system takes its snapshot, so reopening starts on
                // the splash instead of flashing the chat first.
                guard !bird.isOpen else { return }
                wasBackgrounded = true
                var instant = Transaction()
                instant.disablesAnimations = true
                withTransaction(instant) {
                    splashAnchor.isActive = true
                    splashPlaying = false
                    showsSplash = false
                }
                // A fresh splash view (its cat hidden), and no hide timer while away.
                withTransaction(instant) { showsSplash = true }
                splashRun += 1
            case .active where wasBackgrounded:
                wasBackgrounded = false
                splashPlaying = true
                splashRun += 1
            default:
                break
            }
        }
        .task(id: splashRun) {
            // The turn-in, the smile and hop, then out of the way.
            guard splashPlaying else { return }
            try? await Task.sleep(for: .seconds(reduceMotion ? 0.8 : 1.5))
            guard !Task.isCancelled else { return }
            withAnimation(.easeOut(duration: 0.3)) { showsSplash = false }
            splashAnchor.isActive = false
        }
        .environment(splashAnchor)
        .environment(bird)
        .fullScreenCover(isPresented: Binding(get: { bird.isOpen }, set: { bird.isOpen = $0 })) {
            UzuBirdView()
                .environment(bird)
                .environment(chats)
        }
        #if os(iOS)
            .background(SystemBackground())
        #endif
        .sheet(isPresented: $showsSettings) {
            SettingsScreen(onReplayLaunch: replayLaunch)
        }
        .sheet(isPresented: $showsAbout) {
            AboutSheet()
        }
        // Back to a new chat from anywhere, the Settings sheet included: picking a model opens one.
        .environment(\.openChat) {
            chats.newChat()
            showsSettings = false
            withAnimation(Motion.settle) {
                drawerOpen = false
                path = []
            }
        }
        .sensoryFeedback(.impact(weight: .light, intensity: 0.6), trigger: drawerOpen)
        .onChange(of: drawerOpen) { _, open in
            if open { dismissKeyboard() }
        }
    }

    /// Plays the launch animation again once the Settings sheet has gone.
    private func replayLaunch() {
        Task {
            try? await Task.sleep(for: .seconds(0.45))
            splashAnchor.isActive = true
            showsSplash = true
            splashRun += 1
            // Under the splash, back to the chat itself: the replay ends on the main screen.
            var instant = Transaction()
            instant.disablesAnimations = true
            withTransaction(instant) {
                drawerOpen = false
                drag = 0
                path = []
            }
        }
    }

        private func dismissKeyboard() {
        #if os(iOS)
            UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
        #endif
    }

    /// The sidebar's range: room for a chat title at its narrowest, never more than ~40% of the
    /// screen, so the conversation keeps the larger share however wide the window is.
    private static let sidebarRange: ClosedRange<CGFloat> = 260...420
    /// Dragged narrower than this, the sidebar folds away instead of getting cramped.
    private static let sidebarCollapse: CGFloat = 220

    private static func clampedSidebar(_ width: CGFloat, in total: CGFloat) -> CGFloat {
        let upper = max(sidebarRange.lowerBound, min(sidebarRange.upperBound, total * 0.4))
        return min(max(width, sidebarRange.lowerBound), upper)
    }

    /// The hairline between the sidebar and the chat, with a wider strip to grab: drag it to set the
    /// sidebar's width, or past its narrowest to hide it. The menu button brings it back.
    private func sidebarEdge(in total: CGFloat) -> some View {
        Rectangle()
            .fill(Color.hairline)
            .frame(width: 1 / displayScale)
            .frame(width: 16)
            .contentShape(.rect)
            .offset(x: 8)
            .gesture(
                DragGesture(minimumDistance: 2, coordinateSpace: .global)
                    .onChanged { value in sidebarDrag = value.translation.width }
                    .onEnded { value in
                        let proposed = sidebarWidth + value.translation.width
                        if proposed < Self.sidebarCollapse {
                            withAnimation(Motion.settle) {
                                sidebarShown = false
                                sidebarDrag = 0
                            }
                        } else {
                            sidebarWidth = Self.clampedSidebar(proposed, in: total)
                            sidebarDrag = 0
                        }
                    }
            )
            .ignoresSafeArea()
            .accessibilityHidden(true)
    }

    /// The menu button: slides the drawer out, or shows and hides the sidebar.
    /// Where the drawer's safe area starts, so its top row (44 pt of glass buttons) stands level
    /// with the chat's bar. Usually that's just the safe area: the bar sits right under it, as the
    /// drawer's row does. The unfolded Duo puts the status bar in the bar's own row instead, so the
    /// chat starts where the safe area ends; the bar's buttons then sit 12 pt above that line.
    /// Beside the Duo's vertical bar there's no row to match: it steps down to where a title
    /// row would be.
    private var drawerTop: CGFloat {
        if hasVerticalBar { return safeInsets.top + 26 }
        guard let chatContentTop, chatContentTop <= safeInsets.top + 8 else { return safeInsets.top }
        return max(chatContentTop - 12 - 44, 0)
    }

    private func toggleList() {
        if sizeClass == .regular {
            withAnimation(Motion.settle) { sidebarShown.toggle() }
        } else {
            withAnimation(Motion.settle) { drawerOpen = true }
        }
    }

    /// Picking something in the list: the drawer gets out of the way; the sidebar stays.
    private func close() {
        withAnimation(Motion.settle) { drawerOpen = false }
    }

    private func dragGesture(width: CGFloat) -> some Gesture {
        // Global space: the views being dragged move under the finger.
        DragGesture(minimumDistance: 12, coordinateSpace: .global)
            .onChanged { value in
                // Decide once per drag whether it's sideways; vertical drags belong to the scroll view.
                // Strokes on the cat are petting, not a pull on the drawer.
                if axisLocked == nil {
                    axisLocked = !CatPetting.covers(value.startLocation)
                        && abs(value.translation.width) > abs(value.translation.height) * 1.3
                }
                guard axisLocked == true else { return }
                drag = value.translation.width
            }
            .onEnded { value in
                defer { axisLocked = nil }
                guard axisLocked == true else { return }
                let predicted = (drawerOpen ? width : 0) + value.predictedEndTranslation.width
                withAnimation(Motion.settle) {
                    drawerOpen = predicted > width / 2
                    drag = 0
                }
            }
    }
}

#if os(iOS)
    /// Paints the hosting controller's view with our background as soon as it joins the window,
    /// before the first frame, so launch never flashes the system's own black or white.
    private struct SystemBackground: UIViewRepresentable {
        func makeUIView(context: Context) -> UIView { Painter() }
        func updateUIView(_ view: UIView, context: Context) {}

        private final class Painter: UIView {
            override func didMoveToWindow() {
                super.didMoveToWindow()
                guard let window else { return }
                let color = UIColor(named: "Background")
                window.backgroundColor = color
                window.rootViewController?.view.backgroundColor = color
            }
        }
    }
#endif

extension EnvironmentValues {
    /// Whether the system puts the status bar and toolbars in a vertical bar on one side (iOS 27.1).
    /// Set once at the root from UIKit's steady trait; see `VerticalBarProbe`.
    @Entry var hasVerticalBar = false

    /// The chat reports where it starts under its bar, so the drawer's top row can stand level
    /// with the bar.
    @Entry var reportContentTop: (CGFloat) -> Void = { _ in }

    /// Closes whatever is open and starts a new chat with the selected model.
    @Entry var openChat: () -> Void = {}
}
