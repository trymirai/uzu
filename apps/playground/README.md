# Mirai Playground

To generate an Xcode project, run:

```bash
brew install tuist
tuist generate
```

## Apple Watch

`MiraiWatch` is a standalone watchOS app for watches that run arm64 apps.

Metal is not in the public watchOS SDK. The app links the system framework through
the stub in `PrivateSDK/watchos/Metal.framework/Metal.tbd`, so it is for internal
testing only. It also declares the `mindfulness` background mode to stay awake
during downloads and replies, which App Store review would not accept. The Watch
Simulator runs the engine on the CPU backend.

Settings → Run check, or launching with `--autorun <model id>`, downloads the model,
loads it and sends one message. Every step is printed with a `UZU_WATCH` prefix and
saved with free memory and thermal state to `Documents/watch-run.json`; the previous
launch is kept as `watch-run.previous.json`.

```bash
xcrun devicectl device process launch --device <WATCH_UDID> --console --terminate-existing \
  com.mirai.tech.playground.watch -- --autorun liquidai:lfm2.5:230m:mirai:mirai-m:4
xcrun devicectl device copy from --device <WATCH_UDID> --domain-type appDataContainer \
  --domain-identifier com.mirai.tech.playground.watch \
  --source Documents/watch-run.json --destination watch-run.json
```
