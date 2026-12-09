```kotlin
// settings.gradle.kts
includeBuild("<uzu checkout>/crates/legacy/uzu/bindings/kotlin")

// build.gradle.kts
dependencies {
    implementation("com.trymirai:uzu")
}
```

Build the engine for your machine first with `cargo tools build kotlin` in the uzu checkout. It runs on macOS (Apple
silicon, Metal), Linux and Windows (x86-64, Vulkan), and Android (below); the Vulkan requirements are in the
[CLI section](https://github.com/trymirai/uzu#cli) of the main README. The structured output example also uses
`org.json:json`.
On Windows, use a JDK whose bundled C++ runtime (`bin\msvcp140.dll`) is 14.40 or newer, such as Eclipse Temurin 27:
GPU drivers crash with an older one, like the 14.29 runtime of Android Studio's JDK.

An application on JDK 27 needs two settings: Kotlin 2.4 targets JVM 26 at most, so Java's target must match it, and
JNA loads the engine library, which the JDK warns about unless native access is enabled:

```kotlin
// build.gradle.kts
java { targetCompatibility = JavaVersion.toVersion(26) }

application {
    applicationDefaultJvmArgs = listOf("--enable-native-access=ALL-UNNAMED")
}
```

On Android, build the engine for arm64 with `cargo tools build kotlin --targets android`, which needs the Android NDK
and cargo-ndk (`cargo tools install kotlin`). The bindings come from the last target built, so this replaces the
desktop build. The app's Gradle settings also need the repository of rustls-platform-verifier, which checks the
engine's HTTPS certificates:

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven("https://github.com/rustls/rustls-platform-verifier/raw/maven-archive/android-release-support/maven/") {
            content {
                includeGroup("org.rustls")
            }
        }
    }
}

// app/build.gradle.kts
android {
    defaultConfig {
        // The engine is built for arm64 only; without this filter the app also installs on other ABIs and fails at
        // launch.
        ndk { abiFilters += "arm64-v8a" }
    }
}
```

Set `minSdk = 31` and run on an arm64 device with Vulkan 1.3. An androidx.startup initializer merged into the app's
manifest sets the SDK up when the app's main process starts, so use the SDK from that process. It stores models in the
app's no-backup files directory. [`apps/playground-android`](https://github.com/trymirai/uzu/tree/main/apps/playground-android)
is a complete app.
