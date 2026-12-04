# uzu

A high-performance inference engine for AI models.

[![Qwen3.8 27B output speed, input speed and memory on Apple M5 Max](https://raw.githubusercontent.com/trymirai/uzu/main/docs/images/benchmarks/qwen3.8-27b-m5-max.png)](https://trymirai.com/models/alibaba-qwen3-8-27b-mirai-mirai-m-4?device=macos-m5-max-pool)

<details>
<summary>Apple M5 Pro and M5</summary>

[![Qwen3.8 27B output speed, input speed and memory on Apple M5 Pro](https://raw.githubusercontent.com/trymirai/uzu/main/docs/images/benchmarks/qwen3.8-27b-m5-pro.png)](https://trymirai.com/models/alibaba-qwen3-8-27b-mirai-mirai-m-4?device=macos-m5-pro-pool)

[![Qwen3.8 27B output speed, input speed and memory on Apple M5](https://raw.githubusercontent.com/trymirai/uzu/main/docs/images/benchmarks/qwen3.8-27b-m5.png)](https://trymirai.com/models/alibaba-qwen3-8-27b-mirai-mirai-m-4?device=macos-m5-pool)

</details>

For more benchmarks details, see [trymirai.com/metrics](https://trymirai.com/metrics).

## Mirai Quantization

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-M"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-M" src="https://raw.githubusercontent.com/trymirai/uzu/main/docs/images/benchmarks/qwen3.8-27b-m-kl-vs-size.png" width="70%"></a>
</p>

<details>
<summary>Mirai-L and Mirai-S</summary>

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-L"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-L" src="https://raw.githubusercontent.com/trymirai/uzu/main/docs/images/benchmarks/qwen3.8-27b-l-kl-vs-size.png" width="70%"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-S"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-S" src="https://raw.githubusercontent.com/trymirai/uzu/main/docs/images/benchmarks/qwen3.8-27b-s-kl-vs-size.png" width="70%"></a>
</p>

</details>

We designed our quantization format with the goal of maximising decode performance, and we deliberately traded off rate/distortion profile for hardware friendliness. Read how it works in the [blog post](https://trymirai.com/blog/quantization), and find every Mirai checkpoint in our [Hugging Face collections](https://huggingface.co/trymirai/collections). Checkpoints are exported to the uzu format with [lalamo](https://github.com/trymirai/lalamo).

## SDK

On Mac, Uzu requires Apple silicon and macOS 27.0 or later.


<details>
<summary>Kotlin</summary>
<br>

Add the dependency:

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

Run the code below:

```kotlin
package com.trymirai.uzu.examples

import com.trymirai.uzu.Engine
import com.trymirai.uzu.EngineConfig
import com.trymirai.uzu.asFlow
import com.trymirai.uzu.create
import com.trymirai.uzu.shoji.ChatConfig
import com.trymirai.uzu.shoji.ChatMessage
import com.trymirai.uzu.shoji.ChatReplyConfig
import com.trymirai.uzu.system
import com.trymirai.uzu.user

suspend fun runQuickStart() {
    val engine = Engine.create(EngineConfig.create())

    val model = checkNotNull(engine.model("trymirai/Qwen3.5-0.8B-M")) { "Model not found" }
    engine.download(model).asFlow().collect { update ->
        println("Download progress: %.2f%%".format(update.progress() * 100))
    }

    val session = engine.chat(model, ChatConfig.create())

    val messages = listOf(
        ChatMessage.system().withText("You are a helpful assistant"),
        ChatMessage.user().withText("Tell me a short, funny story about a robot"),
    )

    val message = checkNotNull(session.reply(messages, ChatReplyConfig.create()).lastOrNull()?.message) {
        "Reply is empty"
    }

    println("Reasoning: ${message.reasoning() ?: "empty"}")
    println("Text: ${message.text() ?: "empty"}")
}
```

</details>

<br>

Everything from model downloading to inference configuration is handled automatically. Refer to the [documentation](https://docs.trymirai.com) for more examples and details on how to customize each step of the process.

## Troubleshooting

If you experience any problems, please contact us via [Discord](https://discord.com/invite/trymirai) or [email](mailto:contact@getmirai.co).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
