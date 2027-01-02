# uzu

A high-performance inference engine for AI models.

[![Qwen4 35B A3B output speed, input speed and memory on Apple M5 Max](docs/images/benchmarks/qwen4-35b-a3b-m5-max.png)](https://trymirai.com/models/trymirai-qwen4-35b-a3b-m?device=macos-m5-max)

<details>
<summary>Apple M4 Max</summary>

[![Qwen4 35B A3B output speed, input speed and memory on Apple M4 Max](docs/images/benchmarks/qwen4-35b-a3b-m4-max.png)](https://trymirai.com/models/trymirai-qwen4-35b-a3b-m?device=macos-m4-max)

</details>

For more benchmarks details, see [trymirai.com/metrics](https://trymirai.com/metrics).

## Mirai Quantization

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-M"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-M" src="docs/images/benchmarks/qwen3.8-27b-m-kl-vs-size.png" width="70%"></a>
</p>

<details>
<summary>Mirai-L and Mirai-S</summary>

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-L"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-L" src="docs/images/benchmarks/qwen3.8-27b-l-kl-vs-size.png" width="70%"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-S"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-S" src="docs/images/benchmarks/qwen3.8-27b-s-kl-vs-size.png" width="70%"></a>
</p>

</details>

We designed our quantization format with the goal of maximising decode performance, and we deliberately traded off rate/distortion profile for hardware friendliness. Read how it works in the [blog post](https://trymirai.com/blog/quantization), and find every Mirai checkpoint in our [Hugging Face collections](https://huggingface.co/trymirai/collections). Checkpoints are exported to the uzu format with [lalamo](https://github.com/trymirai/lalamo).

## Installation

Install the Mirai app together with `mirai`, the uzu command line tool, using [Homebrew](https://formulae.brew.sh/cask/mirai#default). It needs an Apple Silicon Mac with macOS 27 Golden Gate or newer:

```bash
brew install --cask mirai
```

Run `mirai` to browse, download, and chat with models. Preselect a model with `--model`, passing its identifier or repository id:

```bash
mirai --model trymirai/Qwen4-35B-A3B-M
```

If the model is not downloaded yet, `mirai` starts downloading it automatically.

<details>
<summary><b>Server</b></summary>
<blockquote>

`mirai server` runs an OpenAI-compatible HTTP server:

```bash
mirai server --model trymirai/Qwen3.8-27B-M
```

The model is loaded on startup (and downloaded first if needed). By default the server listens on `127.0.0.1:8000`; override the address with `--host` and `--port`:

```bash
mirai server --model trymirai/Qwen3.8-27B-M --host 0.0.0.0 --port 8080
```

It exposes the following endpoints, available both at the root and under `/v1`:

- `POST /v1/chat/completions` — chat completions, with streaming when `"stream": true`. Honors `temperature`, `top_p`, `top_k`, `max_tokens`, and `seed`. Requests without a `seed` use the one passed with `--seed`, or a random one.
- `GET /v1/models` — lists the loaded model.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "trymirai/Qwen3.8-27B-M",
        "messages": [{"role": "user", "content": "Hello!"}],
        "stream": true
    }'
```

To send images to a model that accepts them, use an array for the user message’s `content`. Include one `{"type":"image_url","image_url":{"url":"..."}}` part per image, with the image as a base64 data URL (`data:image/jpeg;base64,...`), followed by a `{"type":"text","text":"What changed between these photos?"}` part.

### Decision models

When `--model` is a decision model, the server serves the [TypeSafe System One API](https://api.typesafe.ai/redoc) instead of chat completions:

```bash
mirai server --model trymirai/d3-flash-M
```

It exposes the following endpoints, available both at the root and under `/v1`:

- `POST /v1/systemone` (or `/v1/decisions`) — answers questions about a `state` text in one request.
- `GET /v1/models` — lists the loaded model.

The request body has a `state` string and a `questions` object that maps your question names to questions. Each question has a `type`, optional `instructions`, and `criteria`:

- `choice` — picks one option. `criteria` maps 1 to 255 option names to their descriptions (or `null`). The answer has the chosen name, a probability for each name, and a confidence.
- `noul` — yes or no. `criteria` is optional and may describe the answers as `{"false": "...", "true": "..."}`. The answer `noul` is the probability of yes.
- `score` — rates on a scale. `criteria` lists 2 to 10 distinct levels from lowest to highest. The answer `score` is the expected level index, with a probability for each level index and a `legend` mapping indices to levels.

```bash
curl http://127.0.0.1:8000/v1/systemone \
    -H "Content-Type: application/json" \
    -d '{
        "state": "The headphones arrived a day early and sound amazing. The battery lasts all week, and I have already recommended them to two friends.",
        "questions": {
            "topic": {
                "type": "choice",
                "instructions": "What is this message about?",
                "criteria": {
                    "praise": "Compliments about a product or service",
                    "question": "Asks for information or help",
                    "complaint": "Reports a problem"
                }
            },
            "recommend": {
                "type": "noul",
                "instructions": "Would the customer recommend the product?"
            },
            "satisfaction": {
                "type": "score",
                "instructions": "How satisfied is the customer?",
                "criteria": ["Unhappy", "Neutral", "Happy", "Delighted"]
            }
        }
    }'
```

The response answers each question under its name (probabilities rounded here):

```json
{
    "model": "vllm-sr:d3-flash:9b:mirai:mirai-m:4",
    "answers": {
        "topic": {
            "type": "choice",
            "choice": "praise",
            "probabilities": {"praise": 0.9995, "question": 0.0001, "complaint": 0.0004},
            "confidence": 0.9957
        },
        "recommend": {
            "type": "noul",
            "noul": 0.9987
        },
        "satisfaction": {
            "type": "score",
            "score": 2.8875,
            "probabilities": {"0": 0.0005, "1": 0.0015, "2": 0.1080, "3": 0.8900},
            "confidence": 0.7420,
            "legend": {"0": "Unhappy", "1": "Neutral", "2": "Happy", "3": "Delighted"}
        }
    },
    "usage": {"input_tokens": 374, "output_tokens": 0}
}
```

Compared to the TypeSafe API, the server is text only: `state`, `instructions`, and criteria are strings, and there are no `assets` or `box` questions. `model` is optional and ignored, since the loaded model answers. Errors use the same OpenAI-style body as chat completions: an invalid question is rejected with status 400 and names it, for example `"param": "questions.satisfaction"`.

</blockquote>
</details>

## SDK


<details>
<summary>Rust</summary>
<br>

Add the dependency:

```toml
[dependencies]
uzu = { git = "https://github.com/trymirai/uzu", branch = "main", package = "uzu" }
```

Run the code below:

```rust
use std::io::{self, Write};

use uzu::{
    engine::{Engine, EngineConfig},
    types::session::chat::{ChatConfig, ChatMessage, ChatReplyConfig},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine_config = EngineConfig::default();
    let engine = Engine::new(engine_config).await?;

    let model = engine.model("trymirai/Qwen3.5-0.8B-M".to_string()).await?.ok_or("Model not found")?;
    let downloader = engine.download(&model).await?;
    while let Some(update) = downloader.next().await {
        print!("\r\u{001B}[2KDownload progress: {:.2}%", update.progress() * 100.0);
        io::stdout().flush()?;
    }
    println!();

    let session = engine.chat(model, ChatConfig::default()).await?;

    let messages = vec![
        ChatMessage::system().with_text("You are a helpful assistant".to_string()),
        ChatMessage::user().with_text("Tell me a short, funny story about a robot".to_string()),
    ];

    let replies = session.reply(messages, ChatReplyConfig::default()).await?;
    if let Some(reply) = replies.last() {
        println!("Reasoning: {}", reply.message.reasoning().unwrap_or_default());
        println!("Text: {}", reply.message.text().unwrap_or_default());
    }

    Ok(())
}
```

</details>

<details>
<summary>Python</summary>
<br>

Add the dependency:

```bash
uv add uzu==0.7.20
```

Run the code below:

```python
import asyncio

from uzu import ChatConfig, ChatMessage, ChatReplyConfig, Engine, EngineConfig


async def main() -> None:
    engine_config = EngineConfig.create()
    engine = await Engine.create(engine_config)

    model = await engine.model("trymirai/Qwen3.5-0.8B-M")
    if model is None:
        return

    async for update in (await engine.download(model)).iterator():
        print(f"\rDownload progress: {update.progress:.2%}", end="", flush=True)
    print()

    session = await engine.chat(model, ChatConfig.create())

    messages = [
        ChatMessage.system().with_text("You are a helpful assistant"),
        ChatMessage.user().with_text("Tell me a short, funny story about a robot"),
    ]

    replies = await session.reply(messages, ChatReplyConfig.create())
    if not replies:
        return

    message = replies[-1].message
    print(f"Reasoning: {message.reasoning}")
    print(f"Text: {message.text}")


if __name__ == "__main__":
    asyncio.run(main())
```

</details>

<details>
<summary>Swift</summary>
<br>

Add the dependency:

```swift
dependencies: [
    .package(url: "https://github.com/trymirai/uzu.git", from: "0.7.20")
]
```

Run the code below:

```swift
import Foundation
import Uzu

public func runQuickStart() async throws {
    let engineConfig = EngineConfig.create()
    let engine = try await Engine.create(config: engineConfig)
    
    guard let model = try await engine.model(identifier: "trymirai/Qwen3.5-0.8B-M") else {
        return
    }
    
    for try await update in try await engine.download(model: model).iterator() {
        print(String(format: "\r\u{001B}[2KDownload progress: %.2f%%", update.progress() * 100), terminator: "")
        fflush(stdout)
    }
    print()
    
    let session = try await engine.chat(model: model, config: .create())
    
    let messages = [
        ChatMessage.system().withText(text: "You are a helpful assistant"),
        ChatMessage.user().withText(text: "Tell me a short, funny story about a robot")
    ]
    
    let reply = try await session.reply(input: messages, config: .create())
    guard let message = reply.last?.message else {
        return
    }
    
    print("Reasoning: \(message.reasoning() ?? "empty")")
    print("Text: \(message.text() ?? "empty")")
}
```

</details>

<details>
<summary>TypeScript</summary>
<br>

Add the dependency:

```bash
pnpm add @trymirai/uzu@0.7.20
```

Run the code below:

```ts
import { ChatConfig, ChatMessage, ChatReplyConfig, Engine, EngineConfig } from '@trymirai/uzu';

async function main() {
    let engineConfig = EngineConfig.create();
    let engine = await Engine.create(engineConfig);

    let model = await engine.model('trymirai/Qwen3.5-0.8B-M');
    if (!model) {
        throw new Error('Model not found');
    }

    for await (const update of await engine.download(model)) {
        process.stdout.write(`\rDownload progress: ${(update.progress * 100).toFixed(2)}%`);
    }
    console.log();

    let session = await engine.chat(model, ChatConfig.create());

    let messages = [
        ChatMessage.system().withText('You are a helpful assistant'),
        ChatMessage.user().withText('Tell me a short, funny story about a robot')
    ];

    let reply = await session.reply(messages, ChatReplyConfig.create());
    let message = reply[0]?.message;

    if (message) {
        console.log('Reasoning: ', message.reasoning);
        console.log('Text: ', message.text);
    }
}

main().catch((error) => {
    console.error(error);
});
```

</details>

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

## Development

`uzu` is a Rust crate with bindings for Swift and Kotlin ([uniffi-rs](https://github.com/mozilla/uniffi-rs)), Python ([pyo3](https://github.com/PyO3/pyo3)) and TypeScript ([napi-rs](https://github.com/napi-rs/napi-rs)). It runs on Metal, Vulkan (experimental) and CPU.

`cargo tools` covers setup, builds, tests and examples for every language:

```bash
cargo tools setup                        # rustup, uv, pnpm, Rust targets, Metal toolchain, ...
cargo tools install typescript           # language-specific dependencies
cargo tools build rust --targets apple
cargo tools test python
cargo tools example swift chat
cargo run --release -p cli               # the CLI from source, same arguments as mirai
```

<details>
<summary>Vulkan on Linux and Windows</summary>

The Vulkan backend does not yet match the quality and stability of the Metal backend. It needs:

- the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) through `VULKAN_SDK`, or Slang 2026.17 or newer through `SLANG_DIR`, or `SLANG_INCLUDE_DIR` and `SLANG_LIB_DIR`
- libclang, which Windows finds through `LIBCLANG_PATH`
- a Vulkan 1.3 driver: a GPU's, or Mesa's lavapipe, which runs Vulkan on the CPU
- `VK_LAYER_KHRONOS_validation` (part of the SDK) for the library tests

On Linux, `nix develop` provides everything but the GPU driver.

</details>

## Formal verification with Lean

The branch `darkolorin-lean` uses [Lean 4](https://lean-lang.org), a language in which a computer checks every step of a
proof. Everything is in [`formal/`](formal).

**The idea.** A test runs the engine on some inputs. A proof covers all of them: every prompt length, every matrix size
and every order in which GPU threads can run. We use proofs where a mistake is silent, which means wrong tokens or
corrupted memory instead of a crash. We also use them for speed: a proof shows which work can safely run in parallel, and
a model of the GPU's limits shows where a kernel is far from the fastest possible time.

**What a proof is about.** There are three kinds, and each is tied to the real code in its own way:

| Subject | Where the Lean code comes from | What ties it to the engine |
| --- | --- | --- |
| Algorithms: prefill plan, KV cache, allocator, sampling, GPU barriers, speed limits | Written by hand | For most of them, Lean computes test vectors and the engine's own functions have to give the same results |
| Rust functions | Translated from the engine's source by [Charon and Aeneas](https://github.com/AeneasVerif/aeneas) | The translation is repeated and compared |
| Metal kernels | Taken from the Metal compiler's output (AIR) | The extraction is repeated and compared, and the kernels run in Lean and on the GPU with the same inputs |

**How a change is made:**

1. Say in Lean what the code has to do, for every size it can get.
2. Try to prove it. Where the proof fails, there is a bug, or an assumption that nobody wrote down.
3. Fix the code, or make the engine check the assumption.
4. For speed, compare measured times with the limits of the model, change the worst case, prove the new rule safe, and
   measure again. A prediction does not count as a result.
5. Run all checks. If the code changes later, they fail until the model and the proof fit again.

**What it has given so far:**

- *Bugs fixed:* the loader accepted weights that no kernel can compute correctly, large sampling values became invalid on
  their way to the GPU, and a barrier in the KV cache update did not promise the memory order that the kernel needs.
- *Compiled kernels:* twelve are proved correct up to rounding, with no data race and no access outside a buffer. For the
  other 525 that compute or rotate a matrix product, among them those for the matrix unit of M5 and later, it is proved
  where they write: only inside their own columns of the output. Parts of a stacked projection can therefore run at the
  same time.
- *Speed on an M3 Ultra:* some quantized matrix products take up to 2.2 times less time, attention for short prompts up to
  4.7 times less, and stacked projections up to 29% less. These are times of single operations. In the one model measured
  end to end, the first token of a follow-up message came up to 6.5% sooner, and decoding speed did not change measurably.

**What is not proved:**

- What most kernels compute, among them the large matrix products and attention, and everything that uses the matrix unit
  of M5 and later. Speed on those chips is not measured yet either.
- Rounding errors, that kernels finish, and the whole model from prompt to token.
- We trust Lean itself, the Rust compiler, the two translators, our definition of AIR, the script that finds the writes of
  a kernel, and everything Apple does after AIR.

**Run the checks.** You need an Apple silicon Mac with Xcode, the engine's Rust toolchain and
[elan](https://github.com/leanprover/elan), which installs the right Lean version:

```bash
brew install elan-init
formal/check.sh           # proofs, compiled kernels, and the engine and GPU against the model
formal/check.sh --rust    # also the translated Rust; needs Charon and Aeneas
```

[`formal/README.md`](formal/README.md) lists every theorem and what it assumes. [`formal/PLAN.md`](formal/PLAN.md) has the
plan, the measurements and what comes next.

## Troubleshooting

If you experience any problems, please contact us via [Discord](https://discord.com/invite/trymirai) or [email](mailto:contact@getmirai.co).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
