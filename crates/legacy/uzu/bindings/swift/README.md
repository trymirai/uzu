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
<summary>Swift</summary>
<br>

Add the dependency:

```swift
dependencies: [
    .package(url: "https://github.com/trymirai/uzu.git", from: "0.7.7")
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

<br>

Everything from model downloading to inference configuration is handled automatically. Refer to the [documentation](https://docs.trymirai.com) for more examples and details on how to customize each step of the process.

## Troubleshooting

If you experience any problems, please contact us via [Discord](https://discord.com/invite/trymirai) or [email](mailto:contact@getmirai.co).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
