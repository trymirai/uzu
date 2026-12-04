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
<summary>Python</summary>
<br>

Add the dependency:

```bash
uv add uzu==0.7.7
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

<br>

Everything from model downloading to inference configuration is handled automatically. Refer to the [documentation](https://docs.trymirai.com) for more examples and details on how to customize each step of the process.

## Troubleshooting

If you experience any problems, please contact us via [Discord](https://discord.com/invite/trymirai) or [email](mailto:contact@getmirai.co).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
