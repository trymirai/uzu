# {{ title }}

{{ intro }}

{% if has_multiple_languages %}{% set charts = "docs/images/benchmarks" %}{% else %}{% set charts = "https://raw.githubusercontent.com/trymirai/uzu/main/docs/images/benchmarks" %}{% endif -%}
[![Qwen4 35B A3B output speed, input speed and memory on Apple M5 Max]({{ charts }}/qwen4-35b-a3b-m5-max.png)](https://trymirai.com/models/trymirai-qwen4-35b-a3b-m?device=macos-m5-max)

<details>
<summary>Apple M4 Max</summary>

[![Qwen4 35B A3B output speed, input speed and memory on Apple M4 Max]({{ charts }}/qwen4-35b-a3b-m4-max.png)](https://trymirai.com/models/trymirai-qwen4-35b-a3b-m?device=macos-m4-max)

</details>

For more benchmarks details, see [trymirai.com/metrics](https://trymirai.com/metrics).

## Mirai Quantization

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-M"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-M" src="{{ charts }}/qwen3.8-27b-m-kl-vs-size.png" width="70%"></a>
</p>

<details>
<summary>Mirai-L and Mirai-S</summary>

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-L"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-L" src="{{ charts }}/qwen3.8-27b-l-kl-vs-size.png" width="70%"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-S"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-S" src="{{ charts }}/qwen3.8-27b-s-kl-vs-size.png" width="70%"></a>
</p>

</details>

We designed our quantization format with the goal of maximising decode performance, and we deliberately traded off rate/distortion profile for hardware friendliness. Read how it works in the [blog post](https://trymirai.com/blog/quantization), and find every Mirai checkpoint in our [Hugging Face collections](https://huggingface.co/trymirai/collections). Checkpoints are exported to the uzu format with [lalamo](https://github.com/trymirai/lalamo).
{% if has_multiple_languages %}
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
{% endif %}
## SDK

{% for language in languages %}
<details>
<summary>{{ language.display }}</summary>
<br>

Add the dependency:

{{ language.dependency }}

Run the code below:

```{{ language.code_fence }}
{{ language.quick_start }}
```

</details>
{% endfor %}
<br>

Everything from model downloading to inference configuration is handled automatically. Refer to the [documentation](https://docs.trymirai.com) for more examples and details on how to customize each step of the process.
{% if has_multiple_languages %}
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
{% endif %}
## Troubleshooting

If you experience any problems, please contact us via [Discord](https://discord.com/invite/trymirai) or [email](mailto:contact@getmirai.co).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
