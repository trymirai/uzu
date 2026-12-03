# uzu-cli

A **llama.cpp-style command line** for the [uzu](https://github.com/trymirai/uzu) inference engine.
Run Mirai-quantized models (for example `Qwen3.8-27B-S`) on Apple silicon with the flags you already
know from `llama-cli`: `-m`, `-p`, `-n`, `-c`, `--temp`, `--top-k`, `-r`, and so on.

It is a thin front end over the unchanged uzu engine, so **generation speed and maximum context length are the
same as the stock `mirai` CLI**. Nothing in the model, kernels, or KV cache is modified.

- Every option has a short and a long form (`-m` / `--model`).
- llama.cpp flags that make no sense here (threads, GPU layers, mmap, ...) are accepted and ignored with a warning, so
  command lines copied from llama.cpp docs still run.
- llama.cpp samplers uzu cannot do yet fail with a clear error. They are never silently ignored.

Requires macOS on Apple silicon. Other platforms are not supported by the Mirai quantized models.

## Build

### 1. Prerequisites

| Need | How |
|---|---|
| Xcode (full app, not only Command Line Tools) | App Store, then `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer` |
| Metal Toolchain | `xcodebuild -downloadComponent MetalToolchain` (about 1 GB, one time) |
| Rust | [rustup.rs](https://rustup.rs). The repo's `rust-toolchain.toml` selects the right nightly and installs it on first build |

Check the Metal compiler works: `xcrun metal --version`.

### 2. Compile

```sh
git clone https://github.com/Nandraj/uzu-llamacpp-flags.git
cd uzu-llamacpp-flags
git checkout feature/llama-cpp-flags      # until it is merged to main
cargo build --release -p uzu-cli
```

The first build downloads the toolchain and compiles the Metal kernels, which takes several minutes. Later builds are
incremental. The binary is `target/release/uzu-cli`.

### 3. Install (optional)

```sh
cp target/release/uzu-cli /usr/local/bin/        # or any folder on your PATH
```

### 4. Test

```sh
cargo test --release -p uzu-cli
```

### Model folders outside `~/.cache/mirai`

Models that `mirai` downloaded work from their cache folder as they are. If you move or copy a model somewhere else,
uzu also needs a small `encoding.json` next to `config.json`, because Mirai normally takes the chat format from its
online catalog. For Qwen3.8 models:

```sh
echo '{"name":"qwen3.8","type":"hanashi"}' > /path/to/model/<hash>/encoding.json
```

(The `name` is the model family, as listed in `~/.cache/mirai/registry.json` under `"encoding"`.) You can pass either the
`<hash>` folder, the folder above it, or the `model.safetensors` file to `-m`. If the file is missing, `uzu-cli` tells you
exactly this.

## Use

`-m` takes the model **folder**, the `model.safetensors` file inside it, a Hugging Face repo id, or a Mirai registry id.
Models downloaded by `mirai` live under `~/.cache/mirai/models/mirai/`.

```sh
M=~/.cache/mirai/models/mirai/alibaba-qwen3.8-27b-mirai-mirai-s-2/<hash>

# one question, then exit
uzu-cli -m $M -p "Explain KV caching in two sentences." -o

# chat (no prompt means conversation mode; end a line with \ to continue it)
uzu-cli -m $M -S "You are a concise assistant."

# deterministic, no thinking, 256 tokens
uzu-cli -m $M -p "Write a haiku about rain" -g -B 0 -n 256 -o

# long context: read a big file as the prompt, use the model's maximum context
uzu-cli -m $M -f report.txt -c max -o

# stop at a blank line (bash/zsh $'..' quoting), custom sampling
uzu-cli -m $M -p "List fruits:" -r $'\n\n' -T 0.8 -K 40 -P 0.95 -R 1.1 -o

# structured output
uzu-cli -m $M -p "Give a person" -j '{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}' -o
```

When no `-p`/`-f` is given, `uzu-cli` starts a conversation. With a prompt it answers, then keeps chatting
only if you pass `-i` (or `--interactive-first` to type first). `-o` answers once and exits. Ctrl-C stops the current reply.

After each reply a timing line goes to stderr:

```
[ prompt: 29 tokens (0 cached), 224.01 t/s | generation: 1725 tokens, 36.43 t/s | ttft 0.13 s ]
```

### Options

| Short | Long | What it does |
|---|---|---|
| `-m` | `--model` | Model folder, weights file, HF repo id, or registry id (required) |
| `-p` | `--prompt` | Prompt text |
| `-f` | `--file` | Read prompt from a file |
| `-S` | `--system-prompt` (`-sys`) | System prompt |
| `-F` | `--system-prompt-file` (`-sysf`) | System prompt from a file |
| `-n` | `--predict` | Max new tokens per reply. `-1`/`-2` = no limit |
| `-c` | `--ctx-size` | Context tokens. `0` = model default, `max` = model maximum |
| `-s` | `--seed` | Sampling seed (`-1` = engine default) |
| `-T` | `--temp` | Temperature. `0` = greedy |
| `-K` | `--top-k` | Top-k (`0` = off) |
| `-P` | `--top-p` | Top-p (`1.0` = off) |
| `-M` | `--min-p` | Min-p (`0` = off) |
| `-R` | `--repeat-penalty` | Repetition penalty (`1.0` = off) |
| `-L` | `--repeat-last-n` | Window for the penalty (default 64, `0` = off) |
| `-g` | `--greedy` | Greedy decoding |
| `-r` | `--reverse-prompt`, `--stop` | Stop string, repeatable |
| `-i` | `--conversation` (`-cnv`), `--interactive` | Multi-turn chat |
| `-N` | `--no-conversation` (`-no-cnv`) | Do not chat after the first reply |
| `-o` | `--single-turn` (`-st`) | Answer once and exit |
| `-a` | `--interactive-first` | Wait for input before the first reply |
| `-j` | `--json-schema` | Constrain output to a JSON schema |
| `-J` | `--json-schema-file` | Same, schema read from a file |
| `-Z` | `--json` | Constrain output to any valid JSON |
| `-x` | `--regex` | Constrain output to a regex |
| `-I` | `--image` | Attach an image (repeatable, vision models) |
| `-E` | `--reasoning-effort` | `disabled`, `default`, `low`, `medium`, `high`, `xhigh` |
| `-B` | `--reasoning-budget` | `0` turns thinking off |
| `-H` | `--hide-thinking` | Print only the answer |
| `-D` | `--no-display-prompt` | Do not echo the prompt in piped chat |
| `-v` | `--verbose-prompt` | Print the resolved settings |
| `-e` | `--escape` | Process `\n`, `\t`, `\\` in prompts |
| `-q` | `--no-perf` | Hide the timing line |
| `-h` / `-V` | `--help` / `--version` | |

Sampling flags you do not set keep the model's recommended values. Flags you set override just that value.

### llama.cpp compatibility

| llama.cpp flag | Behaviour |
|---|---|
| `-t`, `-tb`, `-ngl`, `-b`, `-ub`, `-fa`, `-ctk`, `-ctv`, `--mlock`, `--no-mmap`, `-np`, `--rope-*`, `--chat-template*`, `--samplers`, ... | Accepted, ignored, warning printed. The engine always runs on the GPU with its own kernels and uses the model's built-in chat template |
| `--presence-penalty`, `--frequency-penalty`, `--typical`, `--tfs`, `--mirostat*`, `--xtc-*`, `--dry-*`, `--top-n-sigma`, `--dynatemp-*`, `-l/--logit-bias`, `--ignore-eos` | **Not supported yet.** Error unless set to the neutral value (for example `--mirostat 0`). The GPU sampling kernel would need new code |
| `--grammar`, `--grammar-file` (GBNF) | **Not supported.** uzu constrains output with JSON schema or regex instead: use `-j`, `-J`, `-Z`, `-x` |
| Raw text completion (`--no-cnv` as plain continuation) | Not supported. Prompts always go through the chat template |

## Performance and context

`uzu-cli` calls the same engine as `mirai`, so speed matches it. Measured on an Apple M-series Mac with 16 GB, model
`Qwen3.8-27B-S` (2-bit, 9.6 GB), thinking off:

| Test | Result |
|---|---|
| Same prompt, default sampling, `mirai` | prefill 215.7 t/s, generation 39.1 t/s |
| Same prompt, default sampling, `uzu-cli` | prefill 224.0 t/s, generation 36.4 t/s |
| 33,120-token prompt, `-c max` | answered correctly (needle found), prefill 401 t/s, generation 15 t/s at that depth |
| Memory, `-c 32768` / `131072` / `max`, and the 33k prompt | about 10.9 GB resident in every case |

Generation speed varies with the text, because the model drafts several tokens per step and predictable text is
faster. Compare tools with the same prompt and `-g` for a fair run.

## Layout

```
crates/legacy/uzu-cli/
  src/args.rs           flags, llama.cpp spellings, ignored/unsupported lists
  src/sampling.rs       llama.cpp sampling values -> uzu sampling policy
  src/stream_filter.rs  stop strings and partial UTF-8 handling
  src/main.rs           model loading, chat loop, streaming output, timing
```

The engine and the stock `mirai` CLI are untouched, so you can merge upstream changes easily:

```sh
git fetch upstream && git merge upstream/main
```

## Roadmap

- GPU kernels for presence/frequency penalty, logit bias and `--ignore-eos`, then typical-p, mirostat, XTC and DRY, without slowing the existing sampler path.
- Raw completion mode.
