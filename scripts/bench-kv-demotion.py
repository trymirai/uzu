#!/usr/bin/env python3
"""Measures KV cache demotion (old INT8 rows become INT4) on this Mac and prints the results as Markdown tables.

    scripts/bench-kv-demotion.py            memory, speed and quality on Qwen3.5-9B, about an hour on an M1 Max
    scripts/bench-kv-demotion.py --quick    a few minutes on Qwen3.5-0.8B, only to see that everything works
    scripts/bench-kv-demotion.py --with-27b also time Qwen3.8-27B, needs 32 GB of memory

Missing models are downloaded. The tables and the raw results go to target/kv-demotion/. The report names the chip, the
memory size and the macOS version, but nothing about the user. Interrupting the run prints what is measured so far.
Leave the Mac alone while it runs: other GPU work changes the timings.

INT4 rows are read by SIMD kernels only. On a GPU with MXU (M5 and newer) every comparison therefore runs with
UZU_ATTENTION_MXU=0, and the usual INT8 attention on MXU is timed next to it.
"""

import argparse
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "kv-demotion"

MODEL_9B = "trymirai/Qwen3.5-9B-M"
MODEL_27B = "trymirai/Qwen3.8-27B-M"
MODEL_SMALL = "trymirai/Qwen3.5-0.8B-M"

# Values of UZU_KV_DEMOTION: demote all that may be, and never demote.
ARMS = {"int4": "1:0:256", "int8": "1000000"}

ANSI = re.compile(r"\x1b\[[0-9;]*m")
DEMOTION = re.compile(r"KVDemotionReport \{.*total_demoted_tokens: (\d+), forecast_bytes: (\d+)")


def command_output(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        return ""


def device_info():
    displays = json.loads(command_output("system_profiler", "SPDisplaysDataType", "-json") or "{}")
    gpus = displays.get("SPDisplaysDataType", [])
    is_dirty = bool(command_output("git", "status", "--porcelain", "--untracked-files=no"))
    return {
        "chip": command_output("sysctl", "-n", "machdep.cpu.brand_string"),
        "gpu_cores": next((gpu["sppci_cores"] for gpu in gpus if "sppci_cores" in gpu), "?"),
        "memory_gb": round(int(command_output("sysctl", "-n", "hw.memsize") or 0) / 2**30),
        "macos": platform.mac_ver()[0],
        "commit": command_output("git", "rev-parse", "--short", "HEAD") + (" + local changes" if is_dirty else ""),
        "on_battery": "Battery Power" in command_output("pmset", "-g", "batt"),
        "low_power": bool(re.search(r"lowpowermode\s+1", command_output("pmset", "-g"))),
    }


def build():
    """Builds both test binaries and returns their paths."""
    paths = {}
    for name, arguments in {
        "engine": ["-p", "uzu-engine", "--lib"],
        "chat": ["-p", "uzu", "--test", "kv_demotion"],
    }.items():
        print(f"Building the {name} tests...", flush=True)
        command = ["cargo", "test", *arguments, "--no-run", "--message-format=json-render-diagnostics"]
        result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True)
        if result.returncode != 0:
            sys.exit(f"The build failed: {' '.join(command)}")
        messages = (json.loads(line) for line in result.stdout.splitlines() if line.startswith("{"))
        paths[name] = [message["executable"] for message in messages if message.get("executable")][-1]
    return paths


def write_text():
    """The same commit gives the same text on every machine."""
    files = command_output("git", "ls-files", "docs/*.md", "*.md", "crates/uzu-engine/src/*.rs").splitlines()
    text = "\n".join((ROOT / file).read_text(errors="replace") for file in files if (ROOT / file).is_file())
    path = OUTPUT / "text.txt"
    path.write_text(text[:900_000])
    return path


class Runner:
    def __init__(self, binaries, raw_path):
        self.binaries = binaries
        self.raw_path = raw_path
        self.records = []
        self.has_mxu = False

    def add(self, record):
        self.records.append(record)
        with self.raw_path.open("a") as file:
            file.write(json.dumps(record) + "\n")

    def run(self, title, binary, test, variables, **labels):
        """Runs one test and keeps the results it prints. A failure is a result too, and the other tests go on."""
        print(f"[{datetime.now():%H:%M}] {title}", end=" ", flush=True)
        start = time.monotonic()
        environment = {**os.environ, **{key: str(value) for key, value in variables.items()}}
        process = subprocess.Popen(
            [self.binaries[binary], test, "--ignored", "--nocapture"],
            cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        )
        demotion = None
        problems = []
        try:
            for line in process.stdout:
                line = ANSI.sub("", line)
                if match := DEMOTION.search(line):
                    demotion = {"int4_tokens": int(match[1]), "kv_bytes": int(match[2])}
                elif line.startswith("RESULT "):
                    self.add({**json.loads(line[len("RESULT "):]), **labels, "demotion": demotion})
                elif "panicked" in line or "error" in line.lower():
                    problems.append(line.strip()[:300])
            process.wait()
        except KeyboardInterrupt:
            process.kill()
            process.wait()
            raise
        if process.returncode != 0:
            self.add({"kind": "failure", "title": title, "problem": " / ".join(problems[:2]) or "no message", **labels})
        print(f"{'failed' if process.returncode else 'done'} in {time.monotonic() - start:.0f} s", flush=True)

    def of(self, kind, **labels):
        return [
            record for record in self.records
            if record["kind"] == kind and all(record.get(key) == value for key, value in labels.items())
        ]


def measure(runner, options, device):
    text = write_text()
    memory = device["memory_gb"]
    model = options.model or (MODEL_9B if memory >= 16 and not options.quick else MODEL_SMALL)
    short = 4096 if options.quick else 16384
    prefixes = [short] + ([65536] if memory >= 24 and not options.quick else [])

    attention = {"TEST_PREFIX": short} if options.quick else {}
    runner.run("Attention kernels", "engine", "mixed_attention_timing", attention, mxu="default")
    # Without INT4 support the test times INT8 alone, on MXU where there is one.
    timings = runner.of("attention")
    runner.has_mxu = bool(timings) and not any(record["int4_share"] > 0 for record in timings)
    runner.add({"kind": "device", **device, "mxu": runner.has_mxu, "model": model, "quick": options.quick})
    simd = {"UZU_ATTENTION_MXU": 0} if runner.has_mxu else {}
    if runner.has_mxu:
        runner.run("Attention kernels without MXU", "engine", "mixed_attention_timing", {**attention, **simd}, mxu="off")

    timed = [(model, prefix) for prefix in prefixes]
    if options.with_27b:
        if memory >= 32:
            timed.append((MODEL_27B, short))
        else:
            print(f"Skipping {MODEL_27B}: it needs 32 GB of memory")
    for name, prefix in timed:
        variables = {"TEST_MODEL": name, "TEST_TEXT": text, "TEST_PREFIX": prefix}
        title = f"{name.split('/')[1]}, {prefix} tokens"
        test = "demoted_cache_matches_int8_on_a_model"
        if runner.has_mxu:
            runner.run(f"{title}: INT8 on MXU", "engine", test, variables, model=name, mxu="default")
        runner.run(f"{title}: speed and next tokens", "engine", test, {**variables, **simd}, model=name, mxu="compared")
    variables = {"TEST_MODEL": model, "TEST_TEXT": text, "TEST_PREFIX": short, **simd}
    runner.run(
        "Next tokens, INT8 against INT8 with other rounding", "engine", "demoted_cache_matches_int8_on_a_model",
        {**variables, "TEST_CONTROL": 1}, model=model, mxu="control",
    )
    memory_prefix = 32768 if memory >= 24 and not options.quick else short
    runner.run(
        f"Memory, {memory_prefix} tokens", "engine", "demotion_shrinks_device_memory",
        {**variables, "TEST_PREFIX": memory_prefix}, model=model,
    )

    for test, title, count, block in [
        ("dependent_dialogues", "Dialogues", options.dialogues, 5),
        ("long_tool_loops", "Long tool loops", options.loops, 2),
    ]:
        for index, first in enumerate(range(0, count, block)):
            size = min(block, count - first)
            # Alternate which arm goes first, so that a drift of the clocks doesn't favour one of them.
            for arm in list(ARMS)[:: 1 if index % 2 else -1]:
                variables = {
                    "TEST_MODEL": model, "TEST_FIRST": first, "TEST_COUNT": size, "TEST_NOTES": options.notes,
                    "UZU_KV_DEMOTION": ARMS[arm], "RUST_LOG": "uzu=debug", **simd,
                }
                runner.run(f"{title} {first + 1}-{first + size} of {count}, {arm.upper()}", "chat", test, variables, arm=arm)


def table(header, rows):
    rows = [[str(cell) for cell in row] for row in [header, *rows]]
    widths = [max(len(row[column]) for row in rows) for column in range(len(header))]
    lines = [
        "| " + " | ".join(
            cell.ljust(width) if column == 0 else cell.rjust(width)
            for column, (cell, width) in enumerate(zip(row, widths))
        ) + " |"
        for row in rows
    ]
    separator = "|" + "|".join(
        "-" * (width + 2) if column == 0 else "-" * (width + 1) + ":" for column, width in enumerate(widths)
    ) + "|"
    return "\n".join([lines[0], separator, *lines[1:]])


def change(new, old):
    return f"{(new / old - 1) * 100:+.1f}%" if old else "?"


def paired_change(tasks, new, old):
    """The change of a sum over tasks, with a 95% interval from resampling whole tasks."""
    def ratio(chosen):
        return sum(new[task] for task in chosen) / sum(old[task] for task in chosen) - 1

    generator = random.Random(1)
    samples = sorted(ratio(generator.choices(tasks, k=len(tasks))) for _ in range(5000))
    interval = f" ({samples[125] * 100:+.1f}..{samples[4874] * 100:+.1f})" if len(tasks) > 2 else ""
    return f"{ratio(tasks) * 100:+.1f}%{interval}"


def by_arm(records, key):
    """Results by arm, for the tasks that both arms finished."""
    arms = {arm: {key(record): record for record in records if record["arm"] == arm} for arm in ARMS}
    shared = sorted(arms["int4"].keys() & arms["int8"].keys())
    return shared, arms["int4"], arms["int8"]


def decode_seconds(costs):
    return costs["output"] / costs["tps"] if costs["output"] and costs["tps"] else 0


def report(records):
    def of(kind, **labels):
        return [r for r in records if r["kind"] == kind and all(r.get(key) == value for key, value in labels.items())]

    device = of("device")[0] if of("device") else {}
    has_mxu = device.get("mxu", False)
    summary = []
    sections = []

    # Memory
    memory = {(r["demotes"], r["step"]): r for r in of("memory")}
    if (True, "80% demoted") in memory:
        rows = []
        for title, int8_step, int4_step in [
            (f"{memory[True, 'prefilled']['prefix']} tokens, 80% as INT4", "prefilled", "80% demoted"),
            ("the same after 8192 more tokens", "grown", "grown"),
        ]:
            int8, int4 = memory.get((False, int8_step)), memory.get((True, int4_step))
            if int8 and int4:
                rows.append([
                    title, f"{int8['mapped_mib']:.0f}", f"{int4['mapped_mib']:.0f}",
                    change(int4["mapped_mib"], int8["mapped_mib"]), f"{memory[True, 'prefilled']['device_mib']:.0f}"
                    if int4_step == "80% demoted" else "", f"{int4['device_mib']:.0f}",
                ])
        summary.append(["KV memory, " + rows[0][0], f"{rows[0][1]} MiB", f"{rows[0][2]} MiB", rows[0][3]])
        header = ["Cache", "INT8 KV, MiB", "INT4 KV, MiB", "Change", "Metal before, MiB", "Metal after, MiB"]
        sections.append(("Memory", "\"Metal\" is what the device really holds for the cache.", table(header, rows)))

    # Whole passes
    rows = []
    for r in of("pass", mxu="compared"):
        if "int4_ms" not in r or r["case"] == "none":
            continue
        name = r["model"].split("/")[-1]
        row = [
            f"{name}, {r['prefix']} tokens", r["rows"], f"{r['int4_share'] * 100:.0f}%", f"{r['int8_ms']:.2f}",
            f"{r['int4_ms']:.2f}", change(r["int4_ms"], r["int8_ms"]),
        ]
        if has_mxu:
            usual = of("pass", mxu="default", model=r["model"], prefix=r["prefix"], rows=r["rows"])
            row += [f"{usual[0]['int8_ms']:.2f}", change(r["int4_ms"], usual[0]["int8_ms"])] if usual else ["?", "?"]
        rows.append(row)
        if r["case"] == "contiguous" and r["rows"] in (1, 8):
            title = f"Pass of {r['rows']} token{'s' if r['rows'] > 1 else ''}, {row[0]}"
            summary.append([title, f"{row[3]} ms", f"{row[4]} ms", row[5]])
            if has_mxu and row[-1] != "?":
                summary.append([title + ", INT8 on MXU", f"{row[-2]} ms", f"{row[4]} ms", row[-1]])
    if rows:
        header = ["Model and context", "Tokens in pass", "INT4 share", "INT8, ms", "INT4, ms", "Change"]
        header += ["INT8 on MXU, ms", "INT4 against MXU"] if has_mxu else []
        noise = [abs(r["int4_ms"] / r["int8_ms"] - 1) * 100 for r in of("pass", case="none") if "int4_ms" in r]
        note = "GPU time of the whole model, median."
        if noise:
            note += f" Two equal INT8 caches differ by up to {max(noise):.1f}%, so smaller changes mean nothing."
        sections.append(("Speed of the model", note, table(header, rows)))

    # Attention alone
    compared = of("attention", mxu="off" if has_mxu else "default")
    times = {(r["q_heads"], r["prefix"], r["rows"], round(r["int4_share"], 1)): r["us"] for r in compared}
    usual = {(r["q_heads"], r["prefix"], r["rows"]): r["us"] for r in of("attention", mxu="default")}
    rows = []
    for key in sorted({key[:3] for key in times}):
        int8 = times[(*key, 0.0)]
        row = [f"{key[0]} heads, {key[1]} tokens", key[2], f"{int8:.0f}"]
        row += [change(times[(*key, share)], int8) if (*key, share) in times else "?" for share in (0.4, 0.8)]
        if has_mxu:
            row += [f"{usual[key]:.0f}", change(times[(*key, 0.8)], usual[key]) if (*key, 0.8) in times else "?"]
        rows.append(row)
    if rows:
        header = ["Attention and context", "Tokens in pass", "INT8, us", "40% INT4", "80% INT4"]
        header += ["INT8 on MXU, us", "80% INT4 against MXU"] if has_mxu else []
        sections.append(("Speed of attention alone", "One layer, GPU time, median.", table(header, rows)))

    # Next tokens
    rows = []
    for r in of("kl"):
        if r["case"] == "none" and not r["control"]:
            continue
        rows.append([
            f"{r['model'].split('/')[-1]}, {r['prefix']} tokens", "INT8, other rounding" if r["control"] else
            f"{r['int4_share'] * 100:.0f}% INT4", "copied text" if r["text"] == "copy" else "new text",
            f"{r['median_kl']:.1e}", f"{r['mean_kl']:.1e}", f"{r['max_kl']:.2f}", f"{r['top1'] * 100:.1f}%",
            f"{r['nll_int4'] - r['nll_int8']:+.4f}",
        ])
    if rows:
        header = ["Model and context", "Cache", "Text", "Median KL", "Mean KL", "Max KL", "Same top token", "NLL change"]
        note = (
            "Against the INT8 cache, 256 tokens each. \"INT8, other rounding\" is a cache that differs only in how the "
            "prefill was cut into chunks: it shows how much the model amplifies tiny differences."
        )
        sections.append(("Next-token predictions", note, table(header, rows)))

    # Dialogues
    shared, int4, int8 = by_arm(of("dialogue"), lambda r: (r["task"], r["turn"]))
    if shared:
        def dialogue_row(title, value, ratio=False):
            new, old = defaultdict(float), defaultdict(float)
            for key in shared:
                if key[1] > 0 or not ratio:
                    new[key[0]] += value(int4[key])
                    old[key[0]] += value(int8[key])
            totals = sum(old.values()), sum(new.values())
            return title, totals, paired_change(sorted(new), new, old) if ratio and totals[0] else ""

        def is_tool_call(r):
            return "ToolCalls" in (r["costs"]["finish"] or "")

        questions = len(shared)
        rows = []
        for title, (old, new), note in [
            dialogue_row(f"Correct answers of {questions}", lambda r: r["ok"]),
            dialogue_row("Wrong numbers", lambda r: not r["ok"] and not is_tool_call(r)),
            dialogue_row("Tool call instead of an answer", is_tool_call),
            dialogue_row("Tokens written in follow-up turns", lambda r: r["costs"]["output"], ratio=True),
        ]:
            rows.append([title, f"{old:.0f}", f"{new:.0f}", note or f"{new - old:+.0f}"])
        summary.append(["Dialogues: " + rows[0][0].lower(), *rows[0][1:]])
        speeds = pass_speed([(int4[key], int8[key]) for key in shared if key[1] in (1, 3)])
        if speeds:
            rows.append(["Decode step on demoted turns, ms", *speeds])
        note = "Four dependent questions per dialogue, up to 8K tokens. In brackets: 95% interval."
        sections.append(("Dialogues", note, table(["Result", "INT8", "INT4", "Change"], rows)))

    # Long tool loops
    shared, int4, int8 = by_arm(of("loop"), lambda r: r["task"])
    if shared:
        tasks = len(shared)
        rows = []
        for title, value in [
            (f"Whole task correct, of {tasks}", lambda r: r["total_ok"] and all(r["recall_ok"])),
            (f"Running total correct, of {tasks}", lambda r: r["total_ok"]),
            (f"Old notes recalled, of {2 * tasks}", lambda r: sum(r["recall_ok"])),
            ("Notes loaded twice", lambda r: r["repeated"]),
            ("Wrong tool calls", lambda r: r["wrong"]),
            ("Steps", lambda r: r["steps"]),
        ]:
            old, new = (sum(value(arm[task]) for task in shared) for arm in (int8, int4))
            rows.append([title, old, new, f"{new - old:+d}"])
        summary += [["Tool loops: " + row[0][0].lower() + row[0][1:], *row[1:]] for row in rows[:3]]
        old, new = ({task: arm[task]["output"] for task in shared} for arm in (int8, int4))
        rows.append(["Tokens written", sum(old.values()), sum(new.values()), paired_change(shared, new, old)])
        summary.append(["Tool loops: tokens written", *rows[-1][1:]])
        steps, step4, step8 = by_arm(of("loop_step"), lambda r: (r["task"], r["step"]))
        steps = [key for key in steps if key[0] in shared]
        speeds = pass_speed([(step4[key], step8[key]) for key in steps if key[1] > 3])
        if speeds:
            rows.append(["Decode step, ms", *speeds])
        last = [(max(k for k in steps if k[0] == task)) for task in shared]
        demotion = [step4[key]["demotion"] for key in last if step4[key]["demotion"]]
        context = statistics.median(r["context"] for r in int4.values())
        note = f"One user turn with {int4[shared[0]]['notes']} chained tool calls, about {context:.0f} tokens in the end"
        if demotion:
            note += f", of which {statistics.median(d['int4_tokens'] for d in demotion):.0f} as INT4"
        sections.append(("Long tool loops", note + ".", table(["Result", "INT8", "INT4", "Change"], rows)))

    lines = ["# KV cache demotion: INT8 against INT4", ""]
    if device:
        gpu = "SIMD kernels instead of MXU for both formats" if has_mxu else "no MXU"
        lines.append(
            f"{device['chip']}, {device['gpu_cores']} GPU cores, {device['memory_gb']} GB, macOS {device['macos']}, "
            f"{gpu}. Commit {device['commit']}. Chat model {device['model'].split('/')[-1]}."
        )
        if device["on_battery"] or device["low_power"]:
            lines.append("\n**Ran on battery or in low power mode, so the timings may be off.**")
        if device["quick"]:
            lines.append("\n**A quick run on a small model, only to see that everything works: no conclusions from it.**")
    if summary:
        lines += ["", "## Summary", "", "INT4 share about 80%.", "", table(["Measure", "INT8", "INT4", "Change"], summary)]
    for title, note, body in sections:
        lines += ["", f"## {title}", "", note, "", body]
    failures = of("failure")
    if failures:
        lines += ["", "## Failed", ""] + [f"- {r['title']}: {r['problem']}" for r in failures]
    return "\n".join(lines) + "\n"


def pass_speed(pairs):
    """Decode time per pass, or per token without a speculator, in both arms, as cells of a table."""
    cells = []
    for index in (1, 0):
        costs = [pair[index]["costs"] for pair in pairs if decode_seconds(pair[index]["costs"])]
        steps = sum(cost["passes"] or cost["output"] for cost in costs)
        if not steps:
            return None
        cells.append(sum(map(decode_seconds, costs)) / steps * 1000)
    return [f"{cells[0]:.1f}", f"{cells[1]:.1f}", change(cells[1], cells[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="a few minutes on the 0.8B model, only to see that everything works")
    parser.add_argument("--with-27b", action="store_true", help="also time Qwen3.8-27B")
    parser.add_argument("--model", help="model instead of the 9B, a repository id")
    parser.add_argument("--dialogues", type=int, help="dialogues per arm (default 10)")
    parser.add_argument("--loops", type=int, help="long tool loops per arm (default 8)")
    parser.add_argument("--notes", type=int, help="tool calls in a loop (default 48)")
    parser.add_argument("--report", type=Path, metavar="JSONL", help="only print the tables of an earlier run")
    options = parser.parse_args()
    if options.report:
        print(report([json.loads(line) for line in options.report.read_text().splitlines()]))
        return
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("This needs a Mac with Apple silicon")
    for name, quick, full in [("dialogues", 1, 10), ("loops", 1, 8), ("notes", 12, 48)]:
        if getattr(options, name) is None:
            setattr(options, name, quick if options.quick else full)

    device = device_info()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"\W+", "-", device["chip"].lower()) + f"-{datetime.now():%Y%m%d-%H%M}"
    runner = Runner(build(), OUTPUT / f"{stem}.jsonl")
    # Ends with this script.
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    if device["on_battery"] or device["low_power"]:
        print("Warning: on battery or in low power mode the timings may be off")
    try:
        measure(runner, options, device)
    except KeyboardInterrupt:
        print("\nInterrupted, reporting what is there")
    text = report(runner.records)
    path = OUTPUT / f"{stem}.md"
    path.write_text(text)
    print(f"\n{text}\nSaved to {path}")


if __name__ == "__main__":
    main()
