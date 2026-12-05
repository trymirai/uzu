#!/usr/bin/env python3
"""Convert benchman tags or saved JSON run files + nearby website metadata JSONs into perf.json.

Accepts `tag:POOL/NAME` (loaded via benchman) and `file:PATH` / `PATH` inputs,
with optional `@eng=ver,date=YYYY-MM-DD` metadata overrides. Later inputs override earlier ones.

Usage:
    export_perf -o perf.json \\
        tag:macs-fleet/0.7.6 \\
        tag:macs-fleet/mlx-0.32.5 \\
        runs/qwen4.json@uzu=0.7.8,splash=1.7.6,llamacpp=1.1.1
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Literal

import typer
from benchman.complete import Files, OrderedZshComplete, SingleCallFishComplete, completes
from benchman.run import complete_tags
from typer._click.shell_completion import add_completion_class

from export_perf.perf import (
    CheckpointQuality,
    DeviceInfo,
    DeviceMetrics,
    EngineResult,
    FamilyEntry,
    ModelEntry,
    PerfReport,
    VariantEntry,
    VendorEntry,
)

HERE = Path(__file__).resolve().parent.parent
LONDON = "oneoff/london-summary"
PREFILL_PROMPT = "oneoff/pp32768"
MIXTURES = {"mirai-mixture-fast": 21, "mirai-mixture-slow": 155}

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)
add_completion_class(OrderedZshComplete, "zsh")
add_completion_class(SingleCallFishComplete, "fish")


@dataclass(frozen=True, slots=True)
class _FleetHost:
    rank: int
    key: str
    name: str
    description: str | None
    chip: str
    os: str | None
    model_identifier: str | None


@dataclass(frozen=True, slots=True)
class _InputSpec:
    kind: str  # "file" | "tag"
    target: str  # file path or "POOL/NAME"
    versions: dict[str, str]
    date: str | None


@dataclass(frozen=True, slots=True)
class _ExtractedRun:
    speculative: bool
    dataset: str
    checkpoint: str
    speculator: str | None
    metrics: DeviceMetrics


@dataclass(slots=True)
class _EngineBuilder:
    version: str | None = None
    url: str | None = None
    speculative: bool | None = None
    dataset: str | None = None
    checkpoint: str | None = None
    speculator: str | None = None
    devices: dict[str, DeviceMetrics] = field(default_factory=dict)
    checkpoints: dict[str, CheckpointQuality] = field(default_factory=dict)

    def sort_key(self, eng: str, ordered_device_keys: list[str]) -> tuple[int, float, float, str]:
        """Pin uzu first, then fastest output_tps descending on flagship device."""
        if eng == "uzu":
            return (0, 0.0, 0.0, eng)
        if not self.devices:
            return (2, 0.0, 0.0, eng)
        lead_tps = 0.0
        for dk in ordered_device_keys:
            if dk in self.devices:
                lead_tps = self.devices[dk].output_tps
                break
        mean_tps = fmean(m.output_tps for m in self.devices.values())
        return (1, -lead_tps, -mean_tps, eng)

    def build(self, device_rank: dict[str, int]) -> EngineResult:
        return EngineResult(
            version=self.version,
            url=self.url,
            speculative=self.speculative,
            dataset=self.dataset,
            checkpoint=self.checkpoint,
            speculator=self.speculator,
            devices={
                dk: self.devices[dk]
                for dk in sorted(self.devices, key=lambda d: (device_rank.get(d, 99), d))
            },
            checkpoints=dict(self.checkpoints),
        )


def load_fleet(path: Path) -> dict[str, _FleetHost]:
    raw: dict[str, dict[str, Any]] = json.loads(path.read_text())
    return {
        queue: _FleetHost(
            rank=idx,
            key=str(info["key"]),
            name=str(info["name"]),
            description=info.get("description"),
            chip=str(info.get("chip") or ""),
            os=info.get("os"),
            model_identifier=info.get("model_identifier"),
        )
        for idx, (queue, info) in enumerate(raw.items())
    }


def load_engines_meta(path: Path) -> dict[str, dict[str, str]]:
    return json.loads(path.read_text())


def load_vendors_meta(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text())


def load_models_meta(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text())


def load_kl(path: Path) -> dict[str, dict[str, dict[str, CheckpointQuality]]]:
    if not path.exists():
        return {}
    raw: dict[str, dict[str, dict[str, dict[str, Any]]]] = json.loads(path.read_text())
    return {
        repo: {
            eng: {
                ckpt: CheckpointQuality(
                    size=float(q["size"]),
                    kl=float(q["kl"]),
                    publisher=q.get("publisher"),
                )
                for ckpt, q in ckpts.items()
            }
            for eng, ckpts in engs.items()
        }
        for repo, engs in raw.items()
    }


def _infer_versions(stem: str) -> dict[str, str]:
    """Infer engine=version from a tag or filename stem like `mlx-0.32.5` or `0.7.6`."""
    stem = stem.removeprefix("tag-")
    if re.match(r"^\d+\.\d+", stem):
        return {"uzu": stem}
    if "-" in stem:
        eng_part, ver_part = stem.split("-", 1)
        if re.match(r"^\d", ver_part):
            return {eng_part: ver_part}
    return {}


def parse_input_spec(spec: str) -> _InputSpec:
    """Parse `(FILE | tag:POOL/NAME)[@k=v,k=v,...]` where k is an engine or `date`."""
    raw_target, _, meta_str = spec.partition("@")

    if raw_target.startswith("tag:"):
        kind = "tag"
        target = raw_target.removeprefix("tag:")
        if "/" not in target:
            raise typer.BadParameter(f"Tag input must be tag:POOL/NAME, got: {raw_target!r}")
        _, tag_name = target.split("/", 1)
        versions = _infer_versions(tag_name)
    else:
        kind = "file"
        target = raw_target
        path = Path(target)
        if not path.exists():
            raise typer.BadParameter(f"File not found: {path}")
        versions = _infer_versions(path.stem)

    run_date: str | None = None
    if meta_str:
        for pair in meta_str.split(","):
            if "=" not in pair:
                continue
            k, v = (part.strip() for part in pair.split("=", 1))
            if k == "date":
                run_date = v
            else:
                versions[k] = v

    if kind == "file" and run_date is None:
        run_date = datetime.fromtimestamp(Path(target).stat().st_mtime, tz=UTC).date().isoformat()

    return _InputSpec(kind=kind, target=target, versions=versions, date=run_date)


def load_input_runs(spec: _InputSpec) -> tuple[list[dict[str, Any]], str | None]:
    """Load runs and resolve benchmark date for a file or benchman tag."""
    if spec.kind == "file":
        runs = json.loads(Path(spec.target).read_text()).get("runs") or []
        return runs, spec.date

    from benchman import flow
    from benchman.report import RUNS
    from benchman.run import load

    runs_obj = load(f"tag:{spec.target}")
    runs = RUNS.dump_python(runs_obj, mode="json")
    run_date = spec.date
    if run_date is None:
        pool, name = spec.target.split("/", 1)
        blob = flow.pool_storage(pool).blob(f"tags/{name}.json")
        blob.reload()
        if blob.updated:
            run_date = blob.updated.date().isoformat()
    return runs, run_date


def extract_run(run: dict[str, Any]) -> _ExtractedRun | None:
    if run.get("failures"):
        return None
    ready = run.get("ready")
    responses = run.get("responses") or {}
    if not ready or not responses:
        return None
    london = responses.get(LONDON)
    prefill = responses.get(PREFILL_PROMPT)
    if london is None or prefill is None:
        return None

    specdec = bool(ready.get("specdec"))
    dataset = LONDON
    decode_tps = float(london["decode_tps"])
    tok_per_fwd: float | None = None
    fwd_per_sec: float | None = None

    if specdec:
        matched_mixture = None
        matched_tasks: list[str] = []
        for mix_name, expected_count in MIXTURES.items():
            tasks = [k for k in responses if k.startswith(f"{mix_name}/")]
            if len(tasks) == expected_count:
                matched_mixture = mix_name
                matched_tasks = tasks
                break
        if not matched_mixture:
            return None
        dataset = "mirai-mixture"
        mix_resps = [responses[k] for k in matched_tasks]
        decode_tps = fmean(float(r["decode_tps"]) for r in mix_resps)
        tpf_vals = [float(r["tokens_per_forward_pass"]) for r in mix_resps if r.get("tokens_per_forward_pass") is not None]
        fps_vals = [float(r["forwards_per_second"]) for r in mix_resps if r.get("forwards_per_second") is not None]
        tok_per_fwd = round(fmean(tpf_vals), 2) if tpf_vals else None
        fwd_per_sec = round(fmean(fps_vals), 2) if fps_vals else None

    config = run.get("config") or {}
    return _ExtractedRun(
        speculative=specdec,
        dataset=dataset,
        checkpoint=str(config.get("model") or run["model"]),
        speculator=config.get("draft_model"),
        metrics=DeviceMetrics(
            output_tps=round(decode_tps, 1),
            input_tps=round(float(prefill["prefill_tps"]), 1),
            resident_mem=round(int(london["memory_used"]) / (1024**3), 2),
            ttft=round(float(prefill["time_to_first_token"]), 3),
            tokens_per_forward_pass=tok_per_fwd,
            forwards_per_second=fwd_per_sec,
        ),
    )


def device_info_from_run(
    run: dict[str, Any],
    fleet: dict[str, _FleetHost],
) -> tuple[int, str, DeviceInfo]:
    queue = run["host"].split("/")[-1]
    dev = run.get("device") or {}
    mem_gb = round(dev["memory"] / (1024**3)) if dev.get("memory") else None
    chip_short = str(dev.get("chip") or queue)
    os_ver = f"macOS {dev['os']}" if dev.get("os") else None
    model_id = dev.get("model")

    host = fleet.get(queue)
    if host is not None:
        return (
            host.rank,
            host.key,
            DeviceInfo(
                name=f"{chip_short} {mem_gb}GB" if mem_gb else host.name,
                description=host.description,
                chip=host.chip,
                os=os_ver or host.os,
                model_identifier=model_id or host.model_identifier,
            ),
        )

    return (
        999,
        f"macos-{queue.removeprefix('bench-')}",
        DeviceInfo(
            name=f"{chip_short} {mem_gb}GB" if mem_gb else chip_short,
            description=None,
            chip=chip_short,
            os=os_ver,
            model_identifier=model_id,
        ),
    )


def engine_url(eng: str, version: str | None, engines_meta: dict[str, dict[str, str]]) -> str | None:
    meta = engines_meta.get(eng)
    if meta and version and "tag_url" in meta:
        return meta["tag_url"].format(version=version)
    return None


def build_report(*, inputs: list[_InputSpec]) -> PerfReport:
    fleet = load_fleet(HERE / "fleet.json")
    engines_meta = load_engines_meta(HERE / "engines.json")
    vendors_meta = load_vendors_meta(HERE / "vendors.json")
    models_meta = load_models_meta(HERE / "models.json")
    kl_by_variant = load_kl(HERE / "kl.json")

    devices_seen: dict[str, tuple[int, DeviceInfo]] = {}
    engines_by_variant: dict[str, dict[str, _EngineBuilder]] = defaultdict(dict)
    benchmarked_at_by_variant: dict[str, str] = {}

    for spec in inputs:
        runs, run_date = load_input_runs(spec)
        for run in runs:
            extracted = extract_run(run)
            if extracted is None:
                continue
            repo_id = str(run["model"])
            eng = str(run["engine"])
            version = spec.versions.get(eng)

            rank, dev_key, dev_info = device_info_from_run(run, fleet)
            devices_seen.setdefault(dev_key, (rank, dev_info))

            if run_date:
                prev_date = benchmarked_at_by_variant.get(repo_id)
                if prev_date is None or run_date > prev_date:
                    benchmarked_at_by_variant[repo_id] = run_date

            builder = engines_by_variant[repo_id].setdefault(eng, _EngineBuilder())
            if version:
                builder.version = version
                builder.url = engine_url(eng, version, engines_meta)
            builder.speculative = extracted.speculative
            builder.dataset = extracted.dataset
            builder.checkpoint = extracted.checkpoint
            if extracted.speculator:
                builder.speculator = extracted.speculator
            builder.devices[dev_key] = extracted.metrics

    known_catalog_variants = {
        repo_id
        for fams_raw in models_meta.values()
        for fam_raw in fams_raw.values()
        for m_raw in (fam_raw.get("models") or {}).values()
        for repo_id in (m_raw.get("variants") or {})
    }

    for repo_id, kl_engs in kl_by_variant.items():
        if repo_id not in known_catalog_variants and repo_id not in engines_by_variant:
            continue
        for eng, ckpts in kl_engs.items():
            builder = engines_by_variant[repo_id].setdefault(eng, _EngineBuilder())
            builder.checkpoints.update(ckpts)

    ordered_devices = {
        key: info for key, (_, info) in sorted(devices_seen.items(), key=lambda kv: (kv[1][0], kv[0]))
    }
    ordered_device_keys = list(ordered_devices)
    device_rank = {key: i for i, key in enumerate(ordered_devices)}

    known_variants: set[str] = set()
    vendors_out: dict[str, VendorEntry] = {}

    for v_key, fams_raw in models_meta.items():
        v_info = vendors_meta.get(v_key, {"name": v_key})
        families_out: dict[str, FamilyEntry] = {}
        for f_key, fam_raw in fams_raw.items():
            models_out: dict[str, ModelEntry] = {}
            for m_key, m_raw in (fam_raw.get("models") or {}).items():
                variants_out: dict[str, VariantEntry] = {}
                for repo_id, var_raw in (m_raw.get("variants") or {}).items():
                    known_variants.add(repo_id)
                    eng_map = engines_by_variant.get(repo_id, {})
                    uzu_devices = set(eng_map["uzu"].devices) if "uzu" in eng_map else None
                    if uzu_devices is not None:
                        for eng_key, builder in eng_map.items():
                            if eng_key != "uzu":
                                builder.devices = {
                                    dk: dm for dk, dm in builder.devices.items() if dk in uzu_devices
                                }
                    ordered_engines = {
                        eng: eng_map[eng].build(device_rank)
                        for eng in sorted(
                            eng_map,
                            key=lambda e: eng_map[e].sort_key(e, ordered_device_keys),
                        )
                        if eng_map[eng].devices or eng_map[eng].checkpoints
                    }
                    variants_out[repo_id] = VariantEntry(
                        quantization=var_raw.get("quantization"),
                        size=var_raw.get("size"),
                        benchmarked_at=benchmarked_at_by_variant.get(repo_id),
                        supports_tools=bool(var_raw.get("supports_tools", False)),
                        description=var_raw.get("description"),
                        engines=ordered_engines,
                    )
                models_out[m_key] = ModelEntry(
                    name=str(m_raw["name"]),
                    parameters=m_raw.get("parameters"),
                    context_length=m_raw.get("context_length"),
                    supports_reasoning=bool(m_raw.get("supports_reasoning", False)),
                    variants=variants_out,
                )
            families_out[f_key] = FamilyEntry(name=str(fam_raw["name"]), models=models_out)
        vendors_out[v_key] = VendorEntry(
            name=str(v_info["name"]),
            logo=v_info.get("logo"),
            families=families_out,
        )

    unlisted = sorted(set(engines_by_variant) - known_variants)
    if unlisted:
        other_models: dict[str, ModelEntry] = {}
        for repo_id in unlisted:
            eng_map = engines_by_variant[repo_id]
            ordered_engines = {
                eng: eng_map[eng].build(device_rank)
                for eng in sorted(
                    eng_map,
                    key=lambda e: eng_map[e].sort_key(e, ordered_device_keys),
                )
            }
            stem = repo_id.split("/", 1)[-1]
            other_models[stem] = ModelEntry(
                name=stem.replace("-", " "),
                variants={
                    repo_id: VariantEntry(
                        benchmarked_at=benchmarked_at_by_variant.get(repo_id),
                        engines=ordered_engines,
                    )
                },
            )
        vendors_out["other"] = VendorEntry(
            name="Other",
            families={"other": FamilyEntry(name="Other", models=other_models)},
        )

    return PerfReport(devices=ordered_devices, vendors=vendors_out)


# --- Shell completions ---


def _complete_files(_ctx: typer.Context, text: str) -> Iterator[str]:
    yield Files(text)


def _show_completion(shell: Literal["zsh", "fish"] | None) -> None:
    if shell is not None:
        typer.echo(Path(__file__).with_name(f"completion.{shell}").read_text(), nl=False)
        raise typer.Exit


@app.command()
def main(
    inputs: Annotated[
        list[str],
        typer.Argument(
            metavar="FILE|tag:POOL/NAME[@eng=ver,date=YYYY-MM-DD]...",
            help="Benchman tags or saved JSON run files; later inputs override earlier ones.",
            autocompletion=completes(complete_tags, prefix=""),
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "-o",
            "--output",
            help="Destination perf.json path.",
            autocompletion=completes(_complete_files, prefix=""),
        ),
    ] = Path("perf.json"),
    show_completion: Annotated[
        Literal["zsh", "fish"] | None,
        typer.Option("--show-completion", callback=_show_completion, is_eager=True, help="Print the shell's completion script."),
    ] = None,
) -> None:
    """Convert benchman tags or saved JSON run files into perf.json."""
    _ = show_completion
    specs = [parse_input_spec(s) for s in inputs]
    report = build_report(inputs=specs)

    report.save(output)
    n_families = sum(len(v.families) for v in report.vendors.values())
    n_models = sum(len(f.models) for v in report.vendors.values() for f in v.families.values())
    n_variants = sum(
        len(m.variants)
        for v in report.vendors.values()
        for f in v.families.values()
        for m in f.models.values()
    )
    benchmarked = sum(
        1
        for v in report.vendors.values()
        for f in v.families.values()
        for m in f.models.values()
        for var in m.variants.values()
        if any(e.devices for e in var.engines.values())
    )
    total_points = sum(
        len(e.devices)
        for v in report.vendors.values()
        for f in v.families.values()
        for m in f.models.values()
        for var in m.variants.values()
        for e in var.engines.values()
    )
    typer.echo(
        f"Wrote {output} ({output.stat().st_size / 1024:.1f} KB): "
        f"{len(report.vendors)} vendors, {n_families} families, {n_models} models, "
        f"{n_variants} variants ({benchmarked} benchmarked), "
        f"{len(report.devices)} devices, {total_points} engine-device results."
    )


if __name__ == "__main__":
    app()
