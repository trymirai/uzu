"""Strongly typed frozen dataclass schema for perf.json."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    name: str
    description: str | None = None
    chip: str = ""
    os: str | None = None
    model_identifier: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeviceInfo:
        return cls(
            name=str(data["name"]),
            description=data.get("description"),
            chip=str(data.get("chip", "")),
            os=data.get("os"),
            model_identifier=data.get("model_identifier"),
        )


@dataclass(frozen=True, slots=True)
class DeviceMetrics:
    output_tps: float
    input_tps: float
    resident_mem: float
    ttft: float
    tokens_per_forward_pass: float | None = None
    forwards_per_second: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeviceMetrics:
        return cls(
            output_tps=float(data["output_tps"]),
            input_tps=float(data["input_tps"]),
            resident_mem=float(data["resident_mem"]),
            ttft=float(data["ttft"]),
            tokens_per_forward_pass=(
                float(data["tokens_per_forward_pass"])
                if data.get("tokens_per_forward_pass") is not None
                else None
            ),
            forwards_per_second=(
                float(data["forwards_per_second"])
                if data.get("forwards_per_second") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class CheckpointQuality:
    size: float
    kl: float
    publisher: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointQuality:
        return cls(
            size=float(data["size"]),
            kl=float(data["kl"]),
            publisher=data.get("publisher"),
        )


@dataclass(frozen=True, slots=True)
class EngineResult:
    version: str | None = None
    url: str | None = None
    speculative: bool | None = None
    dataset: str | None = None
    checkpoint: str | None = None
    speculator: str | None = None
    devices: dict[str, DeviceMetrics] = field(default_factory=dict)
    checkpoints: dict[str, CheckpointQuality] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EngineResult:
        return cls(
            version=data.get("version"),
            url=data.get("url"),
            speculative=data.get("speculative"),
            dataset=data.get("dataset"),
            checkpoint=data.get("checkpoint"),
            speculator=data.get("speculator"),
            devices={
                k: DeviceMetrics.from_dict(v)
                for k, v in (data.get("devices") or {}).items()
            },
            checkpoints={
                k: CheckpointQuality.from_dict(v)
                for k, v in (data.get("checkpoints") or {}).items()
            },
        )


@dataclass(frozen=True, slots=True)
class VariantEntry:
    quantization: str | None = None
    size: str | None = None
    benchmarked_at: str | None = None
    supports_tools: bool = False
    description: str | None = None
    engines: dict[str, EngineResult] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VariantEntry:
        return cls(
            quantization=data.get("quantization"),
            size=data.get("size"),
            benchmarked_at=data.get("benchmarked_at"),
            supports_tools=bool(data.get("supports_tools", False)),
            description=data.get("description"),
            engines={
                k: EngineResult.from_dict(v)
                for k, v in (data.get("engines") or {}).items()
            },
        )


@dataclass(frozen=True, slots=True)
class ModelEntry:
    name: str
    parameters: str | None = None
    context_length: int | None = None
    supports_reasoning: bool = False
    variants: dict[str, VariantEntry] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelEntry:
        return cls(
            name=str(data["name"]),
            parameters=data.get("parameters"),
            context_length=data.get("context_length"),
            supports_reasoning=bool(data.get("supports_reasoning", False)),
            variants={
                k: VariantEntry.from_dict(v)
                for k, v in (data.get("variants") or {}).items()
            },
        )


@dataclass(frozen=True, slots=True)
class FamilyEntry:
    name: str
    models: dict[str, ModelEntry] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FamilyEntry:
        return cls(
            name=str(data["name"]),
            models={
                k: ModelEntry.from_dict(v)
                for k, v in (data.get("models") or {}).items()
            },
        )


@dataclass(frozen=True, slots=True)
class VendorEntry:
    name: str
    logo: str | None = None
    families: dict[str, FamilyEntry] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VendorEntry:
        return cls(
            name=str(data["name"]),
            logo=data.get("logo"),
            families={
                k: FamilyEntry.from_dict(v)
                for k, v in (data.get("families") or {}).items()
            },
        )


@dataclass(frozen=True, slots=True)
class PerfReport:
    devices: dict[str, DeviceInfo]
    vendors: dict[str, VendorEntry]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PerfReport:
        return cls(
            devices={
                k: DeviceInfo.from_dict(v)
                for k, v in (data.get("devices") or {}).items()
            },
            vendors={
                k: VendorEntry.from_dict(v)
                for k, v in (data.get("vendors") or {}).items()
            },
        )

    @classmethod
    def from_json(cls, text: str) -> PerfReport:
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str | Path) -> PerfReport:
        return cls.from_json(Path(path).read_text())

    def to_dict(self) -> dict[str, Any]:
        return _serialize(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    def save(self, path: str | Path, *, indent: int = 2) -> None:
        Path(path).write_text(self.to_json(indent=indent))


def _serialize(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        out: dict[str, Any] = {}
        omit_empty_dicts = isinstance(value, EngineResult)
        for f in fields(value):
            v = getattr(value, f.name)
            if v is None:
                continue
            if omit_empty_dicts and isinstance(v, dict) and not v:
                continue
            out[f.name] = _serialize(v)
        return out
    if isinstance(value, dict):
        return {k: _serialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize(v) for v in value]
    return value
