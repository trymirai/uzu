"""The merge benchmark's report: saved runs against those of the base, as a Markdown table or an image.

uv run --project benchman python merge_report.py head.json --base base.json
uv run --project benchman --group merge-report python merge_report.py head.json --base base.json --image table.png
"""

from collections.abc import Callable, Collection
from pathlib import Path
from typing import Annotated, NamedTuple

import typer
from benchman.report import METRICS, Metric, Run
from benchman.run import load
from benchman.task import summarize

# Decode speed is shown as its two factors: the first is steady between runs, the second is not.
FORWARDS, ACCEPTED, *OTHERS = (
    next(metric for metric in METRICS if metric.name == name)
    for name in ("Forwards", "Accepted", "Prefill", "First token", "Memory")
)


class Cell(NamedTuple):
    value: str = ""
    change: str = ""


def amount(metric: Metric, run: Run, tasks: Collection[str]) -> float | None:
    """The run's value of the metric: of what only speculative decoding has, without it what that amounts to."""
    summary = summarize(run.responses[task] for task in tasks)
    measured = metric.value(summary)
    if measured is None and metric.nonspec_placeholder and not run.ready.specdec:
        return metric.nonspec_placeholder(summary)
    return measured


def results(run: Run, base: Run | None) -> list[Cell]:
    """The run's value of each metric with its change against the base, or what the run lacks."""
    tasks = run.responses.keys() & base.responses.keys() if base else set()
    if run.failures or not tasks:
        lack = "failed" if run.failures else "no base" if run.responses else "missing"
        return [Cell(lack), *[Cell()] * (1 + len(OTHERS))]
    cells = []
    for metric in (FORWARDS, ACCEPTED, *OTHERS):
        ours, theirs = amount(metric, run, tasks), amount(metric, base, tasks)
        if ours is None:
            cells.append(Cell())
        else:
            change = "" if theirs is None else format(ours / theirs - 1, "+.1%")
            cells.append(Cell(format(ours, metric.format), change))
    return cells


def markdown(names: list[str], rows: list[list[str]], cells: list[list[Cell]]) -> None:
    heads = [*names, "Decode", *(f"{metric.name}<br>{metric.unit}" for metric in OTHERS)]
    typer.echo(f"| {' | '.join(heads)} |")
    typer.echo(f"|{':--|' * len(names)}{'--:|' * (1 + len(OTHERS))}")
    for row, (forwards, accepted, *others) in zip(rows, cells, strict=True):
        decode = forwards.value
        if accepted.value:
            decode = (
                f"**{forwards.value}&nbsp;fwd/s&nbsp;{forwards.change}**"
                f" ×&nbsp;{accepted.value}&nbsp;tok/fwd&nbsp;{accepted.change}"
            )
        changes = ["&nbsp;".join(cell).removesuffix("&nbsp;") for cell in others]
        typer.echo(f"| {' | '.join([*row, decode, *changes])} |")


BACKGROUND, STRIPE = "#1e1f22", "#26282c"
BRIGHT, TEXT, DIM = "#ffffff", "#c7cad1", "#80848e"
BETTER, WORSE, LACKING = "#57d38c", "#f47b7b", "#e5c453"
# Pixels per point, for sharp text on dense screens.
SCALE = 2
# The size of Qwen3.8-27B-M.
PREFILL_SIZE = 14.6 * 2**30
# Active weight sizes for prefill scaling where `model_size` overstates per-token work
# (Qwen4-35B-A3B-M is a ~3B-active 4-bit MoE whose checkpoint also includes disk n-gram tables).
PREFILL_SIZES: dict[str, float] = {
    "trymirai/Qwen4-35B-A3B-M": 1.6 * 2**30,
}
# Per-model multipliers on the shading tolerances.
TOLERANCES: dict[str, float] = {
    "trymirai/Qwen3.5-9B-Dash": 2,
    "trymirai/Qwen3.8-27B-M": 1.5,
}


def shade(run: Run, percent: float, grey: float, full: float) -> float:
    """How coloured a change is, from 0 to 1: not up to `grey`, fully from `full`, the more the larger between."""
    scale = TOLERANCES.get(run.model, 1)
    return min(max((abs(percent) - grey * scale) / ((full - grey) * scale), 0), 1)


def prefill_shade(run: Run, percent: float) -> float:
    """Prefill speed varies more the smaller the model: the shades widen as many times as it is smaller, up to 6."""
    # A model of an unknown size gets no allowance.
    size = PREFILL_SIZES.get(run.model) or run.config.get("model_size") or PREFILL_SIZE
    wider = min(max(PREFILL_SIZE / size, 1), 6)
    return shade(run, percent, 0.5 * wider, 1 * wider)


def first_token_shade(run: Run, percent: float) -> float:
    """That of the change of prefill speed that it would come from, were the first token all prefill."""
    return prefill_shade(run, (1 / (1 + percent / 100) - 1) * 100)


SHADES: dict[str, Callable[[Run, float], float]] = {
    "Forwards": lambda run, percent: shade(run, percent, 0.5, 1),
    "Accepted": lambda run, percent: shade(run, percent, 15, 30),
    "Prefill": prefill_shade,
    "First token": first_token_shade,
    "Memory": lambda run, percent: shade(run, percent, 0.2, 0.6),
}


class Span(NamedTuple):
    text: str = ""
    colour: str = TEXT


class Column(NamedTuple):
    """A column of the image: its parts are aligned each on its own, the first to the left if the column is."""

    name: str
    unit: str
    left: bool
    parts: list[list[Span]]


def change(cell: Cell, metric: Metric, run: Run) -> Span:
    if not cell.change:
        return Span()
    percent = float(cell.change.rstrip("%"))
    share = SHADES[metric.name](run, percent)
    colour = BETTER if (percent > 0) == (metric.best is max) else WORSE
    mixed = (
        round(dim + (full - dim) * share) for dim, full in zip(*map(bytes.fromhex, (DIM[1:], colour[1:])), strict=True)
    )
    return Span(cell.change, f"#{bytes(mixed).hex()}")


def image(path: Path, runs: list[Run], names: list[str], rows: list[list[str]], cells: list[list[Cell]]) -> None:
    # Of the dependency group merge-report: benchman has no use for it.
    from PIL import Image, ImageDraw, ImageFont

    decode = Column(
        "Decode",
        "",
        False,
        [
            [
                Span(f"{forwards.value} fwd/s", BRIGHT)
                if accepted.value
                else Span(forwards.value, WORSE if forwards.value == "failed" else LACKING)
                for forwards, accepted, *_ in cells
            ],
            [change(line[0], FORWARDS, run) for run, line in zip(runs, cells, strict=True)],
            # Pillow's own font has no multiplication sign.
            [Span("x" if accepted.value else "", DIM) for _, accepted, *_ in cells],
            [Span(f"{accepted.value} tok/fwd" if accepted.value else "") for _, accepted, *_ in cells],
            [change(line[1], ACCEPTED, run) for run, line in zip(runs, cells, strict=True)],
        ],
    )
    columns = [
        *(Column(name, "", True, [[Span(row[index]) for row in rows]]) for index, name in enumerate(names)),
        decode,
        *(
            Column(
                metric.name,
                metric.unit,
                False,
                [
                    [Span(line[index].value, BRIGHT) for line in cells],
                    [change(line[index], metric, run) for run, line in zip(runs, cells, strict=True)],
                ],
            )
            for index, metric in enumerate(OTHERS, start=2)
        ),
    ]
    font = ImageFont.load_default(size=15 * SCALE)
    em = font.size
    line, margin, apart, within = 2 * em, em, int(1.6 * em), int(0.4 * em)

    def width(text: str) -> int:
        return round(font.getlength(text))

    parts = [[max(width(span.text) for span in part) for part in column.parts] for column in columns]
    widths = [
        max(sum(part) + within * (len(part) - 1), width(column.name), width(column.unit))
        for column, part in zip(columns, parts, strict=True)
    ]
    size = (2 * margin + sum(widths) + apart * (len(columns) - 1), 2 * margin + line * (2 + len(rows)) - em // 2)
    picture = Image.new("RGB", size, BACKGROUND)
    draw = ImageDraw.Draw(picture)

    def write(span: Span, edge: int, row: float, left: bool) -> None:
        draw.text((edge, margin + int(line * (row + 0.5))), span.text, span.colour, font, "lm" if left else "rm")

    for row in range(1, len(rows), 2):
        top = margin + int(line * (row + 1.75))
        draw.rounded_rectangle((margin // 2, top, size[0] - margin // 2, top + line), em // 3, STRIPE)
    start = margin
    for column, part, wide in zip(columns, parts, widths, strict=True):
        write(Span(column.name, DIM), start, 0, True)
        write(Span(column.unit, DIM), start, 0.75, True)
        # The parts fill the column from its right edge, or the only part of a left one from its left.
        right = start + wide
        for spans, narrow in reversed(list(zip(column.parts, part, strict=True))):
            for row, span in enumerate(spans):
                write(span, start if column.left else right, row + 1.75, column.left)
            right -= narrow + within
        start += wide + apart
    picture.save(path)


def main(
    runs: Annotated[str, typer.Argument(metavar="FILE")],
    base: Annotated[str, typer.Option(metavar="FILE", help="The runs to show the change against.")],
    picture: Annotated[
        Path | None, typer.Option("--image", metavar="FILE", help="Write the table as a PNG instead.")
    ] = None,
) -> None:
    measured = load(runs)
    bases = {(run.host, run.engine, run.model): run for run in load(base)}
    engines = len({run.engine for run in measured}) > 1
    partial = any(run.measured() for run in measured)
    names = ["Host", *(["Engine"] if engines else []), "Model", *(["Tasks"] if partial else [])]
    rows = [
        [
            run.host.rpartition("/")[2].removeprefix("bench-"),
            *([run.engine] if engines else []),
            run.model.removeprefix("trymirai/"),
            *([run.measured()] if partial else []),
        ]
        for run in measured
    ]
    cells = [results(run, bases.get((run.host, run.engine, run.model))) for run in measured]
    if picture:
        image(picture, measured, names, rows, cells)
    else:
        markdown(names, rows, cells)
        for run, row in zip(measured, rows, strict=True):
            if run.failures:
                typer.echo(f"\n{' '.join(row)}: {' '.join(run.failure().split())}")


if __name__ == "__main__":
    typer.run(main)
