import re
from collections.abc import Callable


def expand(value: str) -> list[str]:
    """Shell-style braces: `a{b,c}` is `ab` and `ac`. Not nested."""
    braces = re.search(r"\{([^{}]*,[^{}]*)\}", value)
    if braces is None:
        return [value]
    return [
        item
        for alternative in braces[1].split(",")
        for item in expand(value[: braces.start()] + alternative + value[braces.end() :])
    ]


def split(values: list[str]) -> list[str]:
    """Splits values at commas outside braces and expands the braces."""
    items = [item for value in values for item in re.split(r",(?![^{]*\})", value)]
    return [expanded for item in items for expanded in expand(item)]


def select(values: list[str], match: Callable[[str], list[str]]) -> tuple[list[str], list[str]]:
    """What the values match without what the values after `!` match, and the `!` values that took nothing out."""
    matched = list(dict.fromkeys(item for value in values if not value.startswith("!") for item in match(value)))
    excluded = {value: set(match(value[1:])) & set(matched) for value in values if value.startswith("!")}
    kept = [item for item in matched if not any(item in items for items in excluded.values())]
    return kept, [value for value, items in excluded.items() if not items]
