#!/usr/bin/env python3
"""python3 docs/img/make_charts.py : draws the pictures of README.md from the figures in docs/results/. No figure is typed in here.

The files in docs/results are extracts: the program that fills our pages, which is not in this repository, puts every run of tools/bench.py
on one engine and one way into one file, as the bench wrote it."""
from __future__ import annotations

import json
import statistics
from html import escape
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
BASE = "1CatRT v2.1.0"
KINDS = ("prose", "law", "code", "reasoning")
ROUTES = {"layers": "Without NVLink, layers split", "nvlink": "With NVLink"}
AGAINST = {"nvlink": "nvlink", "layers": "nolink"}   # 1CatRT v2.1.0 has one way without NVLink for this model


class Theme(NamedTuple):
    paper: str
    ink: str
    muted: str
    axis: str
    ours: str
    base: str


THEMES = {
    # PLI Labs' maize and blue, the same on a light and on a dark page
    "light": Theme("#00274c", "#ffffff", "#b9cbe0", "#1f4b7a", "#ffcb05", "#6e93ba"),
    "dark": Theme("#00274c", "#ffffff", "#b9cbe0", "#1f4b7a", "#ffcb05", "#6e93ba"),
}


class Figures:
    """One engine's runs on one way. A figure is the mean of its runs."""

    def __init__(self, name: str) -> None:
        d = json.loads((RESULTS / f"{name}.json").read_text())
        self.rows, self.trial = d["figures"], d["about"].get("trial", False)

    def mean(self, name: str, value: str) -> float:
        got = [r["values"][value] for r in self.rows if r["name"] == name]
        if not got:
            raise KeyError(f"{name} was not measured")
        return statistics.mean(got)

    def sizes(self, word: str) -> list[int]:
        """The sizes asked for in `read N`, `quote N` and so on, smallest first."""
        return sorted({int(r["name"].split()[1]) for r in self.rows if r["name"].startswith(word + " ")})

    def shortest_chat(self) -> int:
        return min(int(r["name"].split()[2]) for r in self.rows if r["name"].startswith("write "))

    def label(self, word: str) -> str:
        """What these bars are, where a row says that it was measured on something else than its file is named after."""
        return next((r["from"] for r in self.rows if r["name"].startswith(word + " ") and r.get("from")), BASE)


class Bar(NamedTuple):
    label: str
    ours: float
    base: float


class Panel(NamedTuple):
    title: str
    bars: list[Bar]


def short(tokens: float) -> str:
    return f"{tokens / 1000:.0f}K" if tokens >= 2500 else f"{tokens / 1000:.1f}K".replace(".0K", "K") if tokens >= 900 else f"{tokens:.0f}"


class Chart:
    ROW, TOP = 50, 82

    def __init__(self, theme: Theme, width: int, title: str, about: str, panels: list[Panel], base: str, trial: bool) -> None:
        self.c, self.w = theme, width
        self.wide = width > 600 and len(panels) > 1
        heights = [30 + self.ROW * len(p.bars) for p in panels]
        self.h = self.TOP + (max(heights) if self.wide else sum(heights) + 14 * (len(panels) - 1)) + 4
        self.out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{self.h}" viewBox="0 0 {width} {self.h}" role="img" aria-labelledby="t d">',
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(about)}</desc>',
            f'<rect width="100%" height="100%" fill="{theme.paper}"/>',
            '<g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
        ]
        self.text(24, 32, title, 19 if width > 600 else 16, bold=True)
        self.bar(24, 50, 14, 10, theme.ours)
        self.text(45, 60, "This build", bold=True)
        self.bar(140, 50, 14, 10, theme.base)
        self.text(161, 60, base, muted=True)
        if trial:
            self.text(width - 24, 60, "TRIAL", 14, bold=True, anchor="end")
        top = max(v for p in panels for b in p.bars for v in (b.ours, b.base))   # one scale for all panels
        span = (width - 48 - 32) / 2 if self.wide else width - 48
        y = self.TOP
        for i, p in enumerate(panels):
            self.panel(24 + i * (span + 32) if self.wide else 24, y, span, p, top)
            y += 0 if self.wide else heights[i] + 14

    def panel(self, x: float, y: float, span: float, p: Panel, top: float) -> None:
        if p.title:
            self.text(x, y + 14, p.title, 15, bold=True)
        left, room = x + 88, span - 88 - 60
        for i, b in enumerate(p.bars):
            yy = y + 30 + self.ROW * i
            self.text(left - 12, yy + 21, b.label, anchor="end")
            for value, color, dy, strong in ((b.ours, self.c.ours, 0, True), (b.base, self.c.base, 17, False)):
                self.bar(left, yy + dy, max(2, room * value / top), 15, color)
                self.text(left + max(2, room * value / top) + 7, yy + dy + 12.5, f"{value:,.0f}", 14, bold=strong, muted=not strong)
        y0, y1 = y + 26, y + 30 + self.ROW * len(p.bars) - 14
        self.out.append(f'<path d="M{left:.1f} {y0:.1f} V{y1:.1f}" stroke="{self.c.axis}" stroke-width="1" fill="none"/>')

    def text(self, x: float, y: float, words: str, size: int = 14, *, bold: bool = False, muted: bool = False, anchor: str = "start") -> None:
        self.out.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" font-weight="{600 if bold else 400}" fill="{self.c.muted if muted else self.c.ink}">{escape(words)}</text>')

    def bar(self, x: float, y: float, length: float, height: float, color: str) -> None:
        """Square at the start of the scale, round at the end of the value."""
        r = min(4, length)
        self.out.append(f'<path d="M{x:.1f} {y:.1f} h{length - r:.1f} a{r} {r} 0 0 1 {r} {r} v{height - 2 * r:.1f} a{r} {r} 0 0 1 -{r} {r} h-{length - r:.1f} z" fill="{color}"/>')

    def save(self, name: str) -> None:
        (HERE / f"{name}.svg").write_text("\n".join([*self.out, "</g>", "</svg>", ""]))


def main() -> None:
    ours = {r: Figures(f"this-build-{r}") for r in ROUTES}
    base = {r: Figures(f"1catrt-2.1.0-{AGAINST[r]}") for r in ROUTES}
    trial = any(f.trial for f in (*ours.values(), *base.values()))
    pair = lambda r, label, name, value: Bar(label, ours[r].mean(name, value), base[r].mean(name, value))
    here = ours["nvlink"].shortest_chat()
    charts = {
        "reading": ("Reading a new prompt, tokens a second", "Tokens a second for each length of the prompt.", BASE,
                    [Panel(t, [pair(r, short(ours[r].mean(f"read {n}", "tokens")), f"read {n}", "read_per_s") for n in ours[r].sizes("read")]) for r, t in ROUTES.items()]),
        "writing": ("Writing in one chat, tokens a second", "Tokens a second by kind of text, at temperature 0.", BASE,
                    [Panel(t, [pair(r, k.capitalize(), f"write {k} {here} 0", "write_per_s") for k in KINDS]) for r, t in ROUTES.items()]),
        "quoting": ("Repeating a passage of the chat, tokens a second", "Tokens a second by how many tokens back the passage lies.", base["nvlink"].label("quote"),
                    [Panel(t, [pair(r, short(ours[r].mean(f"quote {n}", "prompt_tokens")) + " back", f"quote {n}", "write_per_s") for n in ours[r].sizes("quote")]) for r, t in ROUTES.items() if ours[r].sizes("quote")]),
    }
    for name, theme in THEMES.items():
        for chart, (title, about, against, panels) in charts.items():
            about = f"{about} This build and {against} on the same four cards. The figures stand in the tables of README.md."
            Chart(theme, 880, title, about, panels, against, trial).save(f"{chart}-{name}")
            Chart(theme, 420, title, about, panels, against, trial).save(f"{chart}-narrow-{name}")


if __name__ == "__main__":
    main()
