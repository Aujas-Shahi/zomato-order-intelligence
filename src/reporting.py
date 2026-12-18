"""Small helpers for writing Markdown reports (no extra dependency such as tabulate)."""
from __future__ import annotations

import hashlib
import math

import pandas as pd


def fmt(v, nd: int = 4, commas: bool = True) -> str:
    """Format one cell: integers plainly, floats rounded, everything else as text."""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int) or (hasattr(v, "dtype") and str(getattr(v, "dtype", "")).startswith("int")):
        return f"{int(v):,}" if commas else str(int(v))
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        if v != 0 and abs(v) < 10 ** (-nd):
            return f"{v:.3e}"
        return f"{v:.{nd}f}"
    return str(v)


def md_table(df: pd.DataFrame, index: bool = False, nd: int = 4) -> str:
    """Render a DataFrame as a GitHub Markdown table."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v.item() if hasattr(v, "item") else v, nd, commas="id" not in c.lower() and c != "k")
                                       for c, v in zip(cols, row)) + " |")
    return "\n".join(lines)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Report:
    """Accumulates Markdown sections and writes them to one file."""

    def __init__(self, title: str):
        self.parts = [f"# {title}\n"]

    def h(self, text: str, level: int = 2):
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text: str):
        self.parts.append(text.strip() + "\n")

    def table(self, df: pd.DataFrame, index: bool = False, nd: int = 4):
        self.parts.append(md_table(df, index=index, nd=nd) + "\n")

    def code(self, text: str):
        self.parts.append("```\n" + text.rstrip() + "\n```\n")

    def write(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.parts))
