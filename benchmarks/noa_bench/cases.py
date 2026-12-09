# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026, Diamond Light Source
"""Load cases.yaml and expand it into concrete benchmark items (one per case x rank x shape)."""
from __future__ import annotations

import dataclasses
from pathlib import Path



@dataclasses.dataclass(frozen=True)
class Item:
    case_id: str
    op: str
    rank: int
    shape: tuple[int, int, int, int]   # BDHW logical (real-space) shape
    args: dict
    warmup: int
    repeat: int
    cpu1_max_elements: int

    @property
    def key(self) -> str:
        b, d, h, w = self.shape
        return f"{self.case_id}.r{self.rank}.{b}x{d}x{h}x{w}"

    @property
    def n_elements(self) -> int:
        b, d, h, w = self.shape
        return b * d * h * w


def load(path: str | Path) -> list[Item]:
    path = Path(path)
    try:
        import yaml
        spec = yaml.safe_load(path.read_text())
    except ImportError:  # environments without PyYAML: use the JSON copy (see README)
        import json
        spec = json.loads(path.with_suffix(".json").read_text())
    defaults = spec.get("defaults", {})
    groups = spec["sizes"]
    items = []
    for case in spec["cases"]:
        case = dict(case)
        case_id = case.pop("id")
        op = case.pop("op")
        ranks = case.pop("rank")
        size_groups = case.pop("sizes")
        warmup = case.pop("warmup", defaults.get("warmup", 3))
        repeat = case.pop("repeat", defaults.get("repeat", 20))
        cap = case.pop("cpu1_max_elements", defaults.get("cpu1_max_elements", 1 << 62))
        for group in size_groups:
            rank = 2 if group.startswith("2d") else 3
            if rank not in ranks:
                continue
            for shape in groups[group]:
                items.append(Item(case_id, op, rank, tuple(int(s) for s in shape), dict(case),
                                  int(warmup), int(repeat), int(cap)))
    return items


def select(items: list[Item], patterns: list[str] | None) -> list[Item]:
    if not patterns:
        return items
    return [it for it in items if any(p in it.key for p in patterns)]
