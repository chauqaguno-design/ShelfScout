"""Reproduce the official BM25 baseline on the public set and its two splits."""

import importlib.util
import json
import random
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "data" / "techjam"
DOCS = ROOT / "docs"
EXPECTED = {"sample_count": 200, "hit_rate_at_10": 0.125, "mrr": 0.068034, "mttc": 9.81}


def stratified_split(samples: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    if len({row["sample_id"] for row in samples}) != len(samples):
        raise ValueError("Duplicate sample_id")
    groups = defaultdict(list)
    for row in samples:
        groups[row["scenario_type"]].append(row)

    rng = random.Random(seed)
    dev, holdout = [], []
    for scenario in sorted(groups):
        group = groups[scenario]
        if len(group) % 5:
            raise ValueError(f"Cannot split {scenario} exactly 4:1")
        rng.shuffle(group)
        cut = len(group) * 4 // 5
        dev.extend(group[:cut])
        holdout.extend(group[cut:])
    return {"dev": dev, "holdout": holdout}


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, KIT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def save_json(filename: str, data: dict) -> None:
    (DOCS / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    # The original evaluator imports Agent from starter.agent.
    starter = load_module("starter.agent", "starter_agent.py")
    evaluator = load_module("local_evaluator", "local_evaluator.py")
    samples = evaluator.load_jsonl(KIT / "public_set.jsonl")
    if len(samples) != 200:
        raise ValueError(f"Expected 200 public sessions, got {len(samples)}")
    splits = stratified_split(samples)
    DOCS.mkdir(exist_ok=True)
    save_json("split_seed42.json", {
        name: [row["sample_id"] for row in rows] for name, rows in splits.items()
    })

    catalog = KIT / "catalog.jsonl"
    index = evaluator.catalog_index(catalog)
    agent = starter.Agent(catalog)
    summary = {}
    print(f"{'split':<10} {'n':>4} {'Hit@10':>10} {'MRR':>10} {'MTTC':>10}", flush=True)
    with closing(agent.connection):
        for name, rows in {"full": samples, **splits}.items():
            result = evaluator.evaluate(agent, rows, *index)
            result.pop("sessions")
            summary[name] = result
            print(f"{name:<10} {result['sample_count']:>4} {result['hit_rate_at_10']:>10.6f} "
                  f"{result['mrr']:>10.6f} {result['mttc']:>10.6f}", flush=True)
            if name == "full":
                actual = {key: result[key] for key in EXPECTED}
                if actual != EXPECTED:
                    raise ValueError(f"Starter mismatch: expected {EXPECTED}, got {actual}")
    save_json("baseline_m0.json", summary)


if __name__ == "__main__":
    main()
