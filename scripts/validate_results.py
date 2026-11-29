"""Validate the frozen artifacts used by the final report."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import experiment as base
import structure_experiments as structure


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_history(folder: Path) -> None:
    complete = read(folder / "complete.json")
    with (folder / "history.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == complete["epochs"] == 100
    best = max(rows, key=lambda row: (float(row["val_accuracy"]), -float(row["val_loss"])))
    assert abs(float(best["val_accuracy"]) - complete["best_accuracy"]) < 1e-7
    assert complete["checkpoint_sha256"] == base.digest(folder / "best.pt")


def check_confusion(condition: dict) -> None:
    matrix = condition["confusion"]
    assert len(matrix) == 10 and all(len(row) == 10 for row in matrix)
    assert sum(map(sum, matrix)) == 10000
    assert len(condition["per_class"]) == 10


def check_base_runs() -> int:
    frozen = read(base.OUT / "frozen.json")["checkpoints"]
    checked = 0
    for experiment, seed in base.RUNS:
        name = f"{experiment}_{seed}"
        folder = base.OUT / name
        assert base.digest(folder / "best.pt") == frozen[name]
        check_history(folder)
        result = read(folder / "evaluation.json")
        assert result["checkpoint_sha256"] == frozen[name]
        clean = result["conditions"]["clean"]
        check_confusion(clean.get("raw", clean))
        checked += 1
    return checked


def check_structure_runs() -> int:
    frozen = read(structure.OUT / "frozen_structure.json")["checkpoints"]
    checked = 0
    for experiment, seed in structure.RUNS:
        name = f"{experiment}_{seed}"
        folder = structure.OUT / name
        assert structure.digest(folder / "best.pt") == frozen[name]
        check_history(folder)
        result = read(folder / "evaluation.json")
        assert result["checkpoint_sha256"] == frozen[name]
        check_confusion(result["conditions"]["clean"])
        checked += 1
    return checked


def main() -> None:
    split = read(base.OUT / "split.json")
    assert [len(split[key]) for key in ["train", "val", "cal"]] == [45000, 2500, 2500]
    assert len(set(split["train"] + split["val"] + split["cal"])) == 50000
    merged = read(base.OUT / "split_structure.json")
    assert merged["train"] == split["train"]
    assert merged["val"] == split["val"] + split["cal"]
    summary = {"status": "passed", "base_runs": check_base_runs(), "structure_runs": check_structure_runs()}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
