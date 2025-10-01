#!/usr/bin/env python3
"""Summarize multi-seed accuracy logs.

Parses `run_10seed.log` (or a user-specified file) and reports the mean and
standard deviation of dev/test accuracies for each experimental configuration
across all seeds contained in the log.
"""

from __future__ import annotations

import argparse
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


ACC_PATTERN = re.compile(r"^(dev|test) acc :: ([0-9]*\.?[0-9]+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log_path",
        nargs="?",
        default="run_10seed.log",
        help="Path to the multi-seed log file (default: run_10seed.log)",
    )
    return parser.parse_args()


def summarize(values: List[float]) -> tuple[float, float]:
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def main() -> None:
    args = parse_args()
    log_path = Path(args.log_path)
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    # scenario -> {"dev": [...], "test": [...]}
    score_store: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: {"dev": [], "test": []}
    )

    current_scenario: str | None = None
    last_dev: float | None = None

    with log_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("Running with seed"):
                # Reset scenario-specific state when we encounter a new seed.
                current_scenario = None
                last_dev = None
                continue

            if line.startswith("Running ") and not line.startswith("Running with"):
                current_scenario = line[len("Running ") :].strip()
                last_dev = None
                continue

            match = ACC_PATTERN.match(line)
            if not match:
                continue

            metric, value = match.groups()
            score = float(value)

            if metric == "dev":
                last_dev = score
            elif metric == "test":
                if current_scenario is None:
                    raise ValueError(
                        "Encountered test accuracy before any scenario header"
                    )
                if last_dev is None:
                    raise ValueError(
                        f"Encountered test acc for {current_scenario} without a preceding dev acc"
                    )
                score_store[current_scenario]["dev"].append(last_dev)
                score_store[current_scenario]["test"].append(score)
            else:
                raise ValueError(f"Unexpected metric type: {metric}")

    if not score_store:
        raise ValueError("No accuracies were parsed from the log file.")

    header = f"{'Scenario':<24} {'N':>3} {'Dev Acc (mean±std)':>22} {'Test Acc (mean±std)':>24}"
    print(header)
    print("-" * len(header))

    for scenario in sorted(score_store):
        dev_scores = score_store[scenario]["dev"]
        test_scores = score_store[scenario]["test"]
        if len(dev_scores) != len(test_scores):
            raise ValueError(f"Mismatched dev/test counts for {scenario}")

        count = len(dev_scores)
        dev_mean, dev_std = summarize(dev_scores)
        test_mean, test_std = summarize(test_scores)

        dev_summary = f"{dev_mean:.3f}±{dev_std:.3f}"
        test_summary = f"{test_mean:.3f}±{test_std:.3f}"

        print(
            f"{scenario:<24} {count:>3} "
            f"{dev_summary:>22} {test_summary:>24}"
        )


if __name__ == "__main__":
    main()
