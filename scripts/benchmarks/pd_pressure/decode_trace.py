"""Generate the low-load and uneven-decode traces for vLLM bench serve."""

import argparse
import json
import random
import sys


def trace_rows(scenario, seed):
    """One row per arrival. Each hash denotes 128 input tokens."""
    if scenario == "low":
        schedule = [
            (1.4 * i, "a" if i % 3 else "b", 256 if i % 2 else 384, 12)
            for i in range(20)
        ]
    elif scenario == "uneven":
        schedule = [(0, "a", 768, 8), (1.4, "b", 256, 8)]
        for wave in range(3):
            schedule.extend(
                [
                    (3 + wave * 1.65, "a", 1792, 224),
                    (3.72 + wave * 1.65, "b", 256, 224),
                ]
            )
        schedule.extend((9.8 + 1.4 * i, "a", 1280, 48) for i in range(5))
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    rng = random.Random(seed)
    for index, (arrival, group, prompt, output) in enumerate(schedule):
        shared = 5 if group == "a" and prompt >= 768 else 1
        base = (seed << 32) + (0 if group == "a" else 1024)
        private = base + 4096 + 32 * index
        yield {
            "timestamp": round(arrival + (rng.uniform(0, 0.1) if index else 0), 4),
            "input_length": prompt,
            "output_length": output,
            "hash_ids": list(range(base, base + shared))
            + list(range(private, private + prompt // 128 - shared)),
            "traffic_class": group,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("low", "uneven"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    for row in trace_rows(args.scenario, args.seed):
        print(json.dumps(row), file=sys.stdout)


if __name__ == "__main__":
    main()
