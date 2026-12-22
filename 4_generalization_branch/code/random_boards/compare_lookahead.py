"""Compare paired CSP games on the development split."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import random

from .benchmark import Worker, compile_worker
from .generator import load_manifest


def compare(manifest, placements, frontier=False):
    metadata, configs, games = load_manifest(manifest)
    if metadata.get("split") != "development":
        raise ValueError("This comparison requires the development split")

    by_config = defaultdict(list)
    for game in games:
        by_config[game["config_id"]].append(game)
    rng = random.Random(20261216)
    selected = [
        game for group in by_config.values()
        for game in rng.sample(group, min(placements, len(group)))
    ]
    rng.shuffle(selected)
    compile_worker()
    groups = defaultdict(list)
    with closing(Worker()) as baseline, closing(Worker(lookahead=True, frontier=frontier)) as lookahead:
        for index, game in enumerate(selected):
            config = configs[game["config_id"]]
            workers = (baseline, lookahead) if index % 2 == 0 else (lookahead, baseline)
            responses = {}
            for worker in workers:
                fields = worker.request(config, game, 30).split("\t")
                if fields[0] not in ("win", "mine_loss") or int(fields[3]):
                    raise RuntimeError(f"{game['id']}: {fields}")
                responses[worker] = fields
            base, trial = responses[baseline], responses[lookahead]
            row = (
                base[0] == "win", trial[0] == "win", float(base[1]), float(trial[1]),
                *map(int, trial[5:9]),
            )
            groups["overall"].append(row)
            groups[f"{config['size']}/{config['mode']}"].append(row)
    return groups


def summarize(rows):
    base, trial, base_seconds, trial_seconds, nanos, guesses, scored, changed = map(sum, zip(*rows))
    return dict(
        games=len(rows), baseline_wins=base, lookahead_wins=trial,
        gains=sum(not row[0] and row[1] for row in rows),
        losses=sum(row[0] and not row[1] for row in rows),
        baseline_ms_per_game=round(1000 * base_seconds / len(rows), 3),
        lookahead_ms_per_game=round(1000 * trial_seconds / len(rows), 3),
        lookahead_ms_per_guess=round(nanos / max(guesses, 1) / 1e6, 3),
        guesses=guesses, scored=scored, changed=changed,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--placements", type=int, default=2)
    parser.add_argument("--frontier", action="store_true")
    args = parser.parse_args()
    if args.placements < 1:
        parser.error("--placements must be positive")
    groups = compare(args.manifest, args.placements, args.frontier)
    print(json.dumps({group: summarize(rows) for group, rows in sorted(groups.items())}, indent=2))


if __name__ == "__main__":
    main()
