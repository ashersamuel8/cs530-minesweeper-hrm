"""Audit baseline CSP choices and verify replay against saved development outcomes."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path

from .benchmark import Worker, compile_worker
from .generator import load_manifest


def audit(manifest, baseline_path):
    metadata, configs, games = load_manifest(manifest)
    if metadata.get("split") != "development":
        raise ValueError("The audit requires development boards")
    with baseline_path.open() as stream:
        baseline = {row["id"]: row for row in map(json.loads, stream)}

    compile_worker()
    groups = defaultdict(Counter)
    with closing(Worker(audit=True)) as worker:
        for game in games:
            config = configs[game["config_id"]]
            fields = worker.request(config, game, 30).split("\t")
            status, _, probes, invalid, remaining = fields[:5]
            expected = baseline[game["id"]]
            observed = (status, int(probes), int(invalid), int(remaining))
            recorded = tuple(expected[key] for key in (
                "status", "probes", "invalid_actions", "remaining_safe",
            ))
            if status not in ("win", "mine_loss") or observed != recorded:
                raise RuntimeError(f"{game['id']}: observed {observed}, expected {recorded}")
            loss_kind, guesses, alternatives, ties, fatal_alternative, fatal_tie = fields[5:]
            counts = Counter(
                games=1, wins=int(status == "win"), constrained_guesses=int(guesses),
                guesses_with_near_tie=int(alternatives), guesses_with_tie=int(ties),
                fatal_guesses_with_near_tie=int(fatal_alternative == "true"),
                fatal_guesses_with_tie=int(fatal_tie == "true"),
            )
            if status == "mine_loss":
                counts[f"loss_{loss_kind}"] = 1
            groups["overall"].update(counts)
            groups[f"{config['size']}/{config['mode']}"].update(counts)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest, args.baseline), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
