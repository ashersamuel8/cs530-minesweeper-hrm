"""Compare sampled HRM decisions with exact inference from visible clues."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from .generator import load_manifest
from .hrm_search import Search
from .one_step import posterior_mine_weights
from .paired_search_rollouts import compatible_frontier


def audit(manifest, records, limit):
    _, configs, games = load_manifest(manifest)
    config_ids = {game["id"]: game["config_id"] for game in games}
    counts = {kind: Counter() for kind in ("guess", "confident")}
    gaps = []
    covered_details = []
    for row in records:
        config = configs[config_ids[row["id"]]]
        search = Search(config["width"],config["height"],config["mask"],config["mine_count"],[],0)
        for kind, sample in row["constraint_samples"].items():
            stats = counts[kind]
            stats["sampled_states"] += 1
            covered,rules = search.constraints(sample["clues"])
            enumeration = compatible_frontier(covered,rules,search.total,limit=limit)
            if enumeration is None:
                stats["unresolved_states"] += 1
                continue

            weights,total = posterior_mine_weights(covered,*enumeration)
            lowest = min(weights.values())
            safe_cells = sum(weight == 0 for weight in weights.values())
            stats["states_with_proven_safe"] += bool(safe_cells)
            stats["solved_states"] += 1
            stats["clicked_cells"] += len(sample["clicks"])
            stats["clicked_proven_mines"] += sum(weights[cell] == total for cell,_ in sample["clicks"])
            stats["states_clicking_proven_mines"] += any(weights[cell] == total for cell,_ in sample["clicks"])
            if kind == "guess":
                [(cell,probability)] = sample["clicks"]
                if safe_cells:
                    stats["guesses_missing_proven_safe"] += weights[cell] > 0
                else:
                    gap = (weights[cell]-lowest)/total
                    gaps.append(gap)
                    stats["guesses_above_minimum_risk"] += weights[cell] > lowest
                    covered_details.append(dict(id=row["id"],cell=cell,hrm_probability=probability,
                                                exact_risk=weights[cell]/total,minimum_risk=lowest/total))
    return dict(states=counts, minimum_risk_gaps=dict(
        states_without_proven_safe=len(gaps), mean=mean(gaps) if gaps else None,
        median=median(gaps) if gaps else None, more_than_five_points=sum(gap>.05 for gap in gaps),
    ), details=covered_details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","games","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--search-limit",type=int,default=8192)
    args = parser.parse_args()
    if args.search_limit < 1:
        parser.error("--search-limit must be positive")
    with args.games.open() as stream:
        results = audit(args.manifest,list(map(json.loads,stream)),args.search_limit)
    args.out.write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps({key:value for key,value in results.items() if key!="details"},indent=2))


if __name__ == "__main__":
    main()
