"""Classify fatal proof-first HRM guesses using only pre-click information."""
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
    _, configs, _ = load_manifest(manifest)
    outcomes = Counter(row["status"] for row in records)
    classifications = Counter()
    details = []
    for row in records:
        if row["fatal_decision"] != "guess":
            continue
        snapshot = row["fatal_observation"]
        [(cell, predicted)] = snapshot["mine_clicks"]
        config = configs[row["config_id"]]
        search = Search(config["width"],config["height"],config["mask"],config["mine_count"],[],0)
        assert not search.deduced_safe(snapshot["clues"])
        covered,rules = search.constraints(snapshot["clues"])
        enumeration = compatible_frontier(covered,rules,search.total,limit=limit)
        result = dict(id=row["id"],cell=cell,hrm_probability=predicted)
        if enumeration is None:
            category = "unresolved"
        else:
            weights,total = posterior_mine_weights(covered,*enumeration)
            lowest = min(weights.values())
            category = ("provable_safe_available" if lowest == 0 else
                        "above_minimum_risk" if weights[cell] > lowest else "minimum_risk")
            result.update(exact_risk=weights[cell]/total,minimum_risk=lowest/total,
                          excess_risk=(weights[cell]-lowest)/total,
                          all_covered_tied=min(weights.values())==max(weights.values()),
                          safe_cells=sum(weight==0 for weight in weights.values()))
        classifications[category] += 1
        result["classification"] = category
        details.append(result)

    excess = [row["excess_risk"] for row in details if row["classification"]=="above_minimum_risk"]
    return dict(games=len(records),outcomes=outcomes,fatal_guesses=len(details),
                search_limit=limit, classifications=classifications,
                minimum_risk_all_covered_tied=sum(row.get("all_covered_tied",False) for row in details),
                above_minimum_risk_gap=dict(mean=mean(excess) if excess else None,
                                           median=median(excess) if excess else None,
                                           above_five_points=sum(gap>.05 for gap in excess)),
                details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","games","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--search-limit",type=int,default=100_000)
    args = parser.parse_args()
    if args.search_limit < 1:
        parser.error("--search-limit must be positive")
    with args.games.open() as stream:
        result=audit(args.manifest,list(map(json.loads,stream)),args.search_limit)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({key:value for key,value in result.items() if key!="details"},indent=2))


if __name__ == "__main__":
    main()
