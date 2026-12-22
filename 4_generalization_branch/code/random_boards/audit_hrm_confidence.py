"""Check whether each confidently clicked mine could be safe in any feasible layout."""
from collections import Counter
from pathlib import Path
import json
import sys

from random_boards.generator import load_manifest, neighbors

def can_be_safe(covered, constraints, total, cell, limit=20000):
    frontier = 0
    for scope, _ in constraints:
        frontier |= scope
    excluded = 1 << cell
    free_count = (covered & ~frontier & ~excluded).bit_count()
    stack = [(frontier & ~excluded, 0, total)]
    for _ in range(limit):
        if not stack:
            return "forced_mine"
        unknown, mines, left = stack.pop()
        while True:
            if not 0 <= left <= unknown.bit_count() + free_count:
                break
            forced = safe = 0
            active_scopes = []
            for scope, count in constraints:
                active = scope & unknown
                need = count - (scope & mines).bit_count()
                if not 0 <= need <= active.bit_count():
                    break
                if not need:
                    safe |= active
                elif need == active.bit_count():
                    forced |= active
                else:
                    active_scopes.append(active)
            else:
                if left == 0:
                    safe |= unknown
                elif left == unknown.bit_count() + free_count:
                    forced |= unknown
                if safe & forced:
                    break
                if safe or forced:
                    unknown &= ~(safe | forced)
                    mines |= forced
                    left -= forced.bit_count()
                    continue
                if not unknown:
                    return "could_be_safe"
                tight = min(active_scopes, key=int.bit_count)
                bit = tight & -tight
                stack.append((unknown ^ bit, mines | bit, left - 1))
                stack.append((unknown ^ bit, mines, left))
            break
    return "unresolved"

def load_rows(path):
    return {r["id"]: r for r in map(json.loads, path.open())}

def main():
    root, pilot, manifest = map(Path, sys.argv[1:])
    _, configs, _ = load_manifest(manifest)
    result = {}
    for mode, earlier in (("batch", "audit"), ("single", "single")):
        rows = load_rows(root / mode / "games.jsonl")
        prior = load_rows(pilot / earlier / "games.jsonl")
        assert rows.keys() == prior.keys() and len(rows) == 96
        cells = Counter()
        games = Counter()
        details = []
        status_mismatches = sum(row["status"] != prior[key]["status"] for key,row in rows.items())
        for key, row in rows.items():
            snapshot = row.get("fatal_observation")
            if snapshot is None:
                assert row["fatal_decision"] not in ("confident_single", "confident_batch")
                continue
            config = configs[row["config_id"]]
            opened = {cell for cell, _ in snapshot["clues"]}
            covered = sum(1 << cell for cell in config["mask"] if cell not in opened)
            rules = [
                (sum(1 << n for n in neighbors(cell, config["width"], config["height"], True)
                     if covered & (1 << n)), clue)
                for cell, clue in snapshot["clues"]
            ]
            checked = []
            for cell, probability in snapshot["mine_clicks"]:
                assert covered & (1 << cell) and probability < .002
                classification = can_be_safe(covered, rules, config["mine_count"], cell)
                cells[classification] += 1
                checked.append(dict(cell=cell, probability=probability, classification=classification))
            categories = {hit["classification"] for hit in checked}
            assert categories
            if categories == {"forced_mine"}:
                game_class = "all_mine_clicks_provable"
            elif "forced_mine" in categories:
                game_class = "some_mine_clicks_provable"
            elif "unresolved" in categories:
                game_class = "unresolved"
            else:
                game_class = "no_mine_click_provable"
            games[game_class] += 1
            details.append(dict(id=key, fatal_decision=row["fatal_decision"], game_class=game_class, clicks=checked))
        result[mode] = dict(games=len(rows), outcome_disagreements=status_mismatches,
                            mine_clicks=cells, confident_losses=games, details=details)
    (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!="details"} for k,v in result.items()}, indent=2))

if __name__ == "__main__":
    main()
