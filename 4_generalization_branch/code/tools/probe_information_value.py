"""Compare safest-click, one-step rollout, and optimal play on tiny boards.

Run from code/ with python -m tools.probe_information_value.
Each possible layout is equally likely conditional on a safe opening click.
"""
from collections import defaultdict
from functools import cache
from itertools import combinations
import json

from random_boards.generator import neighbors


def compare(width, height, playable, mine_count, opening):
    adjacent = {
        cell: set(neighbors(cell, width, height, diagonal=True)) & playable
        for cell in playable
    }
    layouts = tuple(
        frozenset(cells) for cells in combinations(sorted(playable - {opening}), mine_count)
    )

    @cache
    def reveal(layout_id, click):
        mines = layouts[layout_id]
        pending = [click]
        clues = {}
        while pending:
            cell = pending.pop()
            if cell in clues:
                continue
            clues[cell] = len(adjacent[cell] & mines)
            if clues[cell] == 0:
                pending.extend(adjacent[cell] - clues.keys())
        return frozenset(clues.items())

    @cache
    def outcomes(belief, click):
        branches = defaultdict(list)
        for layout_id in belief:
            if click not in layouts[layout_id]:
                branches[reveal(layout_id, click)].append(layout_id)
        return tuple((clues, tuple(ids)) for clues, ids in branches.items())

    def risk(belief, click):
        return sum(click in layouts[layout_id] for layout_id in belief)

    @cache
    def wins(belief, covered, policy):
        if len(covered) == mine_count:
            return len(belief)
        safest = min(covered, key=lambda cell: (risk(belief, cell), cell))
        # A guaranteed safe click can only add clues and cannot end the game in a loss.
        if policy == "safest" or risk(belief, safest) == 0:
            chosen = safest
        elif policy == "optimal":
            return max(
                continuation_wins(belief, covered, cell, policy) for cell in covered
            )
        else:
            # Evaluate each click with the same safest-click continuation policy.
            chosen = min(covered, key=lambda cell: (
                -continuation_wins(belief, covered, cell, "safest"),
                risk(belief, cell),
                cell,
            ))
        return continuation_wins(belief, covered, chosen, policy)

    def continuation_wins(belief, covered, click, policy):
        return sum(
            wins(ids, covered - {cell for cell, _ in clues}, policy)
            for clues, ids in outcomes(belief, click)
        )

    result = {"layouts": len(layouts)}
    belief = tuple(range(len(layouts)))
    for policy in ("safest", "lookahead", "optimal"):
        result[policy] = continuation_wins(belief, frozenset(playable), opening, policy)
    return result


def main():
    scenarios = [
        ("rectangle", set(range(12))),
        ("with_hole", set(range(12)) - {5}),
        ("irregular", set(range(12)) - {0, 7, 11}),
    ]
    for name, playable in scenarios:
        totals = defaultdict(int)
        for mine_count in (2, 3):
            for opening in sorted(playable):
                for key, count in compare(4, 3, playable, mine_count, opening).items():
                    totals[key] += count
        print(json.dumps({"board": name, **totals}))


if __name__ == "__main__":
    main()
