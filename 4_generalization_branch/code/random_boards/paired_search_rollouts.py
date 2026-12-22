"""Compare two root clicks using shared, exactly sampled compatible mine layouts."""
from bisect import bisect_right
from itertools import accumulate, combinations
import json
from math import comb
from pathlib import Path
import random
import sys

from .generator import load_manifest
from .hrm_search import Search, cells


def compatible_frontier(covered, rules, total, limit=100_000):
    frontier = 0
    for scope, _ in rules:
        frontier |= scope
    free = list(cells(covered & ~frontier))
    stack = [(frontier, 0, total)]
    assignments = []
    for _ in range(limit):
        if not stack:
            return free, assignments

        unknown, mines, remaining = stack.pop()
        while 0 <= remaining <= unknown.bit_count() + len(free):
            safe = forced = 0
            tight = 0
            for scope, count in rules:
                active = scope & unknown
                active_count = active.bit_count()
                needed = count - (scope & mines).bit_count()
                if not 0 <= needed <= active_count:
                    break
                if needed == 0:
                    safe |= active
                elif needed == active_count:
                    forced |= active
                elif not tight or active_count < tight.bit_count():
                    tight = active
            else:
                if remaining == 0:
                    safe |= unknown
                elif remaining == unknown.bit_count() + len(free):
                    forced |= unknown
                if safe & forced:
                    break
                if safe or forced:
                    unknown &= ~(safe | forced)
                    mines |= forced
                    remaining -= forced.bit_count()
                    continue
                if not unknown:
                    assignments.append((mines, remaining, comb(len(free), remaining)))
                else:
                    bit = tight & -tight
                    stack.append((unknown ^ bit, mines, remaining))
                    stack.append((unknown ^ bit, mines | bit, remaining - 1))
            break
    if not stack:
        return free, assignments
    return None


class Continuation:
    """Greedy visible-clue solver shared by both candidate clicks."""

    def __init__(self, search, mines):
        self.search = search
        self.mines = mines
        self.counts = {i: (adjacent & mines).bit_count()
                       for i, adjacent in search.adjacent.items()}

    def wins(self, opened, first):
        search = self.search
        marked = 0
        click = 1 << first
        while True:
            if click & self.mines:
                return False
            pending = click
            while pending:
                bit = pending & -pending
                pending ^= bit
                if opened & bit:
                    continue
                opened |= bit
                cell = bit.bit_length() - 1
                if self.counts[cell] == 0:
                    pending |= search.adjacent[cell] & ~opened

            hidden = search.playable & ~opened
            if hidden.bit_count() == search.total:
                return True

            while True:
                uncertain = hidden & ~marked
                safe = newly_marked = frontier = 0
                risk = {}
                for cell in cells(opened):
                    adjacent = search.adjacent[cell]
                    scope = adjacent & uncertain
                    if not scope:
                        continue
                    count = self.counts[cell] - (adjacent & marked).bit_count()
                    size = scope.bit_count()
                    frontier |= scope
                    if not count:
                        safe |= scope
                    elif count == size:
                        newly_marked |= scope
                    else:
                        probability = count / size
                        for other in cells(scope):
                            risk[other] = max(risk.get(other, 0), probability)
                if safe:
                    click = safe & -safe
                    break
                if newly_marked:
                    marked |= newly_marked
                    continue
                if uncertain & ~frontier:
                    cell = next(cells(uncertain & ~frontier))
                    risk[cell] = (search.total - marked.bit_count()) / uncertain.bit_count()
                assert risk
                click = 1 << min(risk, key=lambda cell: (risk[cell], cell))
                break


def sample_layouts(free, assignments, draws, seed):
    cumulative = list(accumulate(weight for _, _, weight in assignments))
    rng = random.Random(seed)
    total_layouts = cumulative[-1]

    def sampled_layouts():
        for _ in range(draws):
            index = bisect_right(cumulative, rng.randrange(total_layouts))
            boundary_mines, n, _ = assignments[index]
            yield boundary_mines | sum(1 << cell for cell in rng.sample(free, n))

    exhaustive = total_layouts <= draws
    layouts = (
        (boundary | sum(1 << cell for cell in rest)
         for boundary, n, _ in assignments for rest in combinations(free, n))
        if exhaustive else sampled_layouts()
    )
    return total_layouts, exhaustive, layouts


def draw_layouts(search, observation, draws, seed):
    covered, rules = search.constraints(observation)
    enumeration = compatible_frontier(covered, rules, search.total)
    if enumeration is None:
        return None
    return sample_layouts(*enumeration, draws, seed)


def evaluate(state, config, draws):
    trace = state["first_override"]
    search = Search(config["width"], config["height"], config["mask"], config["mine_count"], [], 0)
    observation = trace["clues"]
    sample = draw_layouts(search, observation, draws, f'paired:{state["id"]}')
    if sample is None:
        return None
    total_layouts, exhaustive, layouts = sample
    opened = sum(1 << cell for cell,_ in observation)
    original, chosen = trace["baseline"], trace["chosen"]
    base_only = chosen_only = both = 0
    count = 0
    for mines in layouts:
        count += 1
        continuation = Continuation(search, mines)
        base_win = continuation.wins(opened, original)
        chosen_win = continuation.wins(opened, chosen)
        base_only += base_win and not chosen_win
        chosen_only += chosen_win and not base_win
        both += base_win and chosen_win
    return dict(id=state["id"], draws=count, compatible_layouts=str(total_layouts), exhaustive=exhaustive,
                baseline_only=base_only, mcts_only=chosen_only, both_win=both,
                neither_win=count-base_only-chosen_only-both)


def main():
    trace, manifest, out, draws = sys.argv[1:]
    draws = int(draws)
    _, configs, games = load_manifest(manifest)
    configuration = {game["id"]: configs[game["config_id"]] for game in games}
    states = json.loads(Path(trace).read_text())["details"]
    results = []
    for state in states:
        result = evaluate(state, configuration[state["id"]], draws)
        if result is None:
            result = dict(id=state["id"], status="enumeration_limit")
        results.append(result)
        print(json.dumps(result), flush=True)
    Path(out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
