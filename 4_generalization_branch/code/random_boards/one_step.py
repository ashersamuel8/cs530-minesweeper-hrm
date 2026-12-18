"""One-click information value for equally risky Minesweeper guesses."""
from math import sqrt
from statistics import mean, stdev

from .paired_search_rollouts import compatible_frontier, sample_layouts


def mine_weight(cell, free, assignments):
    if cell in free:
        # Symmetry gives every free cell the same share of the free mines.
        return sum(weight * remaining for _, remaining, weight in assignments), len(free)
    bit = 1 << cell
    return sum(weight for mines, _, weight in assignments if mines & bit), 1


def score(search, observation, previous_opened, candidate, mines):
    if mines & (1 << candidate):
        return 0
    revealed = search.reveal(observation, candidate, mines)
    covered, rules = search.constraints(revealed)
    newly_opened = search.playable & ~covered & ~previous_opened
    safe = search.proven_safe(rules)
    for cell, clue in revealed:
        if not (newly_opened & (1 << cell)):
            continue
        new_scope = search.adjacent[cell] & covered
        if not new_scope:
            continue
        for scope, count in rules:
            if count != clue:
                continue
            if not (scope & ~new_scope):
                safe |= new_scope & ~scope
            if not (new_scope & ~scope):
                safe |= scope & ~new_scope
    return newly_opened.bit_count() - 1 + safe.bit_count()


def choose_one_step(search, observation, baseline, seed, draws=12):
    candidates = [cell for cell in search.actions(observation) if cell != baseline]
    if not candidates:
        return baseline, False
    covered, rules = search.constraints(observation)
    enumeration = compatible_frontier(covered, rules, search.total, limit=512)
    if enumeration is None:
        return baseline, False
    free, assignments = enumeration
    numerator, denominator = mine_weight(baseline, free, assignments)
    tied = []
    for cell in candidates:
        other, scale = mine_weight(cell, free, assignments)
        if other * denominator == numerator * scale:
            tied.append(cell)
    if not tied:
        return baseline, False

    _, exhaustive, layouts = sample_layouts(free, assignments, draws, seed)
    differences = {cell: [] for cell in tied}
    opened = search.playable & ~covered
    for layout in layouts:
        original = score(search, observation, opened, baseline, layout)
        for cell in tied:
            differences[cell].append(score(search, observation, opened, cell, layout) - original)
    best = baseline
    improvement = 0.
    for cell, samples in differences.items():
        average = mean(samples)
        uncertainty = 0. if exhaustive else 2 * stdev(samples) / sqrt(len(samples))
        if average > max(uncertainty, improvement):
            best, improvement = cell, average
    return best, True
