"""Root-sampled Monte Carlo tree search over visible Minesweeper observations."""
import math
import random

from .generator import neighbors


def cells(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length() - 1
        bits ^= low


class Search:
    def __init__(self, width, height, playable, total, probabilities, seed):
        self.playable = sum(1 << cell for cell in playable)
        self.total = total
        self.probabilities = probabilities
        self.random = random.Random(seed)
        self.adjacent = {
            cell: sum(1 << other for other in neighbors(cell, width, height, True)
                      if self.playable & (1 << other))
            for cell in playable
        }

    def constraints(self, observation):
        uncovered = sum(1 << cell for cell, _ in observation)
        covered = self.playable ^ uncovered
        return covered, [(self.adjacent[cell] & covered, count)
                         for cell, count in observation
                         if self.adjacent[cell] & covered]

    def sample(self, covered, clues):
        """Draw an approximate layout by randomized, bounded CSP backtracking."""
        frontier = 0
        for scope, _ in clues:
            frontier |= scope
        free = covered ^ frontier
        free_count = free.bit_count()
        budget = 256

        def solve(unknown, mines, remaining):
            nonlocal budget
            if not budget:
                return None
            budget -= 1
            while True:
                safe = forced = 0
                if remaining < 0 or remaining > unknown.bit_count() + free_count:
                    return None
                if remaining == 0:
                    safe |= unknown
                elif remaining == unknown.bit_count() + free_count:
                    forced |= unknown
                for scope, count in clues:
                    need = count - (mines & scope).bit_count()
                    active = unknown & scope
                    if need < 0 or need > active.bit_count():
                        return None
                    if need == 0:
                        safe |= active
                    elif need == active.bit_count():
                        forced |= active
                if safe & forced:
                    return None
                if not (safe or forced):
                    break
                unknown &= ~(safe | forced)
                mines |= forced
                remaining -= forced.bit_count()

            if not unknown:
                return mines | sum(1 << cell for cell in self.random.sample(list(cells(free)), remaining))

            scopes = [scope & unknown for scope, _ in clues if scope & unknown]
            tight = min(scopes, key=int.bit_count)
            cell = self.random.choice(list(cells(tight)))
            bit = 1 << cell
            p = min(.95, max(.05, self.probabilities[cell]))
            first = self.random.random() < p
            for mined in (first, not first):
                result = solve(unknown ^ bit, mines | bit if mined else mines, remaining - mined)
                if result is not None:
                    return result
            return None

        return solve(frontier, 0, self.total)

    def actions(self, observation):
        covered, clues = self.constraints(observation)
        safe = self.proven_safe(clues)
        if safe:
            return [next(cells(safe))]
        mines = 0
        for scope, count in clues:
            if count == scope.bit_count():
                mines |= scope
        return sorted(cells(covered & ~mines), key=self.probabilities.__getitem__)[:4]

    @staticmethod
    def proven_safe(clues):
        safe = 0
        for scope, count in clues:
            if count == 0:
                safe |= scope
        return safe

    def deduce(self, observation, baseline):
        choice = self.proven_click(observation, baseline)
        return baseline if choice is None else choice

    def proven_click(self, observation, baseline):
        safe = self.deduced_safe(observation)
        return next(cells(safe), None) if not (safe & (1 << baseline)) else baseline

    def deduced_safe(self, observation):
        covered, clues = self.constraints(observation)
        rules = clues + [(covered, self.total)]
        known_mines = 0
        while True:
            active = [(scope & ~known_mines, count - (scope & known_mines).bit_count())
                      for scope, count in rules]
            safe = self.proven_safe(active)
            if safe:
                break
            forced = 0
            for scope, count in active:
                if count == scope.bit_count():
                    forced |= scope
            if forced:
                known_mines |= forced
                continue
            for outer, outer_count in active:
                for inner, inner_count in active:
                    if inner and inner != outer and not inner & ~outer:
                        difference = outer ^ inner
                        remaining = outer_count - inner_count
                        if remaining == 0:
                            safe |= difference
                        elif remaining == difference.bit_count():
                            forced |= difference
            if safe or not forced:
                break
            known_mines |= forced
        return safe

    def reveal(self, observation, cell, mines):
        visible = dict(observation)
        pending = 1 << cell
        while pending:
            low = pending & -pending
            pending ^= low
            index = low.bit_length() - 1
            if index in visible:
                continue
            count = (self.adjacent[index] & mines).bit_count()
            visible[index] = count
            if not count:
                pending |= self.adjacent[index]
        return tuple(sorted(visible.items()))

    def choose(self, observation, baseline, simulations, depth=4, trace=None):
        covered, clues = self.constraints(observation)
        actions = [baseline, *(cell for cell in self.actions(observation) if cell != baseline)][:4]
        if len(actions) == 1:
            return baseline, 0
        tree = {observation: {cell: [0, 0.] for cell in actions}}
        completed = 0
        sampled_mines = dict.fromkeys(actions, 0) if trace is not None else None
        safe_total = self.playable.bit_count() - self.total
        for _ in range(simulations):
            mines = self.sample(covered, clues)
            if mines is None:
                continue
            completed += 1
            if sampled_mines is not None:
                for action in actions:
                    sampled_mines[action] += bool(mines & (1 << action))
            state = observation
            path = []
            expanded = False
            reward = 0.
            for _ in range(depth):
                if expanded:
                    options = self.actions(state)
                    if not options:
                        break
                    cell = options[0]
                else:
                    if state not in tree:
                        tree[state] = {cell: [0, 0.] for cell in self.actions(state)}
                        expanded = True
                    node = tree[state]
                    if not node:
                        break
                    visits = sum(count for count, _ in node.values())
                    cell = max(node, key=lambda action: (
                        node[action][1] / node[action][0]
                        + math.sqrt(2 * math.log(max(1, visits)) / node[action][0])
                        if node[action][0] else math.inf
                    ))
                    path.append(node[cell])
                if mines & (1 << cell):
                    reward = 0.
                    break
                state = self.reveal(state, cell, mines)
                if len(state) == safe_total:
                    reward = 1.
                    break
                reward = .5 + .5 * (len(state) - len(observation)) / (safe_total - len(observation))
            for stats in path:
                stats[0] += 1
                stats[1] += reward

        root = tree[observation]
        if trace is not None:
            trace.update(layouts=completed, candidates=[
                dict(cell=cell, hrm_risk=self.probabilities[cell], sampled_mines=sampled_mines[cell],
                     visits=count, score=value/count if count else None)
                for cell,(count,value) in root.items()
            ])
        if any(count < 2 for count, _ in root.values()):
            return baseline, completed
        return max(actions, key=lambda cell: root[cell][1] / root[cell][0]), completed
