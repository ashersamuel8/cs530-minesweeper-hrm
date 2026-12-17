"""Standard-library-only configuration/mask generator. Coordinates are row-major.

The distribution is hierarchical, not uniform over connected masks: choose a
size/density/method stratum, dimensions uniformly among feasible ordered pairs,
then apply that method. Rejection conditions the distribution on valid masks.
"""
import argparse
import hashlib
import json
import math
import random
from collections import deque
from pathlib import Path

SIZES = {"small": (20, 225), "medium": (226, 900), "large": (901, 2500)}
# Integer percentage bounds; upper endpoints are exclusive except extreme.
MODES = {"easy": (5, 12), "medium": (12, 18), "hard": (18, 24), "extreme": (24, 30)}
METHODS = ("rectangle", "growth", "carving", "structured")
VERSION = 1


def neighbors(i, width, height, diagonal=False):
    y, x = divmod(i, width)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if not (dx or dy) or (not diagonal and abs(dx) + abs(dy) != 1):
                continue
            xx, yy = x + dx, y + dy
            if 0 <= xx < width and 0 <= yy < height:
                yield yy * width + xx


def connected(mask, width, height):
    if not mask:
        return False
    seen = {min(mask)}
    queue = deque(seen)
    while queue:
        for j in neighbors(queue.popleft(), width, height):
            if j in mask and j not in seen:
                seen.add(j)
                queue.append(j)
    return len(seen) == len(mask)


def normalize(mask, width):
    xs = [i % width for i in mask]
    ys = [i // width for i in mask]
    x0, y0 = min(xs), min(ys)
    w, h = max(xs) - x0 + 1, max(ys) - y0 + 1
    return {(i // width - y0) * w + i % width - x0 for i in mask}, w, h


def removal_connected(mask, removed, width, height):
    """Fast sufficient local test; fall back to a complete connectivity check."""
    adjacent = set(neighbors(removed, width, height)) & mask
    if len(adjacent) <= 1:
        return True
    local = set(neighbors(removed, width, height, True)) & mask
    seen = {min(adjacent)}
    todo = list(seen)
    while todo:
        for j in neighbors(todo.pop(), width, height):
            if j in local and j not in seen:
                seen.add(j)
                todo.append(j)
    return adjacent <= seen or connected(mask, width, height)


def mine_counts(n, mode):
    lo, hi = MODES[mode]
    return [m for m in range(1, n) if 100 * m >= lo * n and
            (100 * m <= hi * n if mode == "extreme" else 100 * m < hi * n)]


def density_mode(m, n):
    for mode in MODES:
        lo, hi = MODES[mode]
        if 100 * m >= lo * n and (100 * m <= hi * n if mode == "extreme" else 100 * m < hi * n):
            return mode
    raise ValueError("density outside configured range")


def make_mask(rng, size, method, dimensions=None):
    lo, hi = SIZES[size]
    dimensions = dimensions if dimensions is not None else [(w, h) for w in range(5, 51) for h in range(5, 51)
                  if max(lo, math.ceil(.3 * w * h)) <= min(hi, w * h)
                  and (method != "rectangle" or lo <= w * h <= hi)]
    w, h = rng.choice(dimensions)
    area = w * h
    target = rng.randint(max(lo, math.ceil(.3 * area)), min(hi, area))
    all_cells = set(range(area))
    subtype = method
    if method == "rectangle":
        mask = all_cells
    elif method == "growth":
        mask = {rng.randrange(area)}
        fringe = set(neighbors(next(iter(mask)), w, h))
        while len(mask) < target:
            cell = rng.choice(sorted(fringe))
            fringe.remove(cell)
            mask.add(cell)
            fringe.update(j for j in neighbors(cell, w, h) if j not in mask)
    elif method == "carving":
        mask = all_cells.copy()
        candidates = list(range(area))
        rng.shuffle(candidates)
        for cell in candidates:
            if len(mask) <= target:
                break
            mask.remove(cell)
            if not removal_connected(mask, cell, w, h):
                mask.add(cell)
    elif method == "structured":
        subtype = rng.choice(("ellipse", "cross", "L", "ring"))
        # Variable thickness/extent and reflected orientation, retaining one
        # connected component. Subsequent cropping removes external padding.
        tx = rng.randint(max(1, w // 5), max(1, w // 2))
        ty = rng.randint(max(1, h // 5), max(1, h // 2))
        mask = set()
        for y in range(h):
            for x in range(w):
                if subtype == "ellipse":
                    keep = ((x - (w - 1) / 2) / (w / 2)) ** 2 + ((y - (h - 1) / 2) / (h / 2)) ** 2 <= 1
                elif subtype == "cross":
                    keep = (w - tx)//2 <= x < (w - tx)//2 + tx or (h - ty)//2 <= y < (h - ty)//2 + ty
                elif subtype == "L":
                    keep = x < tx or y < ty
                else:
                    keep = x < tx or x >= w - tx or y < ty or y >= h - ty
                if keep:
                    mask.add(y * w + x)
        if rng.random() < .5:
            mask = {(h - 1 - i // w) * w + i % w for i in mask}
        if rng.random() < .5:
            mask = {i // w * w + w - 1 - i % w for i in mask}
    else:
        raise ValueError(method)
    mask, w, h = normalize(mask, w)
    return mask, w, h, subtype


def validate_mask(mask, w, h, size=None):
    assert 5 <= w <= 50 and 5 <= h <= 50, "bounding dimensions"
    assert len(mask) >= 20 and 10 * len(mask) >= 3 * w * h, "occupancy"
    assert all(0 <= i < w * h for i in mask), "cell range"
    assert connected(mask, w, h), "connectivity"
    normalized, ww, hh = normalize(mask, w)
    assert (ww, hh, normalized) == (w, h, mask), "non-tight bounding box"
    if size:
        assert SIZES[size][0] <= len(mask) <= SIZES[size][1], "size"


def validate_game(game, config):
    mask = set(config["mask"])
    mines = set(game["mines"])
    assert len(mines) == config["mine_count"] == len(game["mines"])
    assert mines <= mask and config["opening"] not in mines
    assert game["config_id"] == config["id"]
    assert config["opening"] == min(mask)
    assert density_mode(len(mines), len(mask)) == config["mode"]


def explicit_configuration(width, height, mine_count, mask=None, config_id="explicit"):
    """Create a validated explicit rectangle or row-major playable mask."""
    mask = set(range(width * height)) if mask is None else set(mask)
    validate_mask(mask, width, height)
    size = next(k for k, (lo, hi) in SIZES.items() if lo <= len(mask) <= hi)
    mode = density_mode(mine_count, len(mask))
    return dict(id=config_id, width=width, height=height, mask=sorted(mask),
                playable_cells=len(mask), size=size, mode=mode, method="explicit", subtype="explicit",
                mine_count=mine_count, density=mine_count/len(mask), opening=min(mask),
                occupancy=len(mask)/(width*height), aspect_ratio=max(width,height)/min(width,height))


def clues(mask, mines, width, height):
    return {i: sum(j in mines for j in neighbors(i, width, height, True)) for i in mask - mines}


def reveal(mask, mines, width, height, opened, cell):
    """Reference zero expansion, used independently to check the Java adapter."""
    assert cell in mask
    if cell in mines:
        return set(opened), True
    counts = clues(mask, mines, width, height)
    result = set(opened)
    todo = [cell]
    while todo:
        i = todo.pop()
        if i in result:
            continue
        result.add(i)
        if counts[i] == 0:
            todo.extend(j for j in neighbors(i, width, height, True)
                        if j in mask and j not in mines and j not in result)
    return result, False


def generate(out, per_stratum=20, placements=25, seed=20261120):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Do not accidentally overwrite a frozen evaluation dataset.
    if (out / "configs.jsonl").exists() or (out / "games.jsonl").exists():
        raise FileExistsError(f"manifest already exists in {out}")
    if per_stratum < 1 or placements < 1:
        raise ValueError("counts must be positive")
    rng = random.Random(seed)
    configs, games, rejected = [], [], {}
    seen = set()  # Unique geometry across the entire manifest, including modes.
    for size in SIZES:
        for mode in MODES:
            for method in METHODS:
                attempts = 0
                for ordinal in range(per_stratum):
                    while True:
                        attempts += 1
                        if attempts > per_stratum * 1000:
                            raise RuntimeError(f"cannot fill {size}/{mode}/{method}")
                        shape_seed = rng.getrandbits(63)
                        mask, w, h, subtype = make_mask(random.Random(shape_seed), size, method)
                        try:
                            validate_mask(mask, w, h, size)
                        except AssertionError:
                            rejected[f"{size}/{mode}/{method}"] = rejected.get(f"{size}/{mode}/{method}", 0) + 1
                            continue
                        key = (w, h, tuple(sorted(mask)))
                        if key in seen or not mine_counts(len(mask), mode):
                            continue
                        seen.add(key)
                        break
                    cid = f"{size}_{mode}_{method}_{ordinal:03d}"
                    count = rng.choice(mine_counts(len(mask), mode))
                    placement_seed = rng.getrandbits(63)
                    config = dict(id=cid, size=size, mode=mode, method=method, subtype=subtype,
                                  width=w, height=h, mask=sorted(mask), playable_cells=len(mask),
                                  occupancy=len(mask) / (w * h), aspect_ratio=max(w, h) / min(w, h),
                                  mine_count=count, density=count / len(mask), opening=min(mask),
                                  shape_seed=shape_seed, placement_seed=placement_seed)
                    configs.append(config)
                    prng = random.Random(placement_seed)
                    candidates = sorted(mask - {min(mask)})
                    for repeat in range(placements):
                        board_seed, solver_seed = prng.getrandbits(63), prng.getrandbits(63)
                        game = dict(id=f"{cid}_{repeat:03d}", config_id=cid, board_seed=board_seed,
                                    solver_seed=solver_seed,
                                    mines=sorted(random.Random(board_seed).sample(candidates, count)))
                        validate_game(game, config)
                        games.append(game)
                print(f"generated {size}/{mode}/{method}: {per_stratum} masks", flush=True)
    for filename, records in (("configs.jsonl", configs), ("games.jsonl", games)):
        (out / filename).write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records))
    metadata = dict(version=VERSION, split="development", seed=seed, per_stratum=per_stratum,
                    placements=placements, configs=len(configs), games=len(games), rejected_masks=rejected,
                    sizes=SIZES, modes=MODES, methods=METHODS,
                    hashes={name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                            for name in ("configs.jsonl", "games.jsonl")})
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    write_preview(out, configs)
    return metadata


def write_preview(out, configs):
    selected = {}
    for c in configs:
        selected.setdefault((c["size"], c["method"]), c)
    cards = []
    for c in selected.values():
        cells = "".join(f'<rect x="{i % c["width"]}" y="{i // c["width"]}" width=".9" height=".9" fill="#5b8fb9"/>'
                        for i in c["mask"])
        cards.append(f'<section><h3>{c["size"]} · {c["method"]}</h3><p>{c["width"]}×{c["height"]}; '
                     f'{c["playable_cells"]} cells; {c["occupancy"]:.0%} occupancy</p>'
                     f'<svg viewBox="-1 -1 {c["width"] + 2} {c["height"] + 2}" height="220">{cells}</svg></section>')
    Path(out, "preview.html").write_text('<!doctype html><meta charset="utf-8"><title>Board masks</title>'
        '<style>body{font:15px system-ui;background:#f4f6f8;padding:24px}main{display:grid;'
        'grid-template-columns:repeat(4,1fr);gap:16px}section{background:white;padding:12px}svg{width:100%}</style>'
        '<h1>Development board masks</h1><p>Blue cells are playable; blank regions are absent.</p><main>'
        + "".join(cards) + '</main>')


def load_manifest(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "manifest.json").read_text())
    for filename, digest in metadata["hashes"].items():
        assert hashlib.sha256((directory / filename).read_bytes()).hexdigest() == digest, filename
    configs = [json.loads(line) for line in (directory / "configs.jsonl").read_text().splitlines()]
    games = [json.loads(line) for line in (directory / "games.jsonl").read_text().splitlines()]
    by_id = {c["id"]: c for c in configs}
    assert len(by_id) == len(configs) == metadata["configs"]
    assert len({g["id"] for g in games}) == len(games) == metadata["games"]
    if not metadata.get("rectangle_geometry_exception", False):
        assert len({(c["width"], c["height"], tuple(c["mask"])) for c in configs}) == len(configs), "duplicate geometry"
    for c in configs:
        validate_mask(set(c["mask"]), c["width"], c["height"], c["size"])
        assert c["playable_cells"] == len(c["mask"]) == len(set(c["mask"]))
        assert c["density"] == c["mine_count"] / c["playable_cells"]
    for g in games:
        validate_game(g, by_id[g["config_id"]])
    return metadata, by_id, games


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-stratum", type=int, default=20)
    ap.add_argument("--placements", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261120)
    a = ap.parse_args()
    print(json.dumps(generate(a.out, a.per_stratum, a.placements, a.seed), indent=2))


if __name__ == "__main__":
    main()
