"""Frozen generalization protocol and leakage-safe dynamic training sampler.

Run with PYTHONPATH=code python -m random_boards.protocol --help.
No neural code or model selection is performed by this module.
"""
import argparse
import collections
import hashlib
import json
import math
import random
from functools import lru_cache
from pathlib import Path

from . import generator as gen

VERSION = "generalization-v1"
INTERIOR_DIMS = (17, 23, 31)
KNOWN_METHODS = ("rectangle", "growth", "structured")
REGIMES = ("familiar", "interior", "extrapolation")
MAX_ATTEMPTS = 5000
PLACEMENTS = 20


def size_regime(w, h):
    if not (5 <= w <= 50 and 5 <= h <= 50):
        return None
    interior = w in INTERIOR_DIMS or h in INTERIOR_DIMS
    if max(w, h) > 40:
        return None if interior else "extrapolation"
    return "interior" if interior else "familiar"


def density_regime(m, n):
    if not 5*n <= 100*m <= 30*n:
        return None
    if 19*n <= 100*m < 21*n:
        return "interior"
    return "extrapolation" if 100*m >= 27*n else "familiar"


def suite_name(size, density, shape):
    return f"size-{size}__density-{density}__shape-{shape}"


def suite_definitions():
    suites = []
    for size in REGIMES:
        for density in REGIMES:
            for shape in ("familiar", "carving"):
                shifts = (size != "familiar") + (density != "familiar") + (shape != "familiar")
                suites.append(dict(id=suite_name(size, density, shape), size_regime=size,
                                   density_regime=density, shape_regime=shape,
                                   masks=120 if shifts <= 1 else 40))
    return suites


@lru_cache(None)
def allowed_counts(n, mode, regime):
    return tuple(m for m in gen.mine_counts(n, mode) if density_regime(m, n) == regime)


@lru_cache(None)
def dimensions(size, method, regime):
    lo, hi = gen.SIZES[size]
    return tuple((w, h) for w in range(5, 51) for h in range(5, 51)
                 if size_regime(w, h) == regime
                 and max(lo, math.ceil(.3*w*h)) <= min(hi, w*h)
                 and (method != "rectangle" or lo <= w*h <= hi))


def canonical(width, height, mask, mines=None):
    """D4 canonical signature, including swapped dimensions under rotation.

    Geometry ignores the opening (a deliberately conservative exclusion).
    Placement keys include geometry and mines and are used for rectangles.
    """
    variants = []
    for swap in (False, True):
        w, h = (height, width) if swap else (width, height)
        for flip_x in (False, True):
            for flip_y in (False, True):
                def transform(indices):
                    result = []
                    for i in indices:
                        x, y = i % width, i // width
                        if swap:
                            x, y = y, x
                        if flip_x:
                            x = w-1-x
                        if flip_y:
                            y = h-1-y
                        result.append(y*w+x)
                    return tuple(sorted(result))
                item = (w, h, transform(mask))
                if mines is not None:
                    item += (transform(mines),)
                variants.append(item)
    return hashlib.sha256(repr(min(variants)).encode()).hexdigest()


def geometry_key(config):
    return canonical(config["width"], config["height"], config["mask"])


def rectangle(config):
    return len(config["mask"]) == config["width"] * config["height"]


def board_key(config, game):
    return canonical(config["width"], config["height"], config["mask"], game["mines"])


def feasible_cells(suite):
    """Prove exclusions using disjoint density intervals / empty dimension sets.

    For the remaining cells, existence is certified by actual accepted masks.
    Failed generation is never reclassified as infeasibility.
    """
    methods = KNOWN_METHODS if suite["shape_regime"] == "familiar" else ("carving",)
    cells, exclusions = [], []
    for size in gen.SIZES:
        for mode in gen.MODES:
            for method in methods:
                reason = None
                if not dimensions(size, method, suite["size_regime"]):
                    reason = "No bounding dimensions satisfy regime, area and occupancy bounds"
                elif not any(allowed_counts(n, mode, suite["density_regime"])
                             for n in range(gen.SIZES[size][0], gen.SIZES[size][1]+1)):
                    reason = "No integer mine count in the size range satisfies both density intervals"
                if reason:
                    exclusions.append(dict(size=size, mode=mode, method=method, reason=reason))
                else:
                    cells.append((size, mode, method))
    if not cells:
        raise ValueError(f"no feasible cells for {suite['id']}")
    return cells, exclusions


def quota_plan(suite, seed):
    cells, exclusions = feasible_cells(suite)
    rng = random.Random(seed)
    rng.shuffle(cells)
    base, remainder = divmod(suite["masks"], len(cells))
    return [(cell, base + (i < remainder)) for i, cell in enumerate(cells)], exclusions


class Registry:
    def __init__(self, geometry=(), boards=()):
        self.geometry = set(geometry)
        self.boards = set(boards)

    def contains_geometry(self, config):
        return not rectangle(config) and geometry_key(config) in self.geometry

    def add(self, configs, games):
        by_id = {c["id"]: c for c in configs}
        self.geometry.update(geometry_key(c) for c in configs if not rectangle(c))
        self.boards.update(board_key(by_id[g["config_id"]], g) for g in games
                           if rectangle(by_id[g["config_id"]]))

    def serialize(self):
        return dict(version=VERSION, geometry=sorted(self.geometry), rectangle_boards=sorted(self.boards))

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).read_text())
        if data["version"] != VERSION:
            raise ValueError("registry version mismatch")
        return cls(data["geometry"], data["rectangle_boards"])


def sample_config(rng, suite, cell, registry, cid):
    size, mode, method = cell
    rejected = collections.Counter()
    for attempt in range(MAX_ATTEMPTS):
        shape_seed = rng.getrandbits(63)
        mask, w, h, subtype = gen.make_mask(random.Random(shape_seed), size, method,
                                            dimensions(size, method, suite["size_regime"]))
        try:
            gen.validate_mask(mask, w, h, size)
        except AssertionError:
            rejected["geometry"] += 1
            continue
        if size_regime(w, h) != suite["size_regime"]:
            rejected["cropped_dimension_regime"] += 1
            continue
        counts = allowed_counts(len(mask), mode, suite["density_regime"])
        if not counts:
            rejected["integer_density"] += 1
            continue
        count = rng.choice(counts)
        c = gen.explicit_configuration(w, h, count, mask, cid)
        c.update(method=method, subtype=subtype, suite=suite["id"],
                 shape_seed=shape_seed, placement_seed=rng.getrandbits(63),
                 size_regime=suite["size_regime"], density_regime=suite["density_regime"],
                 shape_regime=suite["shape_regime"])
        c["geometry_key"] = geometry_key(c)
        if registry.contains_geometry(c):
            rejected["geometry_leak_or_duplicate"] += 1
            continue
        return c, dict(rejected)
    raise RuntimeError(f"Feasible category generation exhausted {MAX_ATTEMPTS} attempts: "
                       f"{suite['id']} {cell}: {dict(rejected)}")


def place_games(config, count, registry):
    rng = random.Random(config["placement_seed"])
    candidates = sorted(set(config["mask"]) - {config["opening"]})
    games = []
    for repeat in range(count):
        for _ in range(MAX_ATTEMPTS):
            seed = rng.getrandbits(63)
            g = dict(id=f'{config["id"]}_{repeat:03d}', config_id=config["id"],
                     board_seed=seed, solver_seed=rng.getrandbits(63),
                     mines=sorted(random.Random(seed).sample(candidates, config["mine_count"])))
            # Keep the rectangle geometry exception from leaking actual boards.
            if rectangle(config) and board_key(config, g) in registry.boards:
                continue
            gen.validate_game(g, config)
            games.append(g)
            break
        else:
            raise RuntimeError(f"No fresh rectangle placement found: {config['id']}")
    return games


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_split(out, split, configs, games, plans, seed, source_hashes):
    out.mkdir(parents=True, exist_ok=False)
    for name, records in (("configs.jsonl", configs), ("games.jsonl", games)):
        (out/name).write_text("".join(json.dumps(x, separators=(",", ":"))+"\n" for x in records))
    meta = dict(version=VERSION, split=split, seed=seed, configs=len(configs), games=len(games),
                placements=PLACEMENTS, rectangle_geometry_exception=True, plans=plans,
                source_hashes=source_hashes,
                hashes={n: sha(out/n) for n in ("configs.jsonl", "games.jsonl")})
    (out/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n")
    gen.write_preview(out, configs)


def build_release(out, development, seed=20261121):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"release path exists: {out}; use a new version/path")
    _, dev_configs, dev_games = gen.load_manifest(development)
    registry = Registry()
    registry.add(list(dev_configs.values()), dev_games)
    initial_registry = registry.serialize()
    source_hashes = {name: sha(Path(__file__).with_name(name)) for name in ("generator.py", "protocol.py")}
    out.mkdir(parents=True)
    # Capture exact source, not just a hash pointing to mutable working files.
    (out/"sources").mkdir()
    for name in source_hashes:
        (out/"sources"/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    rng = random.Random(seed)
    release = dict(version=VERSION, seed=seed, placements=PLACEMENTS, source_hashes=source_hashes,
                   development=str(Path(development).resolve()), development_hashes={
                       name: sha(Path(development)/name) for name in ("configs.jsonl", "games.jsonl")},
                   rules=dict(interior_dimensions=INTERIOR_DIMS, train_dimensions="5..40 except 17,23,31",
                              train_density="[5%,19%) union [21%,27%)", interior_density="[19%,21%)",
                              extrapolation_density="[27%,30%]", known_methods=KNOWN_METHODS,
                              max_generation_attempts=MAX_ATTEMPTS), split_hashes={})
    (out/"development_registry.json").write_text(json.dumps(initial_registry)+"\n")
    for split in ("validation", "test"):
        suites = suite_definitions() if split == "test" else [dict(
            id="validation", size_regime="familiar", density_regime="familiar", shape_regime="familiar", masks=120)]
        configs, games, plans = [], [], []
        for suite in suites:
            qseed = rng.getrandbits(63)
            plan, exclusions = quota_plan(suite, qseed)
            entries = []
            for cell, amount in plan:
                for _ in range(amount):
                    cid = f'{split}_{suite["id"]}_{len(configs):04d}'
                    c, rejected = sample_config(rng, suite, cell, registry, cid)
                    gs = place_games(c, PLACEMENTS, registry)
                    configs.append(c); games.extend(gs)
                    registry.add([c], gs)
                    entries.append(dict(config_id=cid, rejected=rejected))
            plans.append(dict(suite=suite, quota_seed=qseed,
                              quotas=[dict(size=c[0], mode=c[1], method=c[2], masks=n) for c,n in plan],
                              infeasible_categories=exclusions, generation=entries))
            print(f'{split}: {suite["id"]}: {suite["masks"]} masks', flush=True)
        write_split(out/split, split, configs, games, plans, seed, source_hashes)
        release["split_hashes"][split] = sha(out/split/"manifest.json")
    (out/"training_exclusions.json").write_text(json.dumps(registry.serialize())+"\n")
    release["registry_hashes"] = {n: sha(out/n) for n in ("development_registry.json", "training_exclusions.json")}
    (out/"release.json").write_text(json.dumps(release, indent=2)+"\n")
    return release


def check_config(c, suite):
    if (size_regime(c["width"], c["height"]) != suite["size_regime"] or
        density_regime(c["mine_count"], len(c["mask"])) != suite["density_regime"] or
        c["method"] not in (KNOWN_METHODS if suite["shape_regime"] == "familiar" else ("carving",))):
        raise ValueError(f"suite membership violation: {c['id']}")
    if c["geometry_key"] != geometry_key(c):
        raise ValueError("incorrect geometry signature")


def validate_release(out):
    out = Path(out)
    release = json.loads((out/"release.json").read_text())
    if release["version"] != VERSION:
        raise ValueError("protocol version mismatch")
    for name, digest in release["registry_hashes"].items():
        if sha(out/name) != digest:
            raise ValueError(f"registry hash mismatch: {name}")
    for name, digest in release["source_hashes"].items():
        if sha(out/"sources"/name) != digest:
            raise ValueError(f"source hash mismatch: {name}")
    seen = Registry.from_file(out/"development_registry.json")
    audit = dict(version=VERSION, checks=[], splits={})
    for split in ("validation", "test"):
        if sha(out/split/"manifest.json") != release["split_hashes"][split]:
            raise ValueError("split manifest hash mismatch")
        meta, configs, games = gen.load_manifest(out/split)
        expected_suites = suite_definitions() if split == "test" else [dict(
            id="validation", size_regime="familiar", density_regime="familiar", shape_regime="familiar", masks=120)]
        if meta["split"] != split or [p["suite"] for p in meta["plans"]] != expected_suites:
            raise ValueError("suite definitions differ from protocol")
        if len(configs) != (120 if split == "validation" else 1200) or len(games) != PLACEMENTS*len(configs):
            raise ValueError("wrong split counts")
        occurrences = collections.Counter(g["config_id"] for g in games)
        if set(occurrences.values()) != {PLACEMENTS}:
            raise ValueError("wrong placements per config")
        grouped = collections.defaultdict(list)
        for g in games:
            grouped[g["config_id"]].append(g)
        by_suite = collections.Counter()
        for plan in meta["plans"]:
            suite = plan["suite"]
            expected, exclusions = quota_plan(suite, plan["quota_seed"])
            if plan["infeasible_categories"] != exclusions:
                raise ValueError("incorrect infeasibility declarations")
            actual = collections.Counter()
            for c in configs.values():
                if c["suite"] != suite["id"]:
                    continue
                check_config(c, suite)
                mask, w, h, subtype = gen.make_mask(random.Random(c["shape_seed"]), c["size"], c["method"],
                    dimensions(c["size"], c["method"], suite["size_regime"]))
                if (w, h, sorted(mask), subtype) != (c["width"], c["height"], c["mask"], c["subtype"]):
                    raise ValueError("shape seed replay failure")
                actual[(c["size"], c["mode"], c["method"])] += 1
                by_suite[suite["id"]] += 1
                if seen.contains_geometry(c):
                    raise ValueError(f"irregular geometry leak: {c['id']}")
                candidates = sorted(set(c["mask"]) - {c["opening"]})
                for g in grouped[c["id"]]:
                    if g["mines"] != sorted(random.Random(g["board_seed"]).sample(candidates, c["mine_count"])):
                        raise ValueError("placement seed replay failure")
                    if rectangle(c) and board_key(c,g) in seen.boards:
                        raise ValueError("rectangle placement leak")
                # Grouped placements may repeat within a mask, as agreed.
                seen.add([c], grouped[c["id"]])
            if actual != collections.Counter({cell:n for cell,n in expected if n}):
                raise ValueError(f"quota mismatch in {suite['id']}")
        if sum(by_suite.values()) != len(configs):
            raise ValueError("unassigned configurations")
        audit["splits"][split] = dict(configs=len(configs), games=len(games), suites=dict(by_suite))
    if seen.serialize() != Registry.from_file(out/"training_exclusions.json").serialize():
        raise ValueError("training registry is not the complete union")
    audit["checks"] = ["file/source hashes", "geometry and openings", "suite boundaries", "exact quotas",
                       "infeasibility declarations", "D4 geometry leakage", "rectangle placement leakage",
                       "shape and placement seed replay", "complete training exclusions"]
    audit["status"] = "passed"
    return audit


class TrainingSampler:
    """Balanced shuffled-stratum cycles, deterministic and resumable.

    Construction checks the release's acceptance seal. sample() returns
    (configuration, game). It is independent of PyTorch and does not yet alter
    the legacy rectangular training loop.
    """
    def __init__(self, release, seed=0, require_frozen=True):
        self.release = Path(release)
        if require_frozen:
            verify_seal(self.release)
        self.registry = Registry.from_file(self.release/"training_exclusions.json")
        self.rng = random.Random(seed)
        self.seed = seed
        self.index = 0
        self.pending = []
        self.suite = dict(id="training", size_regime="familiar", density_regime="familiar", shape_regime="familiar")
        self.cells, _ = feasible_cells(self.suite)

    def sample(self):
        if not self.pending:
            self.pending = list(self.cells)
            self.rng.shuffle(self.pending)
        cell = self.pending.pop()
        c, _ = sample_config(self.rng, self.suite, cell, self.registry, f"train_{self.seed}_{self.index:09d}")
        g = place_games(c, 1, self.registry)[0]
        self.index += 1
        return c, g

    def state_dict(self):
        return dict(seed=self.seed, index=self.index, pending=self.pending, rng=self.rng.getstate(),
                    release_hash=sha(self.release/"release.json"))

    def load_state_dict(self, state):
        if state["release_hash"] != sha(self.release/"release.json") or state["seed"] != self.seed:
            raise ValueError("sampler checkpoint/release mismatch")
        def tuples(x):
            return tuple(map(tuples, x)) if isinstance(x, (list, tuple)) else x
        self.rng.setstate(tuples(state["rng"]))
        self.index = state["index"]
        self.pending = [tuple(c) for c in state["pending"]]


def seal_release(out, acceptance):
    out = Path(out)
    if (out/"FROZEN.json").exists():
        raise FileExistsError("release already frozen")
    (out/"acceptance.json").write_text(json.dumps(acceptance, indent=2)+"\n")
    names = ("release.json", "acceptance.json", "development_registry.json", "training_exclusions.json",
             "validation/manifest.json", "validation/configs.jsonl", "validation/games.jsonl",
             "test/manifest.json", "test/configs.jsonl", "test/games.jsonl")
    seal = dict(version=VERSION, status="frozen", hashes={n:sha(out/n) for n in names})
    (out/"FROZEN.json").write_text(json.dumps(seal, indent=2)+"\n")


def verify_seal(out):
    out = Path(out)
    seal = json.loads((out/"FROZEN.json").read_text())
    if seal["version"] != VERSION or seal["status"] != "frozen":
        raise ValueError("not an accepted release")
    for name, digest in seal["hashes"].items():
        if sha(out/name) != digest:
            raise ValueError(f"frozen artifact changed: {name}")
    return seal


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True); b.add_argument("--development", required=True)
    b.add_argument("--seed", type=int, default=20261121)
    v = sub.add_parser("validate"); v.add_argument("--release", required=True)
    s = sub.add_parser("sample"); s.add_argument("--release", required=True)
    s.add_argument("--seed", type=int, default=0); s.add_argument("--count", type=int, default=36)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.command == "build":
        build_release(a.out, a.development, a.seed)
    elif a.command == "validate":
        print(json.dumps(validate_release(a.release), indent=2))
    else:
        sampler = TrainingSampler(a.release, a.seed)
        path = Path(a.out)
        with path.open("x") as f:
            for _ in range(a.count):
                c,g = sampler.sample()
                f.write(json.dumps(dict(config=c, game=g))+"\n")


if __name__ == "__main__":
    main()
