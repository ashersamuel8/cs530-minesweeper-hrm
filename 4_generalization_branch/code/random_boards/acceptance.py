"""Independent gameplay acceptance and release sealing."""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from . import generator as gen
from .benchmark import Worker, compile_worker, wire
from .protocol import TrainingSampler, Registry, validate_release, seal_release, sha


def reference(config, game, actions=()):
    """Coordinate-based reference; does not call generator clues/reveal/neighbors."""
    w, h = config["width"], config["height"]
    mask, mines = set(config["mask"]), set(game["mines"])
    counts = [0 if i in mask else -4 for i in range(w*h)]
    for mine in mines:
        mx, my = mine % w, mine // w
        for y in range(max(0,my-1), min(h,my+2)):
            for x in range(max(0,mx-1), min(w,mx+2)):
                i = y*w+x
                if i in mask and i != mine:
                    counts[i] += 1
    for mine in mines:
        counts[mine] = -1
    opened = set()
    lost = False
    for action in (config["opening"], *actions):
        if lost or opened == mask-mines:
            break
        if action not in mask:
            raise ValueError("absent action")
        if action in mines:
            opened.add(action); lost = True
            break
        todo = [action]
        while todo:
            cell = todo.pop()
            if cell in opened:
                continue
            opened.add(cell)
            if counts[cell] == 0:
                x, y = cell % w, cell // w
                for yy in range(max(0,y-1), min(h,y+2)):
                    for xx in range(max(0,x-1), min(w,x+2)):
                        j = yy*w+xx
                        if j in mask and j not in mines and j not in opened:
                            todo.append(j)
    return counts, "".join("1" if i in opened else "0" for i in range(w*h)), (
        "mine_loss" if lost else "win" if opened == mask-mines else "active")


def compare(worker, config, game, actions=()):
    request = wire(config, game).rstrip("\n")
    if actions:
        request += "\t" + ",".join(map(str, actions))
    worker.process.stdin.write(request+"\n"); worker.process.stdin.flush()
    response = worker.read(10)
    parts = response.split("\t")
    if len(parts) != 3:
        raise ValueError(f"inspection failed: {response}")
    actual = (list(map(int, parts[0].split(","))), parts[1], parts[2])
    if actual != reference(config, game, actions):
        raise ValueError(f"Java/reference disagreement: {game['id']}")
    return response


def action_checks(worker):
    c = gen.explicit_configuration(5, 5, 2, set(range(25))-{12}, "fixture")
    g = dict(id="fixture", config_id=c["id"], mines=[1,24], solver_seed=1)
    compare(worker,c,g,[1])  # Actual mine loss, not just a stalled game.
    compare(worker,c,g,sorted(set(c["mask"])-set(g["mines"])))  # Victory.
    request = wire(c,g).rstrip("\n") + "\t12\n"
    worker.process.stdin.write(request); worker.process.stdin.flush()
    if not worker.read(10).startswith("error\t"):
        raise ValueError("absent-cell action was accepted")
    return ["mine loss", "all-safe victory", "absent-cell action rejection", "boundary/hole clues"]


def accept(release, training_samples=360):
    release = Path(release)
    if (release/"FROZEN.json").exists():
        raise FileExistsError("already frozen; acceptance cannot overwrite it")
    audit = validate_release(release)
    compile_worker()
    worker = Worker(inspect=True)
    inspected = collections.Counter()
    digest = hashlib.sha256()
    try:
        audit["action_checks"] = action_checks(worker)
        for split in ("validation", "test"):
            _, configs, games = gen.load_manifest(release/split)
            for index, game in enumerate(games):
                c = configs[game["config_id"]]
                digest.update(compare(worker,c,game).encode())
                inspected[split] += 1
                if (index+1) % 2000 == 0:
                    print(f"reference acceptance {split}: {index+1}/{len(games)}", flush=True)
    finally:
        worker.close()
    sampler = TrainingSampler(release, seed=801, require_frozen=False)
    counts = collections.Counter()
    for _ in range(training_samples):
        c,g = sampler.sample()
        if sampler.registry.contains_geometry(c):
            raise ValueError("training geometry leak")
        counts[(c["size"],c["mode"],c["method"])] += 1
        gen.validate_game(g,c)
    checkpoint = json.loads(json.dumps(sampler.state_dict()))
    expected = [sampler.sample() for _ in range(5)]
    restored = TrainingSampler(release, seed=801, require_frozen=False)
    restored.load_state_dict(checkpoint)
    if expected != [restored.sample() for _ in range(5)]:
        raise ValueError("training sampler resume differs")
    if max(counts.values())-min(counts.values()) > 1 or len(counts) != len(sampler.cells):
        raise ValueError("training cycle not balanced")
    audit.update(independent_board_checks=dict(inspected), reference_output_hash=digest.hexdigest(),
                 training_samples=training_samples, training_cells=len(counts), sampler_resume="passed",
                 worker_source_hash=sha(Path(__file__).resolve().parents[1]/"classical_benchmark/map/MaskedWorker.java"),
                 acceptance_source_hash=sha(__file__), status="passed")
    seal_release(release,audit)
    print(json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", required=True)
    a = ap.parse_args()
    accept(a.release)
