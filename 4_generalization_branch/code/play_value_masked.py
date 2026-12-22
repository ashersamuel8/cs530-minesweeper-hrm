#!/usr/bin/env python3
"""The HRM + exact solver + value network player (3_code_and_results/learned_guessing) on the generalization benchmark.

Same method and trained weights as learned_guessing.py's `value` player; nothing is retrained. The only additions are
what boards of any shape need: cells off the board have no neighbours, the HRM gets the board mask, and the value head
ignores everything off the board. On a full 30x16 rectangle all of this reduces to the original code
(test_value_masked.py checks it).

Players (all open the cells the solver's clue rules prove safe, and differ only in how they guess):
  greedy    lowest exact mine probability, random ties          (solver only)
  two_step  best chance of surviving this click and the next    (solver only)
  value     value network + one-step lookahead                  (HRM + solver + value network)

  python code/play_value_masked.py --split validation --players greedy,two_step,value --out runs/value_validation

Finished games are appended to OUT/PLAYER.jsonl, so an interrupted run continues when started again with the same
arguments. summary.json is written once every game of the split has been played by every player.
The value head was trained on 30x16 boards with 99 mines only. These players use a classical solver during play.
"""
import argparse
import collections
import json
import multiprocessing as mp
from pathlib import Path
import signal
import sys
import time

import numpy as np

import agent_code  # noqa: F401  (puts the main agent code on sys.path)
from random_boards.generator import load_manifest, neighbors
from random_boards.protocol import sha, verify_seal
from random_boards.benchmark import mask_interval, summarize

ROOT = Path(__file__).resolve().parents[1]
for LG in (ROOT / "learned_guessing", ROOT.parent / "3_code_and_results" / "learned_guessing"):
    if (LG / "exact_fast.py").is_file():
        sys.path.append(str(LG))
        break
else:
    raise ImportError("learned_guessing folder not found")
import exact_fast as E  # noqa: E402
from make_data import two_step  # noqa: E402

PLAYERS = ("greedy", "two_step", "value")


# ------------------------------------------------------------------------------------ solver side (CPU processes)
class TooSlow(Exception):
    pass


CONFIGS, GEOMETRY, LIMIT = {}, {}, 0


def start_worker(configs, limit):
    global CONFIGS, LIMIT
    CONFIGS, LIMIT = configs, limit
    signal.signal(signal.SIGALRM, too_slow)


def too_slow(*_):
    raise TooSlow


def use_board(config):
    """Point the exact solver at this board: cells off it get no neighbours and are nobody's neighbour."""
    key = config["id"]
    if key not in GEOMETRY:
        w, h, mask = config["width"], config["height"], set(config["mask"])
        nb = tuple(tuple(j for j in neighbors(i, w, h, True) if j in mask) if i in mask else () for i in range(w * h))
        GEOMETRY[key] = nb, tuple(sum(1 << j for j in v) for v in nb)
    geometry = GEOMETRY[key]
    E.geometry = lambda W, H: geometry                    # looked up by name inside exact_fast at every call
    return geometry[0]


def hidden(config, game):
    mines = bytearray(config["width"] * config["height"])
    for i in game["mines"]:
        mines[i] = 1
    return bytes(mines)


def fresh(config, mines, nb):
    """-1 = covered. Cells off the board are stored as an opened 0 without neighbours: no clue, never covered."""
    nums = [0] * len(mines)
    for i in config["mask"]:
        nums[i] = -1
    if not E.open_cell(nums, mines, config["opening"], nb):
        raise ValueError("the opening cell is a mine")
    return nums


def left(nums, mines):
    return sum(1 for v, m in zip(nums, mines) if v < 0 and not m)


def timed(f):
    """Run f(task), turning a position the exact solver cannot finish within LIMIT seconds into a 'timeout'."""
    def g(task):
        t0 = time.perf_counter()
        signal.setitimer(signal.ITIMER_REAL, LIMIT)
        try:
            out = f(task)
        except TooSlow:
            out = ("timeout", -1)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        return (*out, time.perf_counter() - t0)
    return g


def whole_game(task):
    """greedy / two_step: one complete game. (status, remaining safe cells, guesses)"""
    config, game, player = CONFIGS[task[0]["config_id"]], task[0], task[1]
    nb, w, h, m = use_board(config), config["width"], config["height"], config["mine_count"]
    mines = hidden(config, game)
    nums, rng, guesses = fresh(config, mines, nb), np.random.default_rng([game["solver_seed"], 2]), 0
    while True:
        pos = E.advance(nums, mines, w, h, m)
        if pos is None:
            return "win", 0, guesses
        guesses += 1
        if player == "greedy":
            c = E.greedy(pos, rng)
        else:
            cells = E.candidates(pos)
            c = cells[int(np.argmax(two_step(pos, cells, E.expand(pos, cells))))]
        if not E.open_cell(nums, mines, c, nb):
            return "mine_loss", left(nums, mines), guesses


def to_guess(task):
    """value: play on to the next guess. Same outputs as learned_guessing.worker_step, for a board of any shape."""
    game, nums, click = task
    config = CONFIGS[game["config_id"]]
    nb, w, h, m = use_board(config), config["width"], config["height"], config["mine_count"]
    mines = hidden(config, game)
    nums = fresh(config, mines, nb) if nums is None else np.frombuffer(nums, np.int8).tolist()
    if click is not None and not E.open_cell(nums, mines, click, nb):
        return "mine_loss", left(nums, mines)
    pos = E.advance(nums, mines, w, h, m)
    if pos is None:
        return "win", 0
    cells = E.candidates(pos)
    kids = E.expand(pos, cells)
    return "guess", dict(
        nums=np.array(nums, np.int8).tobytes(), cells=cells,
        which=np.array([k[0] for k in kids], np.int64), prob=np.array([k[2] for k in kids]),
        won=np.array([k[3].covered.bit_count() == m for k in kids]),
        child=np.stack([np.array(E.child_nums(nums, cells[a], n), np.int8) for a, n, _, _ in kids]).reshape(-1, h, w),
        pq=np.frombuffer(b"".join(E.quantise(k[3].probs) for k in kids), np.uint8).reshape(-1, h, w),
        sc=np.array([E.scalars(k[3]) for k in kids], np.float32))


def run_whole(task):
    return timed(whole_game)(task)


def run_to_guess(task):
    return timed(to_guess)(task)


# ------------------------------------------------------------------------------------ network side
def group_norm(norm, x, m):
    """nn.GroupNorm with mean and variance over the board's cells only (identical on a full rectangle)."""
    B, C, H, W = x.shape
    g = x.view(B, norm.num_groups, -1, H, W)
    mm = m[:, None]
    n = mm.sum((2, 3, 4), keepdim=True) * g.shape[2]
    mean = (g * mm).sum((2, 3, 4), keepdim=True) / n
    var = ((g - mean) ** 2 * mm).sum((2, 3, 4), keepdim=True) / n
    y = ((g - mean) / (var + norm.eps).sqrt()).view(B, C, H, W)
    return y * norm.weight[None, :, None, None] + norm.bias[None, :, None, None]


def head_forward(head, z, pl, sc, m):
    """learned_guessing.ValueHead.forward for boards marked by m (B,1,H,W): everything off the board counts as zero
    padding, as beyond the edge of a rectangle, and the pools run over the board only."""
    import torch
    import torch.nn.functional as F
    x = head.inp(torch.cat([z * m, pl], 1)) * m
    for c, n in zip(head.c, head.n):
        x = (x + c(F.gelu(group_norm(n, x, m)) * m)) * m
    und = pl[:, 3:] * (1 - pl[:, 1:2]) * (1 - pl[:, 2:3])
    mean = (x * und).sum((2, 3)) / und.sum((2, 3)).clamp(min=1)
    mx = (x - 1e4 * (1 - und)).amax((2, 3)).clamp(min=-50)
    return head.out(torch.cat([mean, mx, x.sum((2, 3)) / m.sum((2, 3)), sc], 1)).squeeze(1)


class Network:
    def __init__(self, ckpt, heads, device, cells):
        import torch
        import minesweeper_rm as rm
        from learned_guessing import ValueHead
        self.torch, self.rm, self.device, self.cells = torch, rm, device, cells
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.S, self.amp = ck["S"], device.startswith("cuda")
        self.net = rm.build(ck["cfg"])
        self.net.load_state_dict({k: v.float() for k, v in ck[ck.get("use", "ema")].items()})
        self.head = ValueHead(ck["cfg"]["d"])
        self.head.load_state_dict(torch.load(heads, map_location="cpu", weights_only=True)["value"])
        self.net, self.head = (n.to(device).eval().requires_grad_(False) for n in (self.net, self.head))

    def value(self, boards):
        """boards: list of (nums HxW, pq HxW, ten numbers, mine count, mask HxW) -> P(win) of each."""
        torch, dev = self.torch, self.device
        H, W = (max(b[0].shape[k] for b in boards) for k in (0, 1))
        nums, pq, mask = np.zeros((3, len(boards), H, W), np.int16)
        for i, (n, q, _, _, m) in enumerate(boards):
            h, w = n.shape
            nums[i, :h, :w], pq[i, :h, :w], mask[i, :h, :w] = n, q, m
        nums, pq, mask = (torch.from_numpy(v).to(dev) for v in (nums, pq, mask))
        on = mask.bool()
        cov = ((nums < 0) & on)
        x = self.rm.encode(on & ~cov, nums.clamp(min=0).long(), torch.tensor([b[3] for b in boards], device=dev), on)
        st = self.net.init_state(len(boards), H, W, on[:, None])
        with torch.inference_mode(), self.rm.autocast(self.amp):
            for _ in range(self.S):
                st, _ = self.net.segment(st, x)
        c, q = cov[:, None].float(), pq[:, None].float()
        pl = torch.cat([((q - 1) / 253).clamp(0, 1) * c, (q == 0) * c, (q == 255) * c, c], 1)
        with torch.inference_mode():
            v = head_forward(self.head, st[0].float(), pl, torch.from_numpy(np.stack([b[2] for b in boards])).to(dev),
                             on[:, None].float())
        return torch.sigmoid(v).double().cpu().numpy()

    def choose(self, guesses):
        """guesses: [(config, output of to_guess)]. Q(cell) = sum_n P(safe and shows n) V(child); V = 1 if won."""
        flat = []
        for g, (c, s) in enumerate(guesses):
            mask = np.zeros(c["width"] * c["height"], bool)
            mask[c["mask"]] = True
            mask = mask.reshape(c["height"], c["width"])
            flat += [(s["child"][k], s["pq"][k], s["sc"][k], c["mine_count"], mask) for k in range(len(s["child"]))]
        order = sorted(range(len(flat)), key=lambda i: flat[i][0].shape)       # similar shapes share a batch
        v, batch, H, W = np.zeros(len(flat)), [], 0, 0
        for i in order + [None]:
            h, w = flat[i][0].shape if i is not None else (0, 0)
            if batch and (i is None or (len(batch) + 1) * max(H, h) * max(W, w) > self.cells):
                v[batch] = self.value([flat[j] for j in batch])
                batch, H, W = [], 0, 0
            if i is not None:
                batch, H, W = batch + [i], max(H, h), max(W, w)
        picks, at = [], 0
        for _, s in guesses:
            n = len(s["which"])
            q = np.bincount(s["which"], s["prob"] * np.where(s["won"], 1.0, v[at:at + n]), len(s["cells"]))
            at += n
            picks.append(s["cells"][int(q.argmax())])
        return picks


# ------------------------------------------------------------------------------------ playing
def row(game, status, remaining, guesses, seconds):
    return dict(id=game["id"], config_id=game["config_id"], status=status, remaining_safe=remaining, guesses=guesses,
                wall_seconds=seconds)


def play_classical(pool, games, player):
    tasks = [(g, player) for g in games]
    for g, out in zip(games, pool.imap(run_whole, tasks, chunksize=2)):
        status, remaining, *guesses, seconds = out
        yield row(g, status, remaining, guesses[0] if guesses else -1, seconds)


def play_value(pool, network, configs, games, live):
    """Keeps `live` games going; every round advances each to its next guess and evaluates all guesses together."""
    waiting, active = iter(games), []
    while True:
        while len(active) < live and (g := next(waiting, None)) is not None:
            active.append([g, None, None, 0, 0.0])                             # game, nums, click, guesses, seconds
        if not active:
            return
        steps = pool.map(run_to_guess, [a[:3] for a in active], chunksize=1)
        todo, keep = [], []
        for a, (status, info, seconds) in zip(active, steps):
            a[4] += seconds
            if status == "guess":
                todo.append((configs[a[0]["config_id"]], info))
                keep.append(a)
            else:
                yield row(a[0], status, info, a[3], a[4])
        for a, (_, info), click in zip(keep, todo, network.choose(todo) if todo else []):
            a[1], a[2], a[3] = info["nums"], click, a[3] + 1
        active = keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default=str(ROOT / "results/08_generalization_v1"))
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--players", default="greedy,two_step,value")
    ap.add_argument("--ckpt", default=str(LG.parent / "checkpoints" / "hrm_medium_onpolicy_5.7M_4090_7.3h.pt"))
    ap.add_argument("--heads", default=str(LG / "results" / "heads.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=0, help="validation only: an evenly spaced subset (0 = all)")
    ap.add_argument("--workers", type=int, default=4, help="CPU processes for the exact solver")
    ap.add_argument("--live", type=int, default=128, help="games played at the same time by the value player")
    ap.add_argument("--cells", type=int, default=250_000, help="board cells per network batch (lower it if out of memory)")
    ap.add_argument("--limit", type=float, default=60, help="solver seconds per step before a game counts as a timeout")
    ap.add_argument("--device")
    a = ap.parse_args()
    players = a.players.split(",")
    if not set(players) <= set(PLAYERS):
        ap.error(f"players: {', '.join(PLAYERS)}")
    if a.split == "test" and a.games:
        ap.error("the test split is played in full")
    verify_seal(a.release)
    _, configs, games = load_manifest(Path(a.release) / a.split)
    if a.games:
        games = [games[int(i)] for i in np.linspace(0, len(games) - 1, a.games).round()]
    network = None
    settings = dict(split=a.split, games=len(games), limit=a.limit,
                    release_hash=sha(Path(a.release) / "release.json"), code_hash=sha(__file__),
                    solver_hash=sha(LG / "exact_fast.py"))
    if "value" in players:
        import torch
        a.device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        settings.update(checkpoint_hash=sha(a.ckpt), heads_hash=sha(a.heads), device=a.device)
        network = Network(a.ckpt, a.heads, a.device, a.cells)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run.json"
    if path.exists():
        before = json.loads(path.read_text())
        changed = [k for k, v in settings.items() if k in before and before[k] != v]
        if changed:
            raise SystemExit(f"{out} was started with different settings: {', '.join(changed)}")
        settings = {**before, **settings}
    path.write_text(json.dumps(settings, indent=2) + "\n")

    with mp.get_context("spawn").Pool(a.workers, start_worker, (configs, a.limit)) as pool:
        for player in players:
            file = out / f"{player}.jsonl"
            text = file.read_text() if file.exists() else ""
            lines = text[:text.rfind("\n") + 1]                                # drop a line cut off by an interruption
            if lines != text:
                file.write_text(lines)
            done = {json.loads(line)["id"] for line in lines.splitlines()}
            rest = sorted((g for g in games if g["id"] not in done),           # similar sizes together: less padding
                          key=lambda g: (configs[g["config_id"]]["height"], configs[g["config_id"]]["width"], g["id"]))
            t0, n = time.time(), 0
            stream = (play_value(pool, network, configs, rest, a.live) if player == "value"
                      else play_classical(pool, rest, player))
            with file.open("a") as f:
                for r in stream:
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    n += 1
                    if n % 200 == 0:
                        print(f"{player}: {len(done) + n}/{len(games)} games, {time.time() - t0:.0f}s", flush=True)

    result = dict(settings, uses_classical_solver=True, protocol_conforming=False,
                  note="timeouts count as games not won", players={})
    want = {g["id"] for g in games}
    for player in PLAYERS:
        file = out / f"{player}.jsonl"
        rows = [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []
        if {r["id"] for r in rows} != want or len(rows) != len(want):
            continue
        groups = collections.defaultdict(list)
        for r in rows:
            groups[configs[r["config_id"]]["suite"]].append(r)
        full = lambda v: dict(summarize(v), mask_bootstrap_ci95=mask_interval(v, configs))
        result["players"][player] = dict(overall=full(rows), suites={k: full(v) for k, v in groups.items()})
        s = result["players"][player]["overall"]
        print(f"{player}: {100 * s['win_rate']:.1f}% of {s['games']} games  {s['outcomes']}", flush=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
