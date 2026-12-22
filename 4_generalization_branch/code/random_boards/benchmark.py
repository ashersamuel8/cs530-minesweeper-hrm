"""Replay manifest through the adapted Studholme CSP with process-level deadlines."""
import argparse
import collections
import hashlib
import json
import math
import random
import selectors
import statistics
import subprocess
import time
from pathlib import Path

from .generator import load_manifest

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "code/classical_benchmark/build_masked"
JAR = ROOT / "third_party/PGMS-CSPStrategy/pgms-csp.jar"


def compile_worker():
    if not JAR.exists():
        subprocess.run(["tar", "-xzf", str(ROOT / "third_party/PGMS-CSPStrategy.tar.gz"),
                        "-C", str(ROOT / "third_party")], check=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    sources = [ROOT / "code/classical_benchmark/masked_src/csp/BoardPosition.java",
               ROOT / "code/classical_benchmark/masked_src/csp/GuessLookahead.java",
               ROOT / "code/classical_benchmark/masked_src/csp/CSPStrategy.java",
               ROOT / "code/classical_benchmark/masked_src/csp/SolutionSet.java",
               ROOT / "code/classical_benchmark/map/MaskedWorker.java"]
    subprocess.run(["javac", "-cp", str(JAR), "-d", str(BUILD), *map(str, sources)], check=True,
                   capture_output=True, text=True)


def wire(config, game):
    n = config["width"] * config["height"]
    mask, mines = set(config["mask"]), set(game["mines"])
    return "\t".join((str(config["width"]), str(config["height"]), str(config["opening"]),
                      str(game["solver_seed"]), "".join("1" if i in mask else "0" for i in range(n)),
                      "".join("1" if i in mines else "0" for i in range(n)))) + "\n"


class Worker:
    def __init__(self, inspect=False, lookahead=False, audit=False, frontier=False):
        mode = ["inspect"] if inspect else ["audit"] if audit else (
            ["frontier"] if frontier else ["lookahead"] if lookahead else []
        )
        self.process = subprocess.Popen(["java", "-Xmx512m", "-cp", f"{BUILD}:{JAR}",
                                        "map.MaskedWorker", *mode],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                       text=True, bufsize=1)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        if self.read(15) != "READY":
            self.close()
            raise RuntimeError("Java worker did not initialize")

    def read(self, timeout):
        if not self.selector.select(timeout):
            raise TimeoutError("CSP game deadline exceeded")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Java worker exited")
        return line.strip()

    def request(self, config, game, timeout):
        self.process.stdin.write(wire(config, game))
        self.process.stdin.flush()
        return self.read(timeout)

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.selector.close()
        self.process.stdin.close()
        self.process.stdout.close()


def wilson(k, n):
    if not n:
        return [0, 0]
    z = 1.96
    p = k / n
    center = (p + z*z/(2*n))/(1+z*z/n)
    margin = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return [max(0, center-margin), min(1, center+margin)]


def summarize(rows):
    counts = collections.Counter(r["status"] for r in rows)
    n = len(rows)
    times = sorted(r["wall_seconds"] for r in rows)
    # Timeout wall times are censored observations, not true solve times.
    return dict(games=n, outcomes=dict(counts), win_rate=counts["win"]/n,
                win_ci95=wilson(counts["win"], n),
                completion_rate=(counts["win"]+counts["mine_loss"])/n,
                wall_seconds=dict(mean=statistics.mean(times), median=statistics.median(times),
                                  p95=times[min(n-1, math.ceil(.95*n)-1)],
                                  p99=times[min(n-1, math.ceil(.99*n)-1)], maximum=max(times)))


def mask_interval(rows, configs, repeats=1000):
    """Percentile bootstrap, resampling masks within suites, retaining placements."""
    masks = collections.defaultdict(list)
    for r in rows:
        masks[r["config_id"]].append(r["status"] == "win")
    suites = collections.defaultdict(list)
    for cid, values in masks.items():
        suites[configs[cid].get("suite", "development")].append((sum(values),len(values)))
    if any(len(values) < 2 for values in suites.values()):
        return None
    rng = random.Random(20261120)
    samples = []
    for _ in range(repeats):
        wins = games = 0
        for values in suites.values():
            for _ in range(len(values)):
                w,n = rng.choice(values); wins += w; games += n
        samples.append(wins/games)
    samples.sort()
    return [samples[int(.025*repeats)],samples[min(repeats-1,int(.975*repeats))]]


def report(out, rows, configs, metadata, final=True):
    groups = {}
    for key in ("size", "mode", "method"):
        groups[key] = {value: summarize([r for r in rows if configs[r["config_id"]][key] == value])
                       for value in sorted({configs[r["config_id"]][key] for r in rows})}
    groups["size_mode_method"] = {}
    for r in rows:
        c = configs[r["config_id"]]
        key = "/".join(c[k] for k in ("size", "mode", "method"))
        groups["size_mode_method"].setdefault(key, []).append(r)
    groups["size_mode_method"] = {k: summarize(v) for k, v in groups["size_mode_method"].items()}
    suite_rows = collections.defaultdict(list)
    for r in rows:
        suite_rows[configs[r["config_id"]].get("suite", "development")].append(r)
    groups["suite"] = {k:summarize(v) for k,v in suite_rows.items()}
    overall_summary = summarize(rows)
    if final:
        overall_summary["mask_bootstrap_ci95"] = mask_interval(rows,configs)
        for k,values in suite_rows.items():
            groups["suite"][k]["mask_bootstrap_ci95"] = mask_interval(values,configs)
    result = dict(metadata=metadata, overall=overall_summary, groups=groups,
                  uncertainty="Wilson intervals treat games as independent; placements sharing a mask are clustered. "
                              "Use mask_bootstrap_ci95 for mask-clustered uncertainty: 1,000 resamples of "
                              "masks within suites, retaining all placements. Neither interval establishes "
                              "generalization beyond the sampled distributions.",
                  timing="Wall times include board initialization and protocol overhead; timeouts are censored.")
    Path(out, "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    overall = result["overall"]
    lines = ["# Masked CSP benchmark", "", f"Games: {len(rows)}", "",
             f'Wins: {overall["outcomes"].get("win",0)}; win rate: {overall["win_rate"]:.2%}; '
             f'completion rate: {overall["completion_rate"]:.2%}.', "",
             f'Outcomes: {json.dumps(overall["outcomes"], sort_keys=True)}', "",
             f'Mean wall time: {overall["wall_seconds"]["mean"]*1000:.3f} ms/game; '
             f'p99: {overall["wall_seconds"]["p99"]*1000:.3f} ms; '
             f'maximum: {overall["wall_seconds"]["maximum"]*1000:.3f} ms.', ""]
    if final and overall.get("mask_bootstrap_ci95"):
        lo,hi = overall["mask_bootstrap_ci95"]
        lines.extend([f"Mask-clustered 95% bootstrap interval: {lo:.2%}–{hi:.2%}.", ""])
    lines.extend(["## By suite", "", "| Suite | Games | Win rate | Mask bootstrap 95% CI |",
                  "|---|---:|---:|---|"])
    for k,s in groups["suite"].items():
        ci = s.get("mask_bootstrap_ci95")
        text = f"{ci[0]:.2%}–{ci[1]:.2%}" if ci else "not estimated"
        lines.append(f'| {k} | {s["games"]} | {s["win_rate"]:.2%} | {text} |')
    lines.append("")
    for dimension in ("mode", "size", "method"):
        lines.extend([f"## By {dimension}", "", "| Group | Games | Win rate |", "|---|---:|---:|"])
        for value, s in groups[dimension].items():
            lines.append(f'| {value} | {s["games"]} | {s["win_rate"]:.2%} |')
        lines.append("")
    lines.extend(["## Full strata", "",
             "| Size / density / method | Games | Win rate | Completed | Timeouts | Errors |",
             "|---|---:|---:|---:|---:|---:|"])
    for k, s in groups["size_mode_method"].items():
        lines.append(f'| {k} | {s["games"]} | {s["win_rate"]:.1%} | {s["completion_rate"]:.1%} | '
                     f'{s["outcomes"].get("timeout",0)} | {s["outcomes"].get("error",0)} |')
    lines.extend(["", result["uncertainty"], "", result["timing"], "",
                  "Shape-method averages also reflect within-bin size/density variation; they are not "
                  "controlled causal comparisons of geometry alone.", ""])
    Path(out, "report.md").write_text("\n".join(lines))


def run(manifest, out, smoke=False, timeout=10):
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    compile_worker()
    meta, configs, games = load_manifest(manifest)
    if meta.get("version") == "generalization-v1":
        from .protocol import verify_seal
        verify_seal(Path(manifest).parent)
    if smoke:
        # One representative mask per stratum, two independent placements each.
        first = {}
        selected = []
        for g in games:
            c = configs[g["config_id"]]
            key = (c.get("suite", "development"), c["size"], c["mode"], c["method"])
            first.setdefault(key, c["id"])
            if c["id"] == first[key] and sum(x["config_id"] == c["id"] for x in selected) < 2:
                selected.append(g)
        games = selected
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(manifest=str(Path(manifest).resolve()), manifest_hashes=meta["hashes"],
                    mode="smoke" if smoke else "full", timeout_seconds=timeout, expected_games=len(games),
                    solver="Studholme CSP with missing-cell BoardPosition adaptation",
                    source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (ROOT / "code/classical_benchmark/masked_src/csp/BoardPosition.java",
                                             ROOT / "code/classical_benchmark/map/MaskedWorker.java", JAR)})
    metadata_path = out / "run.json"
    if metadata_path.exists():
        if json.loads(metadata_path.read_text()) != metadata:
            raise ValueError("incompatible existing run; choose a new output directory")
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    result_path = out / "games.jsonl"
    rows = [json.loads(line) for line in result_path.read_text().splitlines()] if result_path.exists() else []
    done = {r["id"] for r in rows}
    assert len(done) == len(rows) and done <= {g["id"] for g in games}
    worker = None
    started = time.monotonic()
    try:
        with result_path.open("a", buffering=1) as f:
            for g in games:
                if g["id"] in done:
                    continue
                if worker is None:
                    worker = Worker()
                t0 = time.monotonic()
                try:
                    answer = worker.request(configs[g["config_id"]], g, timeout).split("\t")
                    row = dict(status=answer[0], solver_seconds=float(answer[1]), probes=int(answer[2]),
                               invalid_actions=int(answer[3]), remaining_safe=int(answer[4]))
                    if len(answer) > 5:
                        row["error"] = answer[5]
                    if row["status"] not in ("win", "mine_loss", "error"):
                        raise ValueError("invalid worker response")
                except (TimeoutError, RuntimeError, BrokenPipeError, ValueError, IndexError) as e:
                    row = dict(status="timeout" if isinstance(e, TimeoutError) else "error", error=str(e))
                    worker.close()
                    worker = None
                row.update(id=g["id"], config_id=g["config_id"], wall_seconds=time.monotonic()-t0)
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
                rows.append(row)
                if len(rows) % 100 == 0 or len(rows) == len(games):
                    print(f'{len(rows)}/{len(games)} {dict(collections.Counter(r["status"] for r in rows))} '
                          f'elapsed={time.monotonic()-started:.1f}s', flush=True)
                if len(rows) % 1000 == 0:
                    report(out, rows, configs, metadata, final=False)
    finally:
        if worker:
            worker.close()
        if rows:
            report(out, rows, configs, metadata)
    return summarize(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--timeout", type=float, default=10)
    a = ap.parse_args()
    print(json.dumps(run(a.manifest, a.out, a.smoke, a.timeout), indent=2))
