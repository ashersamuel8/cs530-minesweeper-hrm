"""Replay paired first clicks using identical compatible layouts and HRM continuation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from random_boards.generator import load_manifest
from random_boards.hrm_search import Search, cells
from random_boards.paired_search_rollouts import draw_layouts
from train_masked import load_model, play_records, sha


def run(args):
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, args.device)
    settings = checkpoint["settings"]
    _, configs, games = load_manifest(args.manifest)
    config_ids = {game["id"]:game["config_id"] for game in games}
    results = []
    states = json.loads(args.trace.read_text())["details"]
    for state in states:
        config_id = config_ids[state["id"]]
        config = configs[config_id]
        trace = state["first_override"]
        observation = trace["clues"]
        search = Search(config["width"],config["height"],config["mask"],config["mine_count"],[],0)
        sample = draw_layouts(search,observation,args.draws,f'paired:{state["id"]}')
        if sample is None:
            raise RuntimeError(f'layout enumeration exceeded limit for {state["id"]}')
        total,exhaustive,layouts = sample
        records,starts = [],{}
        opened = [cell for cell,_ in observation]
        for draw,mines in enumerate(layouts):
            if any(mines & (1 << cell) or (mines & search.adjacent[cell]).bit_count() != count
                   for cell,count in observation):
                raise RuntimeError("sample contradicts visible clues")
            placement = list(cells(mines))
            for policy in ("baseline","chosen"):
                identifier = f"{draw}:{policy}"
                records.append(dict(id=identifier,config_id=config_id,mines=placement))
                starts[identifier] = (opened,trace[policy])
        rows = play_records(model,configs,records,args.device,settings["segments"],settings["threshold"],
                            batch_size=8,deduction_only=True,forced_starts=starts)
        paired = Counter()
        for a,b in zip(rows[::2],rows[1::2]):
            if a["status"] not in ("win","mine_loss") or b["status"] not in ("win","mine_loss"):
                raise RuntimeError("incomplete simulated game")
            first,second = a["status"] == "win",b["status"] == "win"
            paired[("neither_win","mcts_only","baseline_only","both_win")[2*first+second]] += 1
        result = dict(id=state["id"],draws=len(rows)//2,compatible_layouts=str(total),exhaustive=exhaustive,
                      **{name:paired[name] for name in ("baseline_only","mcts_only","both_win","neither_win")})
        results.append(result)
        print(json.dumps(result),flush=True)
    args.out.write_text(json.dumps(dict(checkpoint_hash=sha(args.checkpoint),device=args.device,
                                        states=results),indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","trace","manifest","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--draws",type=int,default=32)
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    run(args)


if __name__ == "__main__":
    main()
