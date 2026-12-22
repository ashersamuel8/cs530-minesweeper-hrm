"""Compare checkpoints on the same visible, exactly solved guess states."""
import argparse
import json
from pathlib import Path

import torch

import agent_code  # noqa: F401  (puts the main agent code on sys.path)
from minesweeper_rm import autocast, encode
from train_masked import load_model, sha

from .generator import load_manifest
from .hrm_search import Search
from .one_step import posterior_mine_weights
from .paired_search_rollouts import compatible_frontier


def prepare_states(manifest, outcomes):
    _, configs, _ = load_manifest(manifest)
    with outcomes.open() as stream:
        for row in map(json.loads,stream):
            if row["fatal_decision"] != "guess":
                continue
            config = configs[row["config_id"]]
            clues = row["fatal_observation"]["clues"]
            search = Search(config["width"],config["height"],config["mask"],config["mine_count"],[],0)
            covered,rules = search.constraints(clues)
            enumeration = compatible_frontier(covered,rules,search.total,limit=100_000)
            if enumeration is not None:
                weights,total = posterior_mine_weights(covered,*enumeration)
                if min(weights.values()) > 0:
                    yield row["id"],config,clues,weights,total


@torch.inference_mode()
def predictions(model, checkpoint, states, device):
    model.eval()
    records = {}
    for offset in range(0,len(states),8):
        batch = states[offset:offset+8]
        shape = len(batch),max(c["height"] for _,c,*_ in batch),max(c["width"] for _,c,*_ in batch)
        playable = torch.zeros(shape,dtype=torch.bool,device=device)
        opened = torch.zeros_like(playable)
        counts = torch.zeros(shape,dtype=torch.long,device=device)
        totals = []
        for i,(_,config,observations,_,_) in enumerate(batch):
            w = config["width"]
            cells = torch.tensor(config["mask"],device=device)
            playable[i,cells//w,cells%w] = True
            cells,clues = torch.tensor(observations,device=device,dtype=torch.long).T
            y,x = cells//w,cells%w
            opened[i,y,x] = True
            counts[i,y,x] = clues
            totals.append(config["mine_count"])
        x = encode(opened,counts,torch.tensor(totals,device=device),playable)
        hidden = model.init_state(*shape,playable[:,None])
        with autocast(device.startswith("cuda")):
            for _ in range(checkpoint["settings"]["segments"]):
                hidden,logits = model.segment(hidden,x,playable[:,None])
        output = logits.float().sigmoid().cpu()
        for i,(key,config,_,weights,total) in enumerate(batch):
            w = config["width"]
            values = {cell:float(output[i,cell//w,cell%w]) for cell in weights}
            action = min(values,key=values.__getitem__)
            minimum = min(weights.values())
            records[key] = dict(
                chosen=action, excess_risk=(weights[action]-minimum)/total,
                minimum_risk=minimum/total, exact_risk=weights[action]/total,
                brier_sum=sum((values[cell]-weight/total)**2 for cell,weight in weights.items()
                              if 0 < weight < total),
                ambiguous=sum(0 < weight < total for weight in weights.values()),
            )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","games","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    states = list(prepare_states(args.manifest,args.games))
    result = {}
    for path in args.checkpoints:
        model,checkpoint = load_model(path,args.device)
        rows = predictions(model,checkpoint,states,args.device)
        result[str(path)] = dict(
            checkpoint_hash=sha(path), states=len(rows),
            minimum_risk_choices=sum(r["excess_risk"]==0 for r in rows.values()),
            mean_excess_risk=sum(r["excess_risk"] for r in rows.values())/len(rows),
            ambiguous_brier=sum(r["brier_sum"] for r in rows.values())/sum(r["ambiguous"] for r in rows.values()),
            decisions=rows,
        )
    args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
