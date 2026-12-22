#!/usr/bin/env python3
"""HRM/TRM/propagation-net/feed-forward training and evaluation on the frozen masked-board protocol.

Models come from the main agent code (3_code_and_results/code, via agent_code.py): --arch hrm|trm|prop|ff with the
same architecture options as minesweeper_rm.py (deep recursion, multi-scale HRM/TRM, propagation-net iterations; ff is
the feed-forward baseline without recursion).

Training selects checkpoints on validation only. A separate registration is required for held-out evaluation.

Warm starts and rectangle-trained models (--init, and eval/register of a minesweeper_rm.py checkpoint) are allowed
for the generalization experiments, but are labelled protocol_conforming=false in every record they produce:
the rectangular training boards include ~20.5% mine densities, inside the held-out 19-21% band, so such a model can
never support a claim that that density was unseen (PROTOCOL.md). Fresh runs stay conforming.
"""
import argparse
import collections
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import torch

import agent_code  # puts the main agent code (3_code_and_results/code) on sys.path
from minesweeper_rm import build, autocast, make_scaler, enc, policy_clicks, flood
from masked_minesweeper import Pool, pack, masked_loss, posterior_targets, proven_safe_mask, proven_safe_targets, won
from random_boards.generator import load_manifest
from random_boards.protocol import TrainingSampler, verify_seal, sha
from random_boards.benchmark import summarize, mask_interval
from random_boards.hrm_search import Search
from random_boards.one_step import choose_exact_risk, choose_one_step

FORMAT = "masked-hrm-trm-v1"
RECT_REASON = ("trained on rectangular boards whose mine densities include ~20.5%, inside the held-out 19-21% band; "
               "a nonconforming baseline (PROTOCOL.md)")
CALIBRATION_EDGES = (0., .0001, .0005, .001, .002, .005, .01, .05, .1, .25, .5, 1.)


def atomic_save(value,path):
    path = Path(path)
    torch.save(value,str(path)+".tmp")
    os.replace(str(path)+".tmp",path)


def selection(configs,games,limit):
    """Deterministic balanced subset; full evaluation when limit=0."""
    if not limit or limit>=len(games):
        return games
    strata = collections.defaultdict(list)
    for g in games:
        c = configs[g["config_id"]]
        strata[(c.get("suite"),c["size"],c["mode"],c["method"])].append(g)
    rng = random.Random(4001)
    for items in strata.values():
        rng.shuffle(items)
    result = []
    while len(result)<limit:
        for key in sorted(strata):
            if strata[key] and len(result)<limit:
                result.append(strata[key].pop())
    return result


@torch.inference_mode()
def reveal_proven_safe(board, configs, active, probes, success, proof_counts):
    """Exhaust visible-clue deductions before the remaining model decisions."""
    while len(active):
        opened = board["rev"][active]
        counts = board["counts"][active]
        proven = proven_safe_mask([configs[i] for i in active.tolist()],opened,counts)
        moves = proven.flatten(1).sum(1)
        changed = (moves > 0).nonzero().flatten()
        if not len(changed):
            return
        ids = active[changed]
        mines = board["mines"][ids]
        playable = board["mask"][ids]
        if bool((proven[changed] & mines).any()):
            raise RuntimeError("visible-clue proof selected a mine")
        revealed = flood(opened[changed] | proven[changed],mines,counts[changed],playable)
        board["rev"][ids] = revealed
        probes[ids] += moves[changed]
        proof_counts[ids,0] += 1
        proof_counts[ids,1] += moves[changed]
        complete = ~(playable & ~mines & ~revealed).flatten(1).any(1)
        success[ids] = complete
        active = ids[~complete]


def play_records(model,configs,games,device,segments=2,threshold=.002,batch_size=8,cancel=None,
                 search_simulations=0,deduction_only=False,audit_clicks=False,single_click=False,
                 audit_calibration=False,deduction_first=False,trace_search=False,
                 forced_starts=None,one_step=False,exact_risk=False,audit_constraints=False,
                 batch_proven_safe=False,audit_fatal_guesses=False):
    model.eval()
    rows = []
    for start in range(0,len(games),batch_size):
        if cancel and cancel():
            raise InterruptedError("validation interrupted for checkpointing")
        chunk = games[start:start+batch_size]
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        b = pack([(configs[g["config_id"]],g) for g in chunk],device)
        B,H,W = b["mask"].shape
        if forced_starts is not None:
            b["rev"].zero_()
            for index,game in enumerate(chunk):
                config = configs[game["config_id"]]
                opened,_ = forced_starts[game["id"]]
                cells = torch.tensor(opened,device=device,dtype=torch.long)
                b["rev"][index,cells//config["width"],cells%config["width"]] = True
        states = model.init_state(B,H,W,b["mask"][:,None])
        success = won(b)
        lost = torch.zeros(B,dtype=torch.bool,device=device)
        probes = torch.zeros(B,dtype=torch.long,device=device)
        if batch_proven_safe:
            batch_configs = [configs[g["config_id"]] for g in chunk]
            proof_counts = torch.zeros(B,2,dtype=torch.long,device=device)
        search_stats = ([collections.Counter() for _ in chunk]
                        if search_simulations or deduction_only or one_step or exact_risk else None)
        click_counts = torch.zeros(B,3,dtype=torch.long,device=device) if audit_clicks else None
        fatal_kind = torch.full((B,),-1,dtype=torch.long,device=device) if audit_clicks else None
        fatal_observations = {} if audit_clicks else None
        first_override = {} if trace_search else None
        if audit_constraints:
            samples = [{} for _ in chunk]
            seen = [collections.Counter() for _ in chunk]
            audit_rng = [random.Random(f'constraint-audit:{g["id"]}') for g in chunk]
        if audit_calibration:
            edges = sorted(set(CALIBRATION_EDGES) | {threshold})
            boundaries = torch.tensor(edges[1:-1],device=device)
            bins = len(edges)-1
            calibration = torch.zeros(B*bins,3,device=device)
        for step in range(H*W):
            if cancel and cancel():
                raise InterruptedError("validation interrupted for checkpointing")
            idx = (~success & ~lost).nonzero().flatten()
            if batch_proven_safe and len(idx):
                reveal_proven_safe(b,batch_configs,idx,probes,success,proof_counts)
                idx = (~success & ~lost).nonzero().flatten()
            if not len(idx):
                break
            mask,rev,mi,counts = b["mask"][idx],b["rev"][idx],b["mines"][idx],b["counts"][idx]
            x = enc(model.embed.in_channels,rev,counts,b["totals"][idx],None,mask)   # + zero hypothesis channels
                                                                                         # for a dreaming model
            st = [z[idx] for z in states]
            with autocast(device.startswith("cuda")):
                for _ in range(segments):
                    st,logits = model.segment(st,x,mask[:,None])
            for k in range(2):
                states[k][idx] = st[k].to(states[k].dtype)
            probabilities = logits.float().sigmoid()
            clicks = policy_clicks(probabilities,rev,0. if single_click else threshold,mask)
            forced_turn = forced_starts is not None and step == 0
            if forced_turn:
                clicks.zero_()
                for local,index in enumerate(idx.tolist()):
                    config = configs[chunk[index]["config_id"]]
                    _,cell = forced_starts[chunk[index]["id"]]
                    y,x = divmod(cell,config["width"])
                    if not bool(mask[local,y,x]) or bool(rev[local,y,x]):
                        raise ValueError("forced first click must be covered and playable")
                    clicks[local,y,x] = True
            if audit_clicks or audit_constraints or search_stats is not None:
                confident = ((probabilities < threshold) & mask & ~rev).flatten(1).sum(1)
            if search_stats is not None and not forced_turn:
                guesses = confident == 0
                for local in guesses.nonzero().flatten().tolist():
                    index = int(idx[local])
                    config = configs[chunk[index]["config_id"]]
                    h,w = config["height"],config["width"]
                    visible = rev[local,:h,:w]
                    visible_cells = visible.flatten().nonzero().flatten().tolist()
                    observation = tuple(zip(visible_cells, counts[local,:h,:w][visible].tolist()))
                    baseline = int(clicks[local,:h,:w].flatten().nonzero()[0,0])
                    start_search = time.perf_counter()
                    search = Search(w,h,config["mask"],config["mine_count"],
                                    probabilities[local,:h,:w].flatten().tolist(),
                                    f'{chunk[index]["id"]}:{probes[index].item()}')
                    if deduction_only:
                        choice,completed = search.deduce(observation,baseline),0
                    elif one_step or exact_risk:
                        choice = search.proven_click(observation,baseline)
                        if choice is None:
                            if exact_risk:
                                choice, evaluated = choose_exact_risk(search,observation,baseline)
                                metric = "exact_risk"
                            else:
                                choice, evaluated = choose_one_step(search,observation,baseline,
                                                                    f'{chunk[index]["id"]}:{probes[index].item()}')
                                metric = "lookahead"
                            search_stats[index][f"{metric}_calls"] += 1
                            search_stats[index][f"{metric}_evaluated"] += int(evaluated)
                            search_stats[index][f"{metric}_changes"] += int(choice != baseline)
                        else:
                            search_stats[index]["deduced"] += 1
                        completed = 0
                    else:
                        choice = search.proven_click(observation,baseline) if deduction_first else None
                        if choice is None:
                            search_stats[index]["search_calls"] += 1
                            trace = {} if trace_search and index not in first_override else None
                            choice,completed = search.choose(observation,baseline,search_simulations,trace=trace)
                            if trace is not None and choice != baseline:
                                first_override[index] = dict(
                                    clues=observation, baseline=baseline, chosen=choice,
                                    probes=int(probes[index]), **trace,
                                )
                            search_stats[index]["search_changes"] += int(choice != baseline)
                        else:
                            search_stats[index]["deduced"] += 1
                            completed = 0
                    search_stats[index].update(
                        guesses=1, simulations=completed, changed=int(choice != baseline),
                        seconds=time.perf_counter()-start_search,
                    )
                    if choice != baseline:
                        clicks[local,baseline//w,baseline%w] = False
                        clicks[local,choice//w,choice%w] = True
            if bool((clicks & ~mask).any()):
                raise RuntimeError("invalid action escaped masking")
            if audit_constraints:
                for local,(index,n_confident) in enumerate(zip(idx.tolist(),confident.tolist())):
                    kind = "confident" if n_confident else "guess"
                    seen[index][kind] += 1
                    if audit_rng[index].randrange(seen[index][kind]):
                        continue
                    config = configs[chunk[index]["config_id"]]
                    h,w = config["height"],config["width"]
                    opened = rev[local,:h,:w]
                    clicked = clicks[local,:h,:w]
                    samples[index][kind] = dict(
                        clues=list(zip(opened.flatten().nonzero().flatten().tolist(),
                                       counts[local,:h,:w][opened].tolist())),
                        clicks=list(zip(clicked.flatten().nonzero().flatten().tolist(),
                                        probabilities[local,:h,:w][clicked].tolist())),
                    )
            hit = (clicks & mi).flatten(1).any(1)
            if audit_calibration:
                batch_index = clicks.nonzero(as_tuple=True)[0]
                predicted = probabilities[clicks]
                bucket = torch.bucketize(predicted,boundaries,right=True)
                values = torch.stack((torch.ones_like(predicted),mi[clicks].float(),predicted),dim=1)
                calibration.index_add_(0,idx[batch_index]*bins+bucket,values)
            if audit_clicks:
                kind = confident.clamp(max=1 if single_click else 2)
                click_counts[idx,kind] += 1
                fatal_kind[idx] = torch.where(hit,kind,fatal_kind[idx])
                captured = hit if audit_fatal_guesses else hit & (kind > 0)
                for local in captured.nonzero().flatten().tolist():
                    index = int(idx[local])
                    config = configs[chunk[index]["config_id"]]
                    h,w = config["height"],config["width"]
                    opened = rev[local,:h,:w]
                    clue_cells = opened.flatten().nonzero().flatten().tolist()
                    clue_values = counts[local,:h,:w][opened].tolist()
                    actual_hits = (clicks[local,:h,:w] & mi[local,:h,:w])
                    hit_cells = actual_hits.flatten().nonzero().flatten().tolist()
                    fatal_observations[index] = dict(
                        clues=list(zip(clue_cells,clue_values)),
                        mine_clicks=list(zip(hit_cells,probabilities[local,:h,:w][actual_hits].tolist())),
                    )
            nr = flood(rev | (clicks & ~mi),mi,counts,mask)
            b["rev"][idx] = nr
            probes[idx] += clicks.flatten(1).sum(1)
            lost[idx] = hit
            success[idx] = ~(mask & ~mi & ~nr).flatten(1).any(1) & ~hit
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter()-t0
        if audit_clicks:
            labels = ("guess","confident_single","confident_batch")
            fatal = fatal_kind.tolist()
            decision_counts = click_counts.tolist()
        if audit_calibration:
            calibration_rows = calibration.reshape(B,bins,3).tolist()
        if batch_proven_safe:
            proof_rows = proof_counts.tolist()
        for i,g in enumerate(chunk):
            status = "win" if success[i] else "mine_loss" if lost[i] else "error"
            rows.append(dict(id=g["id"],config_id=g["config_id"],status=status,
                             wall_seconds=elapsed/len(chunk),probes=int(probes[i]),invalid_actions=0,
                             remaining_safe=int((b["mask"][i] & ~b["mines"][i] & ~b["rev"][i]).sum())))
            if search_stats is not None:
                rows[-1]["search"] = dict(search_stats[i])
            if audit_clicks:
                rows[-1]["decisions"] = dict(zip(labels,decision_counts[i]))
                rows[-1]["fatal_decision"] = labels[fatal[i]] if fatal[i]>=0 else None
                if i in fatal_observations:
                    rows[-1]["fatal_observation"] = fatal_observations[i]
            if audit_calibration:
                rows[-1]["calibration"] = calibration_rows[i]
            if trace_search and i in first_override:
                rows[-1]["first_search_override"] = first_override[i]
            if audit_constraints:
                rows[-1]["constraint_samples"] = samples[i]
                rows[-1]["constraint_decisions"] = dict(seen[i])
            if batch_proven_safe:
                passes, clicks = proof_rows[i]
                rows[-1]["proof_closure"] = dict(passes=passes, clicks=clicks)
    model.train()
    return rows


BASE = dict(hrm=dict(d=192,blocks=4,N=2,T=2,n=None), trm=dict(d=384,blocks=2,N=None,T=2,n=3),
            prop=dict(d=128,blocks=1,N=None,T=None,n=None), ff=dict(d=192,blocks=8,N=None,T=None,n=None))
ARCH_OPTS = dict(hrm=("N","T","full_grad","h_scale","head_reads_l"), trm=("T","n","z_scale","y_input"),
                 prop=("iters","iters_min","grad_iters"), ff=())
SHAPE_OPTS = ("d","blocks","N","T","n","h_scale","head_reads_l","z_scale","y_input","iters","iters_min","grad_iters")


def given(a,name):
    v = getattr(a,name,None)
    return v is not None and v is not False                   # an explicit 0 counts (0 == False in Python)


def model_cfg(a):
    """Architecture config from the command line. Plain HRM/TRM keep the original keys, so older runs still resume."""
    arch = a.arch or "hrm"
    for name in SHAPE_OPTS+("full_grad",):
        if given(a,name) and name not in ARCH_OPTS[arch]+("d","blocks"):
            raise ValueError(f"--{name.replace('_','-')} does not apply to --arch {arch}")
    base = BASE[arch]
    cfg = dict(arch=arch,cin=12,d=a.d or base["d"],blocks=a.blocks or base["blocks"],
               N=a.N or base["N"],T=a.T or base["T"],n=a.n or base["n"])
    if arch=="prop":
        cfg.update(iters=a.iters or 30,iters_min=a.iters_min or 10,grad_iters=a.grad_iters or 0)
    for name in ("full_grad","h_scale","head_reads_l","z_scale","y_input"):
        if given(a,name):
            cfg[name] = getattr(a,name)
    build(cfg)                                                # reject invalid combinations before anything runs
    return cfg


def read_checkpoint(path,weights=None):
    """A masked-training best.pt or a minesweeper_rm.py (rectangle-trained) checkpoint ->
    (cfg, float weights, info). info says what it is and whether it conforms to the protocol."""
    ck = torch.load(path,map_location="cpu",weights_only=True)
    if ck.get("format")==FORMAT:
        if "weights" not in ck:
            raise ValueError("use a masked-training best.pt checkpoint, not a resume checkpoint")
        if weights:
            raise ValueError("--init-weights applies only to minesweeper_rm.py checkpoints")
        init = ck["settings"].get("init")
        conf = init is None or init["protocol_conforming"]
        info = dict(kind="masked",protocol_conforming=conf,
                    nonconforming_reason=None if conf else "warm-started from: "+init["nonconforming_reason"],
                    release_hash=ck["settings"]["release_hash"],segments=ck["settings"]["segments"],
                    threshold=ck["settings"]["threshold"],step=ck["step"],settings=ck["settings"])
        return ck["cfg"],{k:v.float() for k,v in ck["weights"].items()},info
    if "cfg" in ck and ("ema" in ck or "raw" in ck):
        use = weights or ck.get("use","ema")
        info = dict(kind="rectangle",protocol_conforming=False,nonconforming_reason=RECT_REASON,release_hash=None,
                    segments=ck["S"],threshold=ck["thr"],step=ck["meta"]["updates"],weights=use,
                    settings=dict(segments=ck["S"],threshold=ck["thr"]))
        return ck["cfg"],{k:v.float() for k,v in ck[use].items()},info
    raise ValueError(f"{path}: neither a masked-training best.pt nor a minesweeper_rm.py checkpoint")


def train(a):
    if min(a.updates,a.batch_size,a.segments,a.save_every,a.validate_every,a.max_moves,a.log_every,a.threads)<1:
        raise ValueError("budgets and intervals must be positive")
    if not 0<=a.p_agent<=1 or a.lr<=0 or not 0<=a.ema<1 or not 0<=a.threshold<1:
        raise ValueError("invalid training hyperparameters")
    if a.validation_games<0:
        raise ValueError("validation games must be nonnegative")
    if a.safe_label_weight<0 or not math.isfinite(a.safe_label_weight):
        raise ValueError("safe-label weight must be finite and nonnegative")
    if a.posterior_label_weight<0 or not math.isfinite(a.posterior_label_weight):
        raise ValueError("posterior-label weight must be finite and nonnegative")
    verify_seal(a.release)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; obtain a Slurm GPU allocation")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    init = None
    if a.init_weights and not a.init:
        raise ValueError("--init-weights needs --init")
    if a.init:                                                # warm start: the architecture is the checkpoint's
        bad = [n for n in SHAPE_OPTS if given(a,n)] + (["arch"] if a.arch else [])
        if bad:
            raise ValueError("--init takes the architecture from the checkpoint; drop "
                             + ", ".join("--"+n.replace("_","-") for n in bad))
        cfg,init_weights,info = read_checkpoint(a.init,a.init_weights)
        cfg = dict(cfg,full_grad=True) if a.full_grad and cfg["arch"]=="hrm" else cfg   # a training choice
        if a.full_grad and cfg["arch"]!="hrm":
            raise ValueError("--full-grad applies only to HRM")
        init = dict(checkpoint=Path(a.init).name,checkpoint_hash=sha(a.init),kind=info["kind"],
                    weights=info.get("weights"),protocol_conforming=info["protocol_conforming"],
                    nonconforming_reason=info["nonconforming_reason"])
    else:
        cfg = model_cfg(a)
    settings = dict(cfg=cfg,updates=a.updates,batch_size=a.batch_size,segments=a.segments,lr=a.lr,
                    ema=a.ema,seed=a.seed,p_agent=a.p_agent,max_moves=a.max_moves,
                    threshold=a.threshold,validate_every=a.validate_every,validation_games=a.validation_games,
                    save_every=a.save_every,threads=a.threads,
                    release_hash=sha(Path(a.release)/"release.json"),format=FORMAT)
    if init:                                                  # only then, so fresh runs keep their old settings
        settings["init"] = init
    initialization = None
    if a.init_masked:
        if init:
            raise ValueError("use --init or --init-masked, not both")
        initialization = torch.load(a.init_masked,map_location="cpu",weights_only=True)
        if (initialization.get("format") != FORMAT or "weights" not in initialization
                or initialization.get("cfg") != cfg
                or initialization.get("settings",{}).get("release_hash") != settings["release_hash"]):
            raise ValueError("initialization requires a masked best.pt for the same architecture and release")
        settings["initial_checkpoint_hash"] = sha(a.init_masked)
    if a.safe_label_weight:
        settings["safe_label_weight"] = a.safe_label_weight
    if a.posterior_label_weight:
        settings["posterior_label_weight"] = a.posterior_label_weight
    out = Path(a.out); out.mkdir(parents=True,exist_ok=True)
    latest = out/"latest.pt"
    previous = torch.load(latest,map_location="cpu",weights_only=True) if a.resume and latest.exists() else None
    if latest.exists() and not a.resume:
        raise FileExistsError("run exists; pass --resume or choose a new output directory")
    if previous and previous["settings"] != settings:
        raise ValueError("resume settings/release do not match; budgets cannot be silently changed")
    model = build(cfg)
    if init and not previous:
        model.load_state_dict(init_weights)
    if initialization is not None and not previous:
        model.load_state_dict(initialization["weights"])
    model = model.to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.01)
    scaler = make_scaler(device.startswith("cuda"))
    sampler = TrainingSampler(a.release,seed=a.seed)
    pool = Pool(sampler,model,a.batch_size,device,a.p_agent,a.max_moves)
    step,best_score,history = 0,-1.,[]
    if previous:
        model.load_state_dict(previous["model"]); ema.load_state_dict(previous["ema"])
        opt.load_state_dict(previous["optimizer"]); scaler.load_state_dict(previous["scaler"])
        pool.load_state_dict(previous["pool"]); sampler.load_state_dict(previous["sampler"])
        torch.set_rng_state(previous["torch_rng"])
        if device.startswith("cuda") and previous["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(previous["cuda_rng"])
        random.setstate(previous["python_rng"])
        step,best_score,history = previous["step"],previous["best_score"],previous["history"]
    _,vconfigs,vgames = load_manifest(Path(a.release)/"validation")
    vgames = selection(vconfigs,vgames,a.validation_games)
    conforming = init is None or init["protocol_conforming"]
    provenance = dict(settings=settings,protocol_conforming=conforming,
                      nonconforming_reason=None if conforming else init["nonconforming_reason"],device=device,torch=torch.__version__,
                      gpu=torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
                      parameters=sum(p.numel() for p in model.parameters()),
                      validation_ids=[g["id"] for g in vgames],
                      sources={p.name:sha(p) for p in (Path(__file__),*agent_code.FILES,
                                                     Path(__file__).with_name("masked_minesweeper.py"),
                                                     Path(__file__).parent/"random_boards/protocol.py",
                                                     Path(__file__).parent/"random_boards/generator.py")})
    if a.safe_label_weight or a.posterior_label_weight:
        source = Path(__file__).parent/"random_boards/hrm_search.py"
        provenance["sources"][source.name] = sha(source)
    if a.posterior_label_weight:
        for name in ("one_step.py","paired_search_rollouts.py"):
            source = Path(__file__).parent/"random_boards"/name
            provenance["sources"][name] = sha(source)
    if previous:
        old = json.loads((out/"run.json").read_text())
        if old["sources"] != provenance["sources"]:
            raise ValueError("training source changed; use the original source to resume")
    else:
        (out/"run.json").write_text(json.dumps(provenance,indent=2)+"\n")
    stopped = [False]
    def stop(signum,frame):
        stopped[0] = True
    for sig in (signal.SIGTERM,signal.SIGINT,getattr(signal,"SIGUSR1",signal.SIGTERM)):
        signal.signal(sig,stop)

    def save():
        atomic_save(dict(format=FORMAT,settings=settings,step=step,
                         model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
                         scaler=scaler.state_dict(),pool=pool.state_dict(),sampler=sampler.state_dict(),
                         torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.startswith("cuda") else None,
                         python_rng=random.getstate(),best_score=best_score,history=history),latest)
    def validate():
        nonlocal best_score
        try:
            rows = play_records(ema,vconfigs,vgames,device,a.segments,a.threshold,a.batch_size,
                                cancel=lambda:stopped[0])
        except InterruptedError:
            print("validation interrupted; saving training state",flush=True)
            ema.train()
            return
        score = sum(r["status"]=="win" for r in rows)/len(rows)
        history.append(dict(step=step,validation_win_rate=score,games=len(rows)))
        if score>best_score:
            best_score=score
            atomic_save(dict(format=FORMAT,cfg=cfg,weights=ema.state_dict(),step=step,
                             settings=settings,validation_win_rate=score),out/"best.pt")
        (out/"validation_history.json").write_text(json.dumps(history,indent=2)+"\n")
        print(json.dumps(history[-1]),flush=True)

    print(json.dumps(provenance,default=str),flush=True)
    t0 = time.monotonic()
    loss_value = None
    safe_labels_seen = 0
    posterior_states_seen = posterior_labels_seen = 0
    while step<a.updates and not stopped[0]:
        pool.advance(a.threshold)
        b = pool.board
        x,mask = enc(cfg["cin"],b["rev"],b["counts"],b["totals"],None,b["mask"]),b["mask"][:,None]
        safe_labels = proven_safe_targets(pool) if a.safe_label_weight else None
        if safe_labels is not None:
            safe_labels_seen += int(safe_labels.sum())
        posterior = posterior_targets(pool) if a.posterior_label_weight else None
        if posterior is not None:
            indices,targets,labelled_states = posterior
            posterior_states_seen += labelled_states
            posterior_labels_seen += len(targets)
        st = pool.state
        for _ in range(min(a.segments,a.updates-step)):
            lr = a.lr*min(1.,(step+1)/max(1,min(200,a.updates//10)))*(.1+.45*(1+math.cos(math.pi*step/a.updates)))
            for group in opt.param_groups:
                group["lr"] = lr
            with autocast(device.startswith("cuda")):
                st,logits = model.segment([z.detach() for z in st],x,mask)
            loss = masked_loss(logits,pool.board,safe_labels,a.safe_label_weight)
            if posterior is not None and len(targets):
                posterior_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits.float().flatten()[indices],targets,
                )
                loss = loss + a.posterior_label_weight*posterior_loss
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                decay = min(a.ema,(1+step)/(10+step))
                for e,p in zip(ema.parameters(),model.parameters()):
                    e.mul_(decay).add_(p,alpha=1-decay)
            step+=1
            loss_value=float(loss.detach())
        pool.state = [z.detach() for z in st]
        pool.pm = logits.detach().float().sigmoid()
        if step%a.log_every<a.segments or step==a.updates:
            print(f"step={step}/{a.updates} loss={loss_value:.6f} lr={lr:.3g} elapsed={time.monotonic()-t0:.1f}s",flush=True)
        if step%a.validate_every<a.segments or step==a.updates:
            validate()
        if step%a.save_every<a.segments or step==a.updates or stopped[0]:
            save()
        if a.stop_after and step>=a.stop_after:
            stopped[0]=True
    save()
    if step==a.updates and not history:
        validate(); save()
    summary = dict(step=step,target_updates=a.updates,complete=step==a.updates,
                   best_validation_win_rate=best_score,elapsed_seconds=time.monotonic()-t0,loss=loss_value)
    if a.safe_label_weight:
        summary["safe_labels_since_start"] = safe_labels_seen
    if a.posterior_label_weight:
        summary.update(posterior_states_since_start=posterior_states_seen,
                       posterior_labels_since_start=posterior_labels_seen)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


def load_model(path,device,weights=None):
    """A masked-training best.pt, or a minesweeper_rm.py checkpoint (rectangle-trained; nonconforming)."""
    cfg,sd,info = read_checkpoint(path,weights)
    model = build(cfg)
    model.load_state_dict(sd)
    return model.to(device),info


def check_release(info,release):
    if info["kind"]=="masked" and info["release_hash"] != sha(Path(release)/"release.json"):
        raise ValueError("checkpoint/release mismatch")


def register(a):
    verify_seal(a.release)
    _,info = load_model(a.ckpt,"cpu",a.weights)
    check_release(info,a.release)
    record = dict(format=FORMAT,checkpoint_hash=sha(a.ckpt),release_hash=sha(Path(a.release)/"release.json"),
                  segments=a.segments or info["segments"],
                  threshold=info["threshold"] if a.threshold is None else a.threshold,
                  batch_size=a.batch_size,device=a.device,
                  precision="cuda-fp16" if a.device.startswith("cuda") else "cpu-fp32",step=info["step"],
                  checkpoint_kind=info["kind"],weights=info.get("weights"),
                  protocol_conforming=info["protocol_conforming"],nonconforming_reason=info["nonconforming_reason"],
                  selection="validation only",note=a.note)
    with Path(a.out).open("x") as f:
        json.dump(record,f,indent=2)


def evaluate(a):
    verify_seal(a.release)
    device=a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(a.threads)
    model,info=load_model(a.ckpt,device,a.weights)
    check_release(info,a.release)
    segments=a.segments or info["segments"]
    threshold=info["threshold"] if a.threshold is None else a.threshold
    if a.split=="test":
        if not a.registration or a.games:
            raise ValueError("held-out evaluation requires --registration and all games (--games 0)")
        r=json.loads(Path(a.registration).read_text())
        for key,expected in dict(format=FORMAT,checkpoint_hash=sha(a.ckpt),release_hash=sha(Path(a.release)/"release.json"),
                                 segments=segments,threshold=threshold,batch_size=a.batch_size,device=device,
                                 precision="cuda-fp16" if device.startswith("cuda") else "cpu-fp32",
                                 weights=info.get("weights")).items():
            if r.get(key)!=expected:
                raise ValueError(f"registration mismatch: {key}")
    if a.split=="development":
        if not a.development_manifest:
            raise ValueError("development evaluation requires --development-manifest")
        manifest=Path(a.development_manifest)
        release=json.loads((Path(a.release)/"release.json").read_text())
        for name,expected in release["development_hashes"].items():
            if sha(manifest/name)!=expected:
                raise ValueError(f"development manifest differs from release: {name}")
    else:
        if a.development_manifest:
            raise ValueError("--development-manifest is only for the development split")
        manifest=Path(a.release)/a.split
    metadata,configs,games=load_manifest(manifest)
    if metadata["split"]!=a.split:
        raise ValueError("evaluation split does not match the manifest")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    if a.development_offset:
        end = a.development_offset + a.games
        if end > len(games):
            raise ValueError("development slice exceeds the manifest size")
        games=selection(configs,games,end)[a.development_offset:]
    else:
        games=selection(configs,games,a.games)
    rows=play_records(model,configs,games,device,segments,threshold,a.batch_size,
                      search_simulations=a.search_simulations,deduction_only=a.deduction_only,
                      audit_clicks=a.audit_clicks,single_click=a.single_click,
                      audit_calibration=a.audit_calibration,deduction_first=a.deduction_first,
                      trace_search=a.trace_search,one_step=a.one_step,exact_risk=a.exact_risk,
                      audit_constraints=a.audit_constraints,batch_proven_safe=a.batch_proven_safe,
                      audit_fatal_guesses=a.audit_fatal_guesses)
    (out/"games.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    groups=collections.defaultdict(list)
    for row in rows:
        config=configs[row["config_id"]]
        group=f'{config["size"]}/{config["mode"]}' if a.split=="development" else config["suite"]
        groups[group].append(row)
    overall=summarize(rows); overall["mask_bootstrap_ci95"]=mask_interval(rows,configs)
    suites={k:summarize(v) for k,v in groups.items()}
    for key,values in groups.items():
        suites[key]["mask_bootstrap_ci95"]=mask_interval(values,configs)
    result=dict(split=a.split,checkpoint_hash=sha(a.ckpt),release_hash=sha(Path(a.release)/"release.json"),
                checkpoint_kind=info["kind"],protocol_conforming=info["protocol_conforming"],
                nonconforming_reason=info["nonconforming_reason"],
                settings=dict(segments=segments,threshold=threshold,batch_size=a.batch_size,device=device),
                overall=overall,suites=suites,timing="Batched amortized wall time per game; not single-game latency")
    if a.search_simulations or a.deduction_only or a.one_step or a.exact_risk:
        search = collections.Counter()
        for row in rows:
            search.update(row["search"])
        policy = ("exact_risk" if a.exact_risk else "one_step" if a.one_step else "deduction" if a.deduction_only
                  else "deduction_then_mcts" if a.deduction_first else "mcts")
        result["search"] = dict(search, budget=a.search_simulations,policy=policy)
    if a.audit_clicks:
        decisions = collections.Counter()
        for row in rows:
            decisions.update(row["decisions"])
        fatal = collections.Counter(row["fatal_decision"] for row in rows if row["fatal_decision"])
        result["click_audit"] = dict(decisions=decisions,fatal_decisions=fatal)
    if a.batch_proven_safe:
        proof = collections.Counter()
        for row in rows:
            proof.update(row["proof_closure"])
        result["proof_closure"] = dict(proof)
    if a.single_click:
        result["settings"]["single_click"] = True
    if a.development_offset:
        result["settings"]["development_offset"] = a.development_offset
    if a.audit_calibration:
        edges = sorted(set(CALIBRATION_EDGES) | {threshold})
        totals = [tuple(map(sum,zip(*bucket))) for bucket in zip(*(r["calibration"] for r in rows))]
        result["calibration"] = [
            dict(lower=lo,upper=hi,clicks=int(n),mines=int(hits),predicted_mines=expected)
            for lo,hi,(n,hits,expected) in zip(edges,edges[1:],totals)
        ]
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train")
    t.add_argument("--release",required=True); t.add_argument("--out",required=True)
    t.add_argument("--arch",choices=["hrm","trm","prop","ff"],help="default hrm (or the --init checkpoint's); ff = "
                                                                    "feed-forward baseline (no recursion)")
    t.add_argument("--d",type=int,help="channels (default hrm 192, trm 384, prop 128, ff 192)")
    t.add_argument("--blocks",type=int,help="blocks per module (default hrm 4, trm 2, prop 1, ff 8)")
    t.add_argument("--N",type=int,help="HRM high-level cycles per segment (default 2)")
    t.add_argument("--T",type=int,help="HRM low-level steps per cycle / TRM recursions per segment (default 2)")
    t.add_argument("--n",type=int,help="TRM latent updates per recursion (default 3)")
    t.add_argument("--full-grad",action="store_true",help="HRM: backpropagate through the whole last cycle")
    t.add_argument("--h-scale",type=int,help="HRM: H module on a grid this many times coarser (multi-scale HRM)")
    t.add_argument("--head-reads-l",type=int,choices=[0,1],help="HRM: head reads zL + up(zH) (default: 1 iff "
                                                                 "--h-scale > 1); --h-scale 1 --head-reads-l 1 = control")
    t.add_argument("--z-scale",type=int,help="TRM: reasoning state z on a grid this many times coarser")
    t.add_argument("--y-input",type=int,choices=[0,1],help="TRM: feed the input to the answer update (default: 1 iff "
                                                            "--z-scale > 1); --z-scale 1 --y-input 1 = control")
    t.add_argument("--iters",type=int,help="prop: iterations per segment at play time / training maximum (default 30)")
    t.add_argument("--iters-min",type=int,help="prop: training draws iterations from [iters-min, iters] (default 10)")
    t.add_argument("--grad-iters",type=int,help="prop: backpropagate through the last N iterations (default 0 = all)")
    t.add_argument("--init",help="warm start from a minesweeper_rm.py checkpoint (rectangle-trained) or a masked "
                                 "best.pt; the architecture is the checkpoint's. Marks the run nonconforming when "
                                 "the checkpoint is")
    t.add_argument("--init-weights",choices=["ema","raw"],help="minesweeper_rm.py checkpoints: which weights "
                                                                "(default: the ones it was evaluated with)")
    t.add_argument("--updates",type=int,default=10000); t.add_argument("--batch-size",type=int,default=8)
    t.add_argument("--segments",type=int,default=2); t.add_argument("--lr",type=float,default=3e-4)
    t.add_argument("--ema",type=float,default=.999); t.add_argument("--seed",type=int,default=0)
    t.add_argument("--p-agent",type=float,default=0.); t.add_argument("--max-moves",type=int,default=64)
    t.add_argument("--threshold",type=float,default=.002)
    t.add_argument("--save-every",type=int,default=200); t.add_argument("--validate-every",type=int,default=1000)
    t.add_argument("--validation-games",type=int,default=144,help="0 uses all 2,400 validation games")
    t.add_argument("--log-every",type=int,default=20); t.add_argument("--threads",type=int,default=4)
    t.add_argument("--device"); t.add_argument("--resume",action="store_true")
    t.add_argument("--init-masked",type=Path,help="Warm-start from a masked best.pt on the same release")
    t.add_argument("--safe-label-weight",type=float,default=0.,
                   help="Weight for an auxiliary loss on provably safe cells")
    t.add_argument("--posterior-label-weight",type=float,default=0.,
                   help="Weight for exact mine-probability targets on ambiguous cells")
    t.add_argument("--stop-after",type=int,default=0,help="controlled interruption for testing; not the LR budget")
    for name in ("register","eval"):
        p=sub.add_parser(name)
        p.add_argument("--release",required=True); p.add_argument("--ckpt",required=True)
        p.add_argument("--out",required=True); p.add_argument("--segments",type=int)
        p.add_argument("--threshold",type=float); p.add_argument("--batch-size",type=int,default=8)
        p.add_argument("--weights",choices=["ema","raw"],help="minesweeper_rm.py checkpoints only: which weights "
                                                              "(default: the ones it was evaluated with)")
        if name=="register":
            p.add_argument("--note",default="")
            p.add_argument("--device",default="cuda",help="lock final evaluation device/precision; does not allocate a GPU")
        else:
            p.add_argument("--split",choices=["development","validation","test"],default="validation")
            p.add_argument("--development-manifest",help="Original manifest directory used to build the release")
            p.add_argument("--development-offset",type=int,default=0,
                           help="Skip this many games in the deterministic development sample")
            policy=p.add_mutually_exclusive_group()
            policy.add_argument("--search-simulations",type=int,default=0,
                                help="Experimental MCTS budget per guess on development boards")
            policy.add_argument("--deduction-only",action="store_true",
                                help="Try visible-clue deductions before an HRM guess")
            policy.add_argument("--single-click",action="store_true",
                                help="Replay HRM on development boards with one click per decision")
            policy.add_argument("--one-step",action="store_true",
                                help="Use one-click information value after safe deductions")
            policy.add_argument("--exact-risk",action="store_true",
                                help="Choose the lowest exact mine probability after safe deductions")
            policy.add_argument("--batch-proven-safe",action="store_true",
                                help="Exhaust provably safe clicks before each HRM decision")
            p.add_argument("--deduction-first",action="store_true",
                           help="Take a provably safe click before resorting to MCTS")
            p.add_argument("--trace-search",action="store_true",
                           help="Record the first MCTS override on each development board")
            p.add_argument("--audit-clicks",action="store_true",
                           help="Count decision types and classify the terminal mine click")
            p.add_argument("--audit-fatal-guesses",action="store_true",
                           help="Include fatal guess observations in the development click audit")
            p.add_argument("--audit-calibration",action="store_true",
                           help="Record predicted and observed mine rates for clicks on development boards")
            p.add_argument("--audit-constraints",action="store_true",
                           help="Sample visible states from HRM guess and confident decisions")
            p.add_argument("--games",type=int,default=0); p.add_argument("--registration")
            p.add_argument("--device"); p.add_argument("--threads",type=int,default=4)
    a=ap.parse_args()
    if a.command in ("register","eval"):
        if a.batch_size<1 or (a.segments is not None and a.segments<1) or (a.threshold is not None and not 0<=a.threshold<1):
            ap.error("batch size/segments must be positive and threshold in [0,1)")
        if a.command=="eval" and (a.games<0 or a.threads<1):
            ap.error("games must be nonnegative and threads positive")
        if a.command=="eval" and (a.development_offset<0 or
                                  (a.development_offset and (a.split!="development" or not a.games))):
            ap.error("a development offset requires the development split and a positive game count")
        if a.command=="eval" and (a.search_simulations<0 or
                                  ((a.search_simulations or a.deduction_only or a.single_click or a.one_step or a.exact_risk or
                                    a.audit_calibration or a.audit_constraints or a.batch_proven_safe)
                                   and a.split!="development")):
            ap.error("experimental guess policies require the development split and a nonnegative budget")
        if a.command=="eval" and a.deduction_first and not a.search_simulations:
            ap.error("--deduction-first requires a positive search budget")
        if a.command=="eval" and a.trace_search and not a.search_simulations:
            ap.error("--trace-search requires a positive search budget")
        if a.command=="eval" and a.audit_fatal_guesses and (not a.audit_clicks or a.split!="development"):
            ap.error("--audit-fatal-guesses requires --audit-clicks and the development split")
    {"train":train,"register":register,"eval":evaluate}[a.command](a)


if __name__=="__main__":
    main()
