# Team runs on iLab

Updated December 22, 2026, 3:40 PM. This lists what is finished, what is running and what is still needed. Background
and reasons: `PLAN.md` in the repository. The copy of this file inside the shared package on iLab may be older; use
the one on GitHub (`experiments` branch).

## What is still needed

| Task | Plan question | Who | When |
|---|---|---|---|
| Q5 arm B (rectangles): validation, register, held-out test | Q5 | Han | now, training is finished |
| Q5 arm C (varied boards): the same steps | Q5 | Han | when job 2097010 ends |
| Send result files to Samuel | all | everyone with a finished run | see the last section |

## Finished or running: don't submit these again

| Runs | Plan question | Status |
|---|---|---|
| All ten architecture designs, 6 hours each | Q1, Q2 | finished |
| Second seed of `hrm`, `hrm_fullgrad`, `trm_ms_ctl`, `prop`, `ff` | Q1, Q2 | running (Samuel) |
| Boosts for 30 minutes: `control`, `deep`, `recover`, `rules`, `dream` | Q3 | finished |
| Boosts for 3 hours: `q3_control`, `q3_deep` | Q3 | running (Samuel) |
| Boosts for 310,000 updates: `q3_recover`, `q3_rules` | Q3 | running (account sp2108) |
| Longer `dream` run | Q3 | dropped |
| HRM medium on unseen boards, validation and held-out test | Q4 | finished |
| Value network on unseen boards, held-out test | separate diagnostic, uses a solver | running (Samuel) |
| Extra training on rectangles (B) and varied boards (C) | Q5 | B finished, C running (Han) |

**Held-out test rule:** each model plays the test set once, after it is registered. HRM medium has already played it,
so don't run it again.

## Setup (only for a new account, about 10 minutes)

Everything is typed in an iLab terminal (`ssh NETID@ilab3.cs.rutgers.edu`). `$USER` is your NetID. The files are in a
shared folder that you can read but not change, so copy them to your own home folder first. A GitHub clone is not
enough: it has no model file and no `agent_code/` folder.

```sh
SHARE=/common/users/sk2175/minesweeper_share      # use the full path; its parent folder can't be listed
tar -xzf $SHARE/minesweeper_masked_ilab.tar.gz -C ~/
mkdir -p ~/checkpoints && cp $SHARE/hrm_medium_onpolicy_5.7M_4090_7.3h.pt ~/checkpoints/
python3 -m venv ~/venvs/minesweeper
# PyTorch is ~4 GB. pip must not use /tmp: it hits a per-user quota there.
mkdir -p ~/pip_tmp && TMPDIR=~/pip_tmp ~/venvs/minesweeper/bin/pip install --no-cache-dir \
    -r ~/minesweeper_masked/code/requirements-training.txt && rm -rf ~/pip_tmp
cd ~/minesweeper_masked && mkdir -p runs
sbatch code/slurm/smoke.sbatch          # 1-2 minutes
squeue -u $USER                          # wait until it's gone, then:
grep -c '"complete": true' minesweeper-smoke-*.log    # must print 2 (or more)
```

All runs go through Slurm. `squeue -u $USER` shows your jobs (R = running, PD = waiting; the last column says why)
and `scancel JOBID` stops one. Don't start training with `python` directly in the terminal.

## Q5: testing arms B and C

Q5 asks whether extra training on varied boards helps more than the same number of extra updates on rectangles. Both
arms started from HRM medium and trained for 20,000 updates. The answer is C minus B on the held-out test, so both
need the steps below, with the same settings HRM medium was tested with (batch size 64).

Run this from the `minesweeper_masked` folder the arms were trained in:

```sh
q5eval() {   # q5eval ARM CHECKPOINT: validation, then register, then the held-out test, in one GPU job
  E="python code/train_masked.py"; R="--release results/08_generalization_v1 --ckpt $2 --batch-size 64 --device cuda"
  sbatch --partition=unlimited --gres=gpu:1 --mem=32G --time=04:00:00 --job-name=ms-q5-test-$1 \
    --output=runs/q5_$1_test-%j.log --wrap ". $HOME/venvs/minesweeper/bin/activate && export PYTHONPATH=code && \
    $E eval $R --split validation --out runs/q5_$1_validation && \
    $E register $R --out runs/q5_$1_registration.json --note 'Q5 arm $1' && \
    $E eval $R --split test --registration runs/q5_$1_registration.json --out runs/q5_$1_test && echo ALL DONE"
}
q5eval B runs/q5/q5_B.pt            # now
q5eval C runs/q5_C/best.pt          # only after C's summary.json says "complete": true
```

- For HRM medium the same three steps took about 20 minutes on an A4500.
- An arm is finished when its log (`runs/q5_B_test-*.log`) ends with `ALL DONE`.
- If a job stops partway, don't resubmit it and don't delete anything. Send Samuel the log, so the test set isn't
  played twice.
- The results are labelled `protocol_conforming: false` automatically. That is expected: the rectangular boards these
  models trained on include a held-out mine density, and both arms saw it equally.
- Keep `runs/q5/q5_B.pt` and `runs/q5_C/best.pt`.

## Optional, if there is GPU time left

These five designs have only one run each: `trm`, `trm_ms2`, `hrm_ms2`, `hrm_ms_ctl` and `ff_deep`. A second seed
would show how much of their win rate is luck. Ask Samuel before starting one, so nothing runs twice.

## Sending results back (everyone)

When your runs are done, pack everything except model files and send it to Samuel. Run this from your
`minesweeper_masked` folder:

```sh
tar -czf ~/results_$USER.tgz --exclude='*.pt' runs minesweeper-*.log
mkdir -p /common/users/$USER/share && cp ~/results_$USER.tgz /common/users/$USER/share/
chmod o+x /common/users/$USER && chmod o+rx /common/users/$USER/share && chmod o+r /common/users/$USER/share/results_$USER.tgz
echo /common/users/$USER/share/results_$USER.tgz      # send Samuel this path
```

Only that one folder becomes readable to others.
