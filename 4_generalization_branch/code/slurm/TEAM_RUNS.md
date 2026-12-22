# Team training runs on iLab (December 21)

Samuel's account is running the first half of the architecture comparison. Each of us has our own Slurm node
limit, so three teammates can run the rest at the same time. Background and reasons: `PLAN.md` in the repository.

| Who | Runs | Plan questions | GPUs | Time |
|---|---|---|---|---|
| Teammate 1 | the other 4 architecture arms + the 2 no-recursion baselines | Q1, Q2 | 6 | about 8 h |
| Teammate 2 | 5 boost strategies on the best HRM | Q3 | 5 | about 5 h, then about 1 h of evaluation |
| Teammate 3 | zero-shot on unseen boards, then extra training on rectangles vs varied boards | Q4, Q5 | 1-2 at a time | about 4 h of training plus evaluation |

Everything below is typed in an iLab terminal (`ssh NETID@ilab3.cs.rutgers.edu`). `$USER` is your NetID.

## 0. Setup (everyone, about 10 minutes)

```sh
SHARE=/common/users/sk2175/minesweeper_share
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

Useful at any time: `squeue -u $USER` (R = running, PD = waiting; the last column says why),
`scancel JOBID`, `tail -f FILE`.

## Teammate 1: the other four architecture arms and the no-recursion baselines (Q1, Q2)

```sh
cd ~/minesweeper_masked
bash code/slurm/arch_comparison.sh hrm_ms_ctl trm_ms2 trm_ms_ctl prop ff ff_deep
squeue -u $USER
```

`ff` and `ff_deep` are feed-forward networks with no recursion (same parameters as HRM, and same depth as HRM,
respectively): the control for "is recursion better?".

**Tell Samuel once the first four show `R`.** He then cancels his own waiting copies of these four
(`scancel 2094771 2094772 2094773 2094774`), so they don't run twice.

After about 10 minutes, check that each one is training: `tail -3 runs/standard/log_hrm_ms_ctl.txt` (and the same
for `trm_ms2`, `trm_ms_ctl`, `prop`, `ff`, `ff_deep`). You should see the `upd` count rising and a finite `loss`. Each run trains for
6 hours, then evaluates for about an hour. It's finished when its log ends with `done`.

## Teammate 2: what boosts the best model (Q3)

All five arms fine-tune the best model so far (HRM medium, 7.3 h) for 3 hours with its own recipe (learning rate
2e-4, EMA 0.9995, 30% of training games played by the model itself). Each changes one thing. `q3_control` changes
nothing, so it measures what 3 more hours of the same training buys.

```sh
cd ~/minesweeper_masked
CK=$HOME/checkpoints/hrm_medium_onpolicy_5.7M_4090_7.3h.pt
run() { NAME=$1 ARGS="--arch hrm --init $CK --ema 0.9995 $2" MINUTES=180 LR=2e-4 OUT=$PWD/runs/boost \
        sbatch --job-name=ms-$1 --export=ALL code/slurm/standard_train.sbatch; }
run q3_control "--p_agent 0.3"
run q3_deep    "--p_agent 0.3 --full_grad --warm_segments 2"     # strategy 1: learn to use extra thinking
run q3_recover "--p_agent 0.7 --recover"                         # strategy 2: keep playing past its mistakes
run q3_rules   "--p_agent 0.3 --consistency_weight 0.1"          # strategy 6: penalise breaking the clue rules
run q3_dream   "--p_agent 0.3 --dream_weight 0.5 --value"        # strategy 7: imagine boards + a win predictor
squeue -u $USER
```

After about 10 minutes, check `tail -3 runs/boost/log_q3_*.txt`: rising `upd` and a finite `loss`.

**When all five logs end with `done`** (about 4-5 hours), run the play-time halves of the strategies on identical
boards. Each line is one GPU job:

```sh
cd ~/minesweeper_masked
ev() { sbatch --partition=unlimited --gres=gpu:1 --mem=16G --time=03:00:00 --job-name=ms-eval-$1 \
       --output=runs/boost/eval_$1-%j.log \
       --wrap "source ~/venvs/minesweeper/bin/activate && python agent_code/minesweeper_rm.py eval \
               --ckpt runs/boost/$2.pt --games 1000 --minutes_per_board 20 --seed 0 $3 --save runs/boost/eval_$1.json"; }
ev control q3_control ""
ev deep    q3_deep    "--segments_sweep 1,2,4,8"        # does more thinking at play time help now?
ev rules   q3_rules   "--opt_steps 10"                  # latent optimization against the rules
ev dream   q3_dream   "--search"                        # search over imagined boards on forced guesses
ev recover q3_recover ""
```

## Teammate 3: unseen boards (Q4, Q5)

This uses the frozen benchmark in `results/08_generalization_v1` (18 groups of unseen sizes, densities and shapes).
**The test set is used once per model:** register the model first, then evaluate. Don't rerun the test set to try
other settings.

Everything here is labelled `protocol_conforming: false` automatically. The rectangular boards these models trained
on include a held-out mine density, which is expected and noted in the plan.

**Step 1 (Q4): the best model, zero-shot.**

```sh
cd ~/minesweeper_masked && source ~/venvs/minesweeper/bin/activate && export PYTHONPATH=code
CK=$HOME/checkpoints/hrm_medium_onpolicy_5.7M_4090_7.3h.pt
CKPT=$CK EVAL_OUT=$PWD/runs/q4_A_validation BATCH_SIZE=64 sbatch --export=ALL code/slurm/validation.sbatch
python code/train_masked.py register --release results/08_generalization_v1 --ckpt $CK --batch-size 64 \
    --device cuda --out runs/q4_A_registration.json --note "Q4 arm A: rectangle-trained HRM medium, zero-shot"
sbatch --partition=unlimited --gres=gpu:1 --mem=32G --time=08:00:00 --job-name=ms-q4-test --output=runs/q4_A_test-%j.log \
    --wrap "source ~/venvs/minesweeper/bin/activate && PYTHONPATH=code python code/train_masked.py eval \
            --release results/08_generalization_v1 --ckpt $CK --split test --registration runs/q4_A_registration.json \
            --batch-size 64 --device cuda --out runs/q4_A_test"
```

**Step 2 (Q5): the same number of extra updates on rectangles (B) vs on varied boards (C).** Start at the same time
as step 1.

```sh
cd ~/minesweeper_masked
CK=$HOME/checkpoints/hrm_medium_onpolicy_5.7M_4090_7.3h.pt
N=20000
INIT=$CK UPDATES=$N BATCH_SIZE=96 LR=2e-4 EXTRA_ARGS="--ema 0.9995" RUN_DIR=$PWD/runs/q5_C sbatch --export=ALL code/slurm/train.sbatch
NAME=q5_B ARGS="--arch hrm --init $CK --updates $N --ema 0.9995" LR=2e-4 OUT=$PWD/runs/q5 \
    sbatch --job-name=ms-q5-B --export=ALL code/slurm/standard_train.sbatch
```

`BATCH_SIZE=96` matters: B averages about 96 boards per update, while C's default is only 8. Without it C would see
12 times fewer boards than B, and the comparison would be meaningless. If C stops with an out-of-memory error, don't
lower its batch size on its own; ask Samuel.

**Speed check after 15 minutes:** `grep step= minesweeper-train-*.log | tail -2` shows C's step count and elapsed
seconds. If 20,000 steps would take more than about 4 hours, `scancel` both jobs and resubmit both with a smaller `N`
and new folders (`runs/q5_C2`, `OUT=$PWD/runs/q5b`). B and C must always use the same `N`.

**When both are finished**, put each through the same validate, register, test sequence as step 1:
- `CKPT=runs/q5/q5_B.pt`, `EVAL_OUT=runs/q5_B_validation`, registration `runs/q5_B_registration.json`, test output
  `runs/q5_B_test`.
- `CKPT=runs/q5_C/best.pt`, `EVAL_OUT=runs/q5_C_validation`, registration `runs/q5_C_registration.json`, test output
  `runs/q5_C_test`.

## Sending results back (everyone)

When your runs are done, pack everything except model files and send it to Samuel:

```sh
cd ~/minesweeper_masked && tar -czf ~/results_$USER.tgz --exclude='*.pt' runs minesweeper-*.log
mkdir -p /common/users/$USER/share && cp ~/results_$USER.tgz /common/users/$USER/share/
chmod o+x /common/users/$USER && chmod o+rx /common/users/$USER/share && chmod o+r /common/users/$USER/share/results_$USER.tgz
echo /common/users/$USER/share/results_$USER.tgz      # send Samuel this path
```

Samuel copies it with `cp <that path> ~/`. Only that one folder becomes readable to others.
