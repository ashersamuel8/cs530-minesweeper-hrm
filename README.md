# CS 530 Final Project — HRM / TRM agents for Minesweeper

**Plan:** [`PLAN.md`](PLAN.md): the research questions, the experiments for each, and their status.
**Current code:** the `experiments` branch.

| Folder | What's in it |
|---|---|
| `1_proposal/` | Proposal deck: two versions that differ (local copy, and the Oct 21 Drive copy), plus `Notes for Slides.docx` (professor's prompt + slide notes) |
| `2_phase2_report/` | `Project Deliverable 2.pptx`, `Minesweeper HRM Phase 2.pdf`, deliverable notes, and `site/` — the Phase 2 web page (`index.html` + `vercel.json`) |
| `3_code_and_results/` | **Main project.** Start with `REPORT.md`. `code/` agent (HRM, TRM, propagation net, all strategies; boards of any shape) + Kaggle notebooks (incl. Drive's continuation notebook + instructions), `results/` stages 02–08, `checkpoints/` trained models (~660 MB), `prototype/`, `figures/`, `third_party/` CSP solver, `early_experiments/` (first screen-scraping bot), `archive/` (Nov 19 Drive snapshot of this folder, code only) |
| `4_generalization_branch/` | Unseen boards (Q4/Q5 in the plan): frozen benchmark of varied board shapes, sizes and densities (`code/random_boards/`), its trainer/evaluator `train_masked.py` (uses the main agent code), Slurm jobs for iLab, results 07 random boards / 08 generalization v1 / 09 masked-training smoke, `dist/` packaged tarball. Start with its `REPORT.md` |
| `5_research_and_notes/` | `papers/` (HRM, HRM-Agent, TRIMS), research papers catalog, notes on HRM-Agent and on other groups' talks |

Best model: `3_code_and_results/checkpoints/hrm_medium_onpolicy_5.7M_4090_7.3h.pt`
(beginner 79.9% / 89.9%, intermediate 76.8% / 45.1%, expert 31.5%; CSP baseline 81.2 / 91.5 / 76.3 / 45.1 / 34.4%).
The Drive folder's `current-best-checkpoints/hrm_medium.pt` and `hrm_large.pt` are this model and
`hrm_large_22.6M_4090_7.3h.pt` (byte-identical), so they aren't stored twice.

For subsequent masked HRM development experiments, use the
[proof-first HRM baseline](4_generalization_branch/results/13_hrm_mcts_pilot/README.md#baseline-for-subsequent-hrm-policy-experiments).
It exhausts proven-safe clicks before calling HRM and won 881 of 2,400
paired development games.
