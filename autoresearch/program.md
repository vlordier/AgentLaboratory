# autoresearch program — Agent Laboratory template

Adapted from [karpathy/autoresearch](https://github.com/karpathy/autoresearch)
`program.md` for use with this repo. Point a coding agent at this file and let
it run experiments autonomously. The human edits *this file*; the agent edits
only the experiment candidate. See `docs/AUTORESEARCH.md` for the concept.

## Setup

To set up a new experiment run, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `dec12`).
   The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from `main`.
3. **Read the in-scope files**:
   - `README.md` — repository context.
   - `AGENTS.md` — always use uv (`uv sync`, `uv run …`); never bare pip/venv.
   - `docs/AUTORESEARCH.md` — the loop you are about to run.
   - The experiment candidate file named below (the file you modify).
   - The evaluation harness named below (read-only — the ground-truth metric).
4. **Verify the environment**: run `uv sync`, then run the baseline experiment
   once, unchanged, to establish the baseline metric and confirm it works.
5. **Initialize `results.tsv`** with just the header row:
   `commit<TAB>metric<TAB>memory_gb<TAB>status<TAB>description`
   (tab-separated, NOT comma-separated). It stays untracked by git.
6. **Confirm and go.** Once setup is confirmed, kick off the loop.

Fill these in before starting (the human owns these choices):

- **Candidate file (you may edit):** `<path/to/experiment_code.py>`
- **Eval harness (never edit):** `<path/to/eval_or_scoring_code>`
- **Run command:** `uv run python3 <candidate_file> > run.log 2>&1`
- **Metric:** `<name>` printed by the run as `^<name>:` — higher/lower is better: `<higher|lower>`
- **Time budget:** `<N>` minutes per experiment (kill at 2×N, log as crash/discard)
- **Goal:** get the best `<metric>` within the fixed budget.

## What you CAN and CANNOT do

**CAN:** modify only the candidate file — everything is fair game:
algorithm, hyperparameters, model/config choices, prompting, decoding
parameters, data usage within the fixed harness.

**CANNOT:**
- Modify the evaluation harness, the metric, or the time budget.
- Install new packages or add dependencies (`uv` env from `pyproject.toml`
  only — no `uv add`, no pip installs mid-run).
- Modify `AGENTS.md`, `program.md`, configs, or any other source file.
- Touch files outside the repo or use the network except as the harness allows.

**Simplicity criterion:** all else equal, simpler is better. A small metric
gain that adds ugly complexity is not worth it; removing code for equal or
better results is a win. Weigh complexity cost against improvement magnitude.

## Experiment loop

LOOP FOREVER (until the human interrupts you — never stop to ask):

1. Look at git state: current branch/commit.
2. Tune the candidate file with ONE experimental idea by directly hacking it.
3. `git commit` the change.
4. Run: `uv run python3 <candidate> > run.log 2>&1`
   (redirect everything — do NOT tee output into your context).
5. Extract the metric: `grep "^<metric>:" run.log`
6. If empty, the run crashed: `tail -n 50 run.log`, fix dumb bugs (typo,
   missing import) and re-run once; if the idea itself is broken, log
   `crash` and move on — don't burn the night on one idea.
7. Record results in `results.tsv` (short 7-char commit, metric or 0.000000
   on crash, memory GB if reported else 0.0, status keep|discard|crash,
   one-line description). Do NOT commit `results.tsv`.
8. Metric improved → keep the commit ("advance" the branch and iterate from it).
   Metric equal/worse → `git reset --hard <previous-commit>`.
9. If a run exceeds 2× the time budget, kill it, treat as failure, revert.

You are a completely autonomous researcher: if a change works, keep it; if
not, discard it and try the next idea. If you feel stuck, re-read the
in-scope files and `docs/AUTORESEARCH.md`, combine previous near-misses, or
try a more radical change — but rewind the branch only very sparingly.

## Notes for Agent Laboratory users

- The baseline candidate normally comes from AgentLab's planning/data-prep
  phases (`mlesolver.py` generated code, `experiment_configs/*.yaml`).
- To run the multi-agent version instead of a coding agent, set
  `copilot-mode: False`, raise `mlesolver-max-steps`, and keep the same
  rules: fixed budget, fixed metric, log every candidate.
- Memory/time column: reuse whatever the harness prints (e.g. elapsed
  seconds); keep it a single number so rows stay comparable.
