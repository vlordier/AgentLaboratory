# Autoresearch concept in Agent Laboratory

Inspired by [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch)
(Mar 2026): *give an AI agent a small, real research setup and let it experiment
autonomously overnight — modify code, run a fixed-budget experiment, keep the
change if the metric improves, discard it if not, repeat.* You wake up to a log
of experiments and (hopefully) a better result.

## The core loop

```
LOOP FOREVER (on a dedicated branch, e.g. autoresearch/<date>):
  1. Look at git state (branch / commit)
  2. Hack ONE in-scope file with an experimental idea
  3. git commit
  4. Run the experiment, redirecting all output to a log file
  5. Extract the metric from the log (e.g. grep "^val_bpb:")
  6. On crash: read the traceback, fix dumb bugs, else log "crash" and move on
  7. Append one row to results.tsv  (commit, metric, memory, keep|discard|crash, description)
  8. Metric improved  -> "advance": keep the commit, branch moves forward
     Metric same/worse -> git reset back to where you started
```

Design principles (upstream, verbatim in spirit):

- **Fixed time budget per experiment** (5 min train time in upstream) — makes
  every experiment comparable regardless of what the agent changes, and means
  the loop finds the best result *for your hardware* in that budget.
- **One fixed metric, never modified.** Upstream: `val_bpb` (lower better).
  The evaluation harness is ground truth; the agent may not touch it.
- **Single file to modify.** Scope stays manageable, diffs stay reviewable.
- **You program the instructions, not the code.** The human edits
  `program.md` (agent instructions); the agent edits the experiment file.
  Iterating on `program.md` is iterating on your "research org".
- **Simplicity criterion.** All else equal, simpler wins. A tiny gain from
  ugly complexity is not worth it; equal results from deleted code is a win.
- **NEVER STOP.** Once started, the agent does not ask "should I continue?".
  At ~5 min/experiment that's ~12/hour, ~100 overnight.
- **Timeout = failure.** A run exceeding ~2× budget is killed, logged, reverted.
- **Everything runs under uv** (`uv sync`, `uv run …`) — same as this repo
  (see `AGENTS.md`). No new packages mid-run; only what's in `pyproject.toml`.

## Mapping onto Agent Laboratory

AgentLab already contains a mini-autoresearch inside its MLE solver
(`mlesolver.py` hill-climbs experiment code: generate → execute → score →
edit/repair → repeat). The autoresearch discipline adds the missing outer loop:

| autoresearch | Agent Laboratory equivalent |
|---|---|
| `prepare.py` — fixed data/eval/constants, **read-only** | The eval harness + task setup: `tools.execute_code`, the scoring function (`mlesolver.get_score` / task metric), dataset prep chosen in the data-preparation phase, `experiment_configs/*.yaml` run settings. Never let the loop “improve” the metric by editing eval. |
| `train.py` — the single file the agent edits | The generated experiment code (the candidate produced by `MLESolver.gen_initial_code`, then `Replace`/`Edit` commands in `mlesolver.py`). One candidate file per experiment. |
| `program.md` — human-edited agent instructions | AgentLab's role/phase prompts (`agents.py`, solver prompts) + YAML `task-notes`, and for coding-agent-driven runs: [`autoresearch/program.md`](../autoresearch/program.md). |
| Fixed 5-min budget | `execute_code` timeout + `mlesolver-max-steps` in the YAML config. Pick a budget your machine can repeat ~100× overnight. |
| `val_bpb` (fixed metric) | The task's validation metric printed by the experiment (e.g. accuracy). Must be printed on its own line so the loop can grep it. |
| `results.tsv` keep/discard/crash | **New** (below): AgentLab currently keeps the best code in memory only. Log every candidate so the run is auditable and resumable. |
| git commit → advance / reset | **New** (below): checkpoint each kept candidate on an `autoresearch/<tag>` branch; reset on discard. Gives free undo and a reviewable history of what worked. |
| "NEVER STOP" | `copilot-mode: False` + overnight run. With copilot on, a human is in the loop; autoresearch mode is explicitly unsupervised. |

### Suggested AgentLab autoresearch workflow

1. Run AgentLab normally through literature review / planning /
   data preparation (those phases benefit from multi-agent debate and a human).
2. Take the resulting experiment code as the baseline `train.py`-equivalent
   candidate; establish its baseline metric with one clean run.
3. Start the loop (either AgentLab's MLE solver with a large step budget, or a
   coding agent following [`autoresearch/program.md`](../autoresearch/program.md)):
   propose one change → commit → run under the fixed budget → score → append
   to `results.tsv` → keep (advance) or revert (reset).
4. Wake up to `results.tsv` + a git history where every kept commit improved
   the metric. Feed the winning candidate back into AgentLab's
   results-interpretation / report-writing phases.

### `results.tsv` format (tab-separated, not committed)

```
commit	metric	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

`results.tsv` and `run.log` are in `.gitignore` — they are working notes,
not source.

## Small-compute notes

Upstream autoresearch targets a single NVIDIA GPU; for Macs/CPU see its
notable forks (`autoresearch-macos`, `autoresearch-mlx`). The same applies
here: on Apple Silicon keep the experiment tiny (small data, short budget,
lower-vocab/shorter-sequence settings) — the fixed-budget design makes
results comparable on *your* machine even if not comparable to anyone else's.
If your experiment is about LLM inference rather than training, the
[OLMoE serving notes](OLMOE.md) describe the local-backbone side (fixed
4096-token context, prefix caching, n-gram speculative decoding) that an
autoresearch loop over agent prompts/configs can also hill-climb.
