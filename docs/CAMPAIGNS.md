# Campaigns: research = (model × hardware target), across the whole stack

The goal of this system, stated plainly: **train/experiment with given
models for given hardware targets or target types.** Not “train a model”
in the abstract — optimise a model *for the hardware it will run on*,
researching anywhere in the stack to get there:

- **Inference engine** — runtime, kernels, batching, prefix caching,
  speculative decoding, KV-cache dtype (vLLM vs SGLang vs llama.cpp vs MLX…)
- **Model architecture** — MoE vs dense, expert count/size, layers, vocab,
  attention variants, context length
- **Data** — corpus, curriculum, dedup/filtering, synthetic data, eval sets
- **Training** — recipe, DiLoCo local-step counts, LR/optimiser, DP noise,
  fine-tune vs full train, distillation
- **Quantization/export** — per-target precision (the export is part of the
  model, `PRIVACY.md` §6)
- **Serving** — replicas, routing, prompt budgeting for the target's
  context/memory limits (`OLMOE.md`)

A **campaign** (`agentlab-campaign/1`, `artifacts.make_campaign`) binds it
together:

```python
campaign = make_campaign(
    model_name="allenai/OLMoE-1B-7B-0125-Instruct",
    train_pool_classes=["nvidia-cuda"],          # where training happens
    target_class="apple-silicon-unified",        # where it must perform
    target_passport_slug="apple-m4-pro-48gb",    # the reference target device
    export_format="gguf", export_quantization="Q4_K_M",
    metric_name="val_loss", metric_direction="minimize",
    stack_dimensions=["training", "quantization", "engine", "data"],
    time_budget_s=300, data_class="public",
)
```

The metric is **always measured on the target class** (export → run on
target passport → replicated). Training-pool numbers alone never promote
a checkpoint. Leaderboards are cells of the matrix
`(model × train_pool × target_class × stack-variant)` — “best known
config” is a query, not a global champion.

## Worked example: cheap V100s train, M4s infer

The fleet asymmetry this design exists to exploit: **training capacity
and inference capacity live on different hardware, owned by different
people, at different prices.**

| Fleet segment | Hardware reality | Assigned role |
|---|---|---|
| Training pool | many cheap **V100s** (16/32 GB HBM2, SM70: FP16 tensor cores, *no* BF16/FP8/FlashAttn-2, ~900 GB/s, spot-market pennies) | DiLoCo local workers (FP16 AMP + FP32 master), data preprocessing/cleaning, distillation students, RL rollouts, hyperparameter sweeps |
| Inference fleet | **M4 Macs everywhere** (48 GB unified, ~273 GB/s, MLX/llama.cpp, zero marginal cost to owners) | target-class eval of every export; local serving for owners; serving others (earning credits) when idle |
| Fast-path hardware | 5090s (FP8, 1.8 TB/s), A100/H100 nodes when available | teacher inference for distillation, fast replication/verifier runs, datacenter-class serving |

Pipeline (overlapping, not sequential — maximise utilisation):

```
V100 pool ──train epoch N+1──┐                ┌─ M4 fleet: eval export N on target,
  DiLoCo deltas ──► master ───┴─► export ──────┤   serve users, earn inference credits
  (FP16 AMP recipes researched                └─ 5090/A100: replicate promising
   *for SM70* — a stack dimension!)                 results, distil, verify
```

Research questions this campaign shape generates automatically:

- **Training-for-SM70:** FP16 master-weight training stability, loss
  scaling, checkpointing to fit 16 GB, DiLoCo step counts that hide
  V100 slowness behind infrequent averaging. (A recipe that's optimal
  on H100 may be terrible on V100 — campaign cells keep them honest.)
- **Architecture-for-M4:** MoE expert sizes / active-param budgets that
  maximise quality per GB/s at 273 GB/s; vocab trimming; context vs
  KV budget in 48 GB unified memory shared with the OS.
- **Data-for-target:** curricula/distillation targets that quantize
  well to Q4_K_M (train *for* the export, not despite it).
- **Engine-for-target:** MLX vs llama.cpp kernel paths, n-gram
  speculative settings, prefix-cache layouts for agent sessions —
  measured as tok/s and metric on the M4 passport, never on the trainer.

## Maximising resource usage across a heterogeneous fleet

1. **Comparative advantage, priced.** Tasks are claimed node-side by
   fit + predicted efficiency (`coordination.match_score`), and the
   credit market (§`DISTRIBUTED_COMPUTE.md` §3) prices each hardware
   class by its supply/demand: a V100-hour is cheap because V100-hours
   are abundant; an M4 inference-hour earns at the M4 class rate. Work
   flows to wherever a unit of metric-improvement costs fewest credits —
   that *is* the maximisation, emerging from prices + passport fit,
   with no central planner.
2. **No idle class.** Training GPUs between campaigns do preprocessing,
   replication, and canary runs; inference laptops between uses serve
   others (credits + reputation), run review/planning stages, and eval
   exports. A stage whose hardware class is idle earns a utilisation
   bonus in its claim priority (market multiplier, inverted).
3. **Data gravity & privacy.** Tasks move to data (and to the hardware
   the data class allows — `PRIVACY.md` tiers), not vice versa; a
   `lab-private` corpus trains on owner-local V100s/M4s even if a 5090
   rental is faster.
4. **Overlap the pipeline.** Export/eval of checkpoint N runs on the
   inference fleet while the training pool produces N+1 — the campaign
   graph (not a human) schedules the overlap via task claims.
5. **Straggler-proof training.** DiLoCo local steps are sized from each
   passport's measured throughput, so a V100 and an H100 contribute
   comparable local *epochs* per wall-clock budget; slow nodes shrink
   steps, they don't block averaging.
6. **Every run is inventory.** Each `ExperimentRun` records its passport
   slug; the fleet's collective (train_class × target_class) results
   matrix is the asset that makes the *next* allocation smarter —
   hardware knowledge compounds (`HARDWARE.md` §5).

## What “given hardware targets” means for matching

The matcher grows one key: **target affinity bonus.** When a node whose
passport class equals a campaign's `target_class` claims the *eval/export*
task for that campaign, it gets priority (it *is* the ground truth for
that cell); training tasks claim by passport efficiency on the
`train_pool_classes`. Same ledger, same claims — the envelope just
carries both ends of the pipeline.

## Graduation: the decentralised source of truth

Campaigns graduate candidates against a frozen baseline suite
(eval artifact + dataset pinned by hash, per-epoch), with baseline
reference values median-aggregated from replicated measurements and
promotion recorded in signed, cosigned-registry records — no central
operator owns the yardstick. Specification and implementation:
[`BASELINE.md`](BASELINE.md) / `baseline.py`
(`make_baseline_suite`, `aggregate_baseline`, `evaluate_graduation`,
`make_promotion_record`, `registry_root`).
