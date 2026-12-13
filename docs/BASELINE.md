# Baseline & graduation: a decentralised source of truth

A network that improves models needs a yardstick everyone can trust but
nobody owns: **a set baseline, against which candidates graduate, where
the baseline itself is distributed and decentralised.** This doc defines
that source of truth; `baseline.py` implements it.

## The three layers

### 1. Suite — the frozen yardstick (versioned epochs)

A baseline suite (`agentlab-baseline-suite/1`) pins, by content hash:

- the **evaluation harness artifact** (code that computes the metric),
- the **dataset artifact**,
- the **target hardware classes** it grades on,
- the **metric + direction** (e.g. `val_loss`, minimize).

`suite_hash` covers every field. Changing the eval code, data, metric,
or targets produces a *new suite* — a new epoch — never a silent edit.
Anyone can publish an epoch; labs pin the `suite_hash` they grade
against. Competing epochs coexist as forks (like competing software
releases); a graduation claim is only meaningful relative to its epoch,
and the epoch is in every record, so the claim is self-describing.

### 2. Baseline records — reference measurements (replicated, median)

The baseline value for (model × target class) is not a number someone
asserts: it's the **median of independently replicated measurements**
(`aggregate_baseline`), each record (`agentlab-baseline-record/1`)
carrying the run-artifact hashes that produced it and the labs that
measured it. One lab lying moves the median by at most one position;
a lab that publishes a suite it didn't run can be exposed by anyone
re-running the pinned eval artifact on the pinned target passport.

### 3. Graduation — promotion records against a policy

A candidate **graduates** for a target class when, under a pinned suite
epoch and graduation policy (`agentlab-graduation-policy/1`):

- its metric, measured **on the target passport class** with the
  suite's exact eval artifact, beats the aggregated baseline by at
  least `min_improvement_rel` (default 2% — noise doesn't graduate),
- it was replicated at least `min_replications` times (default 2,
  `DISTRIBUTED.md` verification rule),
- a target-class **export exists** (the eval gate from `PRIVACY.md` §6:
  you graduate the artifact you evaluated, not a different quant).

Graduation mints a signed **promotion record**
(`agentlab-promotion/1`: candidate hash, suite hash, metrics,
replication runs, export hash, signer lab). `verify_promotion`
recomputes everything: hash integrity, signer binding, suite match,
and the graduation decision itself against policy + baseline.

## The registry root — where “source of truth” actually lives

All baseline + promotion records feed one merkle root
(`baseline.registry_root`, order-independent). That root is what gets
**cosigned and anchored** with the existing checkpoint machinery
(`distributed_ledger.make_checkpoint` over `{"height", "root"}`):
labs cosign the registry root they independently recomputed from
records they hold. Consequences:

- **No operator to trust or capture.** To verify “candidate X graduated
  under suite epoch E,” a consumer needs: the suite (by hash), the
  baseline records, the promotion record, and a checkpoint quorum over
  the registry root containing them. Every piece is content-addressed
  and replicable; any piece can be rechecked by re-running the eval.
- **History can't be rewritten silently.** A doctored registry has a
  different root; cosigned checkpoints + git anchoring make the
  discrepancy attributable (equivocation proofs, `GOVERNANCE.md`).
- **Forks are explicit.** A lab that believes epoch E is flawed
  publishes epoch E+1 (new suite hash) and grades against it; both
  epochs' records remain verifiable forever. Consumers pin the epoch
  they accept — graduation claims name their epoch, so there's never
  ambiguity about which yardstick was used.

## Graduation ladder (how a model actually moves)

```
candidate checkpoint (master, safetensors)
  -> export for target class            (eval gate: export artifact)
  -> eval on target passport(s)          (suite eval artifact, exactly)
  -> replication >= policy minimum       (independent labs/nodes)
  -> beats aggregated baseline by margin?
       no  -> results.tsv negative result; campaign iterates
       yes -> signed promotion record for (suite epoch, target class)
  -> next epoch: promoted candidate becomes the new baseline
     reference (re-measured, median-aggregated) — the bar moves up
     only through new measurements, never by editing old ones
```

## Worked shape (illustrative numbers)

Suite epoch `olmoe-freeze-v1`: eval artifact = campaign eval code,
dataset = held-out set, targets = `[apple-silicon-unified,
nvidia-cuda]`, metric = `val_loss` (minimize).

- Baseline records for OLMoE-0125 Q4_K_M on `apple-m4-pro-48gb` from
  3 labs: 2.41, 2.39, 2.55 → aggregated baseline **2.41** (median).
- Candidate (new training recipe, exported Q4_K_M, evaluated on M4):
  2.33, replicated ×2 → margin (2.41−2.33)/2.41 ≈ 3.3% ≥ 2% policy →
  **graduates** for `apple-m4-pro-48gb` under epoch v1; promotion
  record signed and added to the registry; checkpoint cosigned.
- Epoch v2 (next quarter) re-baselines against the promoted candidate;
  v1 promotions remain valid *as v1 claims* forever.

## Honest limits

- A suite epoch is only as good as its eval design (Goodhart applies:
  optimising the suite metric can diverge from real quality — suites
  should rotate/hold out data per epoch; that's governance, §docs/GOVERNANCE).
- Median-of-replications resists single liars, not a majority colluding
  on baseline measurement; cosigned checkpoints make that attributable.
- Graduation is per (suite epoch × target class): “graduated” without
  naming both is meaningless, and the record format forces both names.
