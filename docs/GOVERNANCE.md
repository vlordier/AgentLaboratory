# Governance — how the AgentLab network governs itself

This network has no central operator, no headquarters, and no court. It is governed the way the
software already is: signed artifacts, replication by independent labs, and the right to fork
([DISTRIBUTED.md](DISTRIBUTED.md) §1, §5–6). This document codifies only what breaks in practice;
everything else follows from those three mechanisms.

## Principles

- **Artifacts, not processes.** Decisions are recorded as signed, content-addressed artifacts
  (manifest + payload + provenance), verifiable by anyone without trusting the author.
- **Trust through replication, not authority.** A result is believed because independent nodes
  reproduced it, not because an operator endorsed it.
- **Fork rights are the ultimate appeal.** If labs disagree about a schema, a result, or the
  rules themselves, either side may fork the research line (or the repo) and continue. Divergence
  is normal, not failure. A fork that produces replicable results wins by evidence; one that does
  not, withers.

## Schemas and artifacts

Schema and artifact-format changes go through a pull request, like any code change, with migration
notes for older versions. Schemas are version-pinned by name and major version — the pattern is
`agentlab-*/1`, e.g. `agentlab-hardware-passport/1`. Labs pin the schema versions they speak; a lab
never silently rewrites history, because old artifacts remain valid under the version they were
published with. Breaking changes bump the `/N` suffix rather than mutating an existing version.

## Disputes

A replication dispute is resolved with evidence, not rulings: attach both replication logs
(inputs, hardware passport, environment, metric) to a signed dispute artifact, then run a third
tie-break replication on independent hardware. The side whose logs explain the divergence
(hardware nondeterminism, unpinned dependency, genuine bug) carries the argument. There is no
global court to appeal to beyond this — except the fork right above.

## Reputation

Reputation receipts are signed records of kept contributions: verified replications, accepted
reviews, useful artifacts. They are **evidence, not a court**: anyone may compute their own
reputation view from the receipt log, and weights are a local policy choice. Receipts make good
behaviour portable and cheating expensive; they never gate participation by themselves.

## Private work

Labs may run private forks and private topics. Commit–reveal exists for exactly this: publish
`sha256(hypothesis ‖ plan ‖ secret)` to prove priority and timestamp, reveal the content later as
a normal artifact linked to the commitment. Openness is per artifact, not all-or-nothing.

## Key compromise

Lab keys are the crown jewels. On suspected compromise, publish a signed revocation record for
the old key as an artifact, then introduce a new identity **linked by the old key's signature** on
the handover record, so the chain of custody is auditable. Artifacts signed after the revocation
timestamp by the old key are treated as suspect and re-verified by replication.

## No central operator, no token

Per DISTRIBUTED.md §6, there is no token or NFT incentive layer by default, and no central server,
index, or registry to join or be expelled from. Membership is holding a keypair and publishing
artifacts; mirrors and seed peers are conveniences, never authorities.

## Licensing

Code and artifacts default to the **MIT licence** unless the artifact manifest says otherwise.
The manifest is the contract: whatever licence it records is the licence of that artifact.
