# Supporting experiments

Serve the repository root, then open these pages:

- `experiments/scale.html`: the earlier single-hidden-layer square-network size sweep. Larger multi-bank cases fail in Chromium; this is distinct from the current streamed trainer.
- `experiments/ensemble.html`: 128 independent five-parameter XOR models packed into sample positions.
- `experiments/sync-probe.html`: delay/copy synchronization probes, including intentional negative cases.
- `experiments/sync-stream-probe.html`: streamed shared-intermediate synchronization probes.

Browser pages offer report downloads. Canonical measured results live in [results/](../results/); historical failures and alternative schedules live in [diagnostics/](../diagnostics/README.md). See the [full notes](../docs/EXPERIMENTS.md) for interpretation. These are supporting experiments, not additional release features or compatibility guarantees.
