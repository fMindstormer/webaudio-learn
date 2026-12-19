# Audio / Learn 0.1.0

A 337-parameter neural network learns a nonlinear classifier entirely inside native Web Audio nodes. The release includes a recorded run that can be inspected immediately and a fresh-training mode with a numerical audit on every run.

- Two hidden tanh-approximation layers; streamed stochastic gradient updates.
- Complete captured parameter-update checks and reproducible measured Firefox/Chromium reports.
- Automatically loaded recording with a 15-second decision-boundary replay, checkpoint-specific accuracy, held-out examples and full JSON export.
- Representative audio patch, first-weight update inspector and historical failed/passing schedule comparison.
- Quick native browser verification alongside the full fresh-training mode.
- Comparable Before / Halfway / After pentatonic phrases from eight fixed prediction probes, with quiet default volume, explicit controls and a downloadable audio preview.
- A minimal five-parameter XOR construction and documented historical experiments.
- Dependency-free reference/artifact checks and GitHub Actions CI.

Default held-out accuracy was 100% in the recorded Firefox and Chromium runs; another seed reached 99.51%. The model stays at 337 parameters for this release. Native rendering remains expensive, browser scheduling is empirical, and Safari is untested. Musical playback presents captured predictions and is separate from training.

This release does not claim novelty, arbitrary-browser compatibility or practical ML acceleration. Full measurements and limitations are in the README and experiment notes.
