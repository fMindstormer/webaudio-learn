# Historical diagnostics

These files preserve failed arrangements and earlier synchronization probes. They are not current passing release results.

- `stream-4phase-chromium.json`: deeper hidden-layer gradient mismatches with four phases, despite accurate forward predictions.
- `stream-8phase-chromium.json`: a passing short run with eight phases, before the current six-phase choice.
- `stream-quick-firefox-two-phase.json`: a passing historical Firefox-only arrangement with two phases; not the current implementation.
- `sync-*.json`: synchronization probes; some suites intentionally include failing explicit-delay controls.
- Other original files: early five-parameter scheduling experiments.

The release's current evidence is in [results/](../results/). Ignored `scratch/` files are temporary local outputs and are excluded from the release archive.

## Live echo

[WebKit 26.5](studio-webkit.json) completed 13 cases before the next render failed its update and frozen-weight checks. The stopping point varied on repeated sweeps. The studio rejects a failed render even if its predictions appear plausible. This report is a failure record, excluded from the passing browser results.
