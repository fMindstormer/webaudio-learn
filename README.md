# Audio / Learn

**I trained 128 neurons inside a browser’s audio engine.** Each sample position in a block of audio tests a different echo delay. Gain nodes multiply signals, a waveshaper applies the activation function, and a feedback delay remembers the weights between updates.

JavaScript prepares the examples and checks the result. The native Web Audio graph does the learning. No training callback, AudioWorklet, WebAssembly or GPU code is involved.

**[Try the live demo](https://fmindstormer.github.io/webaudio-learn/)** · [Hear it learn · WAV](assets/hear-it-learn.wav) · [Hear the error disappear · WAV](assets/hear-the-error.wav) · [Run the demo](#run-the-demo) · [Read the experiment](docs/STUDIO.md)

![The listening studio at 128 updates. The difference between the target and the copy is shrinking.](assets/studio.png)

## Run the demo

Open [the listening studio](https://fmindstormer.github.io/webaudio-learn/) in Chromium or Firefox. Training starts when the page opens. Sound waits for you.

1. Press **Hear it learn**. You’ll hear a distorted echo, an early copy and the trained copy. The neurons trained on paired noise recordings. This is their first encounter with the melody.
2. Press **Hear the error disappear**. Listen to the target minus the copy after 8, 128, 512 and 4,096 updates. The gain stays fixed. By the end the signals nearly cancel.
3. Choose **Try the harder mix**. A little of the clean signal now bypasses the distortion. You can hear what the neuron still misses.

Switch on **Loop** and move the slider to compare the same notes without restarting. You can also listen on the first three seconds of your own audio. The file stays in your tab and is only used for playback.

To run locally, start `python3 serve.py` from the repository root and open [the local studio](http://127.0.0.1:8765/). No build or package installation is required.

## What can one neuron learn?

![An audio block contains 128 candidate delays. At position 48 a pair of gains and a waveshaper predict a 187.5 ms echo. A feedback delay returns the updated weights one block later.](assets/audio-graph.svg)

The network knows the mathematical form of the default effect. Each neuron learns two gains for a fixed delay. After 4,096 updates, JavaScript checks all **1,048,576 weight updates** and ranks the frozen models on 1,024 new noise samples. Both tours follow the eventual winner back to its earlier checkpoints.

| Target | Delay search | Error on the plucked melody |
| --- | --- | ---: |
| Soft-clipped echo | Found 187.5 ms | 79.95% → **0.10%** |
| Echo with 32% dry signal | Found 187.5 ms | 8.55% |
| Delay shifted by 17 samples | No clear match | 62.79% |
| No echo | No clear match | **0.01%** |

The first row compares 8 and 4,096 updates. The others show the final copy. Error is the RMS of the difference divided by the RMS of the target, measured before playback fades. A low number means the waveforms match closely.

**Why does the last row matter?** With no echo, the model can ignore the delayed signal. Many different delays produce equally good copies, so even a nearly perfect reconstruction tells us little about the delay.

[Chromium 156](results/studio-chromium.json) and [Firefox 157](results/studio-firefox.json) each identified all 128 on-grid delays and reported no clear match on 32 controls. Each delay was tested once at fixed gains. The [WebKit sweep](diagnostics/studio-webkit.json) stopped on a numerical failure. The studio rejects failed renders and offers a recording.

[Training graph](studio-engine.js) · [Listening graph](studio-audio.js) · [Equations and limitations](docs/STUDIO.md) · [Reproduce the measurements](#reproduce-and-verify)

## Deep echo

[Open Deep echo](https://fmindstormer.github.io/webaudio-learn/echo.html) · [Hear the four clips](assets/echo-comparison.wav) · [Method and measurements](docs/ECHO.md)

A single native audio graph trains 128 linear predictors in parallel to find a hidden delay. A separate 337-parameter network learns to reproduce the distorted echo. The demo renders the actual outputs from saved weights on a melody excluded from training. Compare the dry phrase (0 s), the target (4 s), the learned effect (8 s) and a separately trained model without access to the past (12 s).

Try a fresh delay search or retrain both models from the page. The search is limited to a discrete set of delays and one synthetic family of effects. The [experiment notes](docs/ECHO.md) explain how this differs from the live two-weight model.

## Two moons

A fixed graph of native audio nodes learns a nonlinear classifier with 337 parameters, two hidden layers and 20,000 gradient updates. Forward computation, backpropagation and learned state stay in the audio renderer. The experiments use no AudioWorklet, ScriptProcessor, WASM, shader or JavaScript training callback.

![The captured learning run and its held-out decision boundary](assets/demo-overview.jpg)

Open [the classifier](https://fmindstormer.github.io/webaudio-learn/stream.html). The verified Chromium recording loads automatically, with sound and animation off. Choose **Watch it learn — 15 seconds** to replay it; the accuracy cards follow the selected checkpoint, from 14.0% to 100% held-out accuracy. Drag the timeline, compare held-out points, or listen to **Before / Halfway / After**.

Expand **Run it yourself** for a short native check (first update, zero learning rate, and 300 streamed updates), or **Train in the audio engine** for a new classifier. Full training took several minutes on the test machine. The short check validates update calculations in the viewing browser; it does not establish full convergence or validate the original recording.

The default experiment uses 256 training examples and 1,024 separate held-out examples. Changing the seed changes the initialization, data and training order. The recording is clearly labeled and does not validate the browser viewing it.

[Listen to a 15-second musical preview](assets/sonification-preview.wav) · [Minimal five-parameter XOR construction](https://fmindstormer.github.io/webaudio-learn/xor.html) · [Full experiment notes](docs/EXPERIMENTS.md)

### How the classifier trains

```text
example stream → prediction → error → backpropagation → candidate weights
                       ↑                                  │
                       └──────── native delayed state ────┘
```

GainNodes multiply and sum signals. WaveShaperNodes approximate tanh and its derivative. DelayNodes retain the weights. Immutable gates hold each example and weight vector steady while the calculation settles, then copy the candidate weights into the next update. The graph is built once and reused.

JavaScript supplies the examples and starting weights, builds the graph and starts one offline render. Only after it finishes does JavaScript audit the captured parameters and draw the replay. The two hidden layers have 16 neurons each; the output is linear. [Architecture, timing and exact audit scope](docs/EXPERIMENTS.md#streamed-training-337-parameters-and-a-decision-boundary).

The demo also explains one captured weight update: previous weight, reference-derived gradient, expected next weight and actual native capture. A historical comparison shows why falling loss alone is insufficient: both four-phase and six-phase schedules reduced loss, but only the six-phase schedule passed its update audit.

### How the classifier makes music

It is an optional **sonification of captured predictions**, separate from training. Eight fixed probe points become an eight-note pentatonic motif. Predicted class chooses a lower wooden tone or an upper soft bell; prediction strength controls attack and overtone. Before, Halfway and After each play the same points and motif while holding their own checkpoint fixed for the full 4.24-second phrase. Halfway means half the training updates, not half the eventual improvement. The probe markers on the plot connect each sound to its input.

The sounds use sine partials and smooth envelopes, with no noise source or external samples. Listening is opt-in, starts quietly, and has volume and stop controls. Scrubbing, starting a replay, hiding the page or starting another run stops sound. Switching musical checkpoints cancels the previous phrase. The music does not measure correctness: a confidently wrong prediction can sound equally clear. Prediction strength is the clipped absolute model output, not a calibrated probability.

The 15-second preview contains Before at 0 seconds, Halfway at 5 seconds and After at 10 seconds, separated by short pauses. Each phrase uses the same probes and note order. [Timing and source metadata](assets/sonification-preview.json) and [native audio checks](results/sonification-phrases-chromium.json) are included. JavaScript schedules these notes from captured weights; this is presentation audio, separate from the native learning claim.

### Measured classifier results

Measured on October 30, 2026. The default moons run passed in Firefox 159 and Chromium 155:

| Default run | Result |
| --- | ---: |
| Trainable parameters | 337 |
| Native audio nodes | 5,348 |
| Training / held-out accuracy | 100% / 100% |
| Parameter updates checked | 6,740,000 per browser |
| Maximum single-update error | < 1.3 × 10⁻⁷ |
| Native render time | 177 s Firefox; 330 s Chromium |
| Full audit recording | 351.6 MiB |

The browser experiments overlapped, so these timings are illustrative, not a controlled speed comparison. Another Firefox moons seed reached 99.51% held-out accuracy; circles reached 100%, each after 10,000 updates. These are results for small synthetic distributions and specific seeds.

[Firefox suite](results/stream-firefox.json) · [Chromium controls](results/stream-quick-chromium.json) · [Chromium recording, weights and metadata](results/stream-chromium.json)

## Reproduce and verify

Node 22 or newer is needed for the dependency-free checks:

```sh
npm test
```

This executes mathematical gradient checks, verifies every stored checkpoint against the reference trajectory, validates fixed musical phrases and the first-update inspector, and checks local assets/source fingerprints. It **does not execute native browser training**. CI runs the same checks.

For fresh native verification, serve the directory and open:

- `/stream-test.html?quick`: first update, zero learning rate and 300 streamed updates.
- `/stream-test.html`: adds the full moons run, a second seed and circles.
- `/test.html`: the original XOR suite.
- `/studio-test.html` exercises the live nonlinear search, negative controls and two held-out musical inputs.
- `/echo-test.html` runs 128 delay searches and 32 negative controls.
- `/sonification-test.html`: silent offline music checks, playback and WAV export.

The training suites offer JSON downloads. The supplied localhost server also saves reports to `results-local.json`; static hosting uses downloads. Use `python3 serve.py --report my-run-local.json` to choose a report filename. Never overwrite the shipped measured reports when experimenting.

Fresh studio measurements include a completion time, version and SHA-256 fingerprint of the core source files. Earlier reports without a fingerprint retain unknown provenance. `npm run build:info` regenerates the manifest after an intentional core change.

## Scope and classifier limitations

- This is a small computation experiment, not a competitive ML runtime or proof of novelty.
- The six-phase schedule is empirically verified for this graph in the tested browsers. Safari is untested. Every fresh run checks its own numerical behavior.
- All 337 parameters are observed at every update, at one assigned sample position each. The audit does not inspect every sample of every weight.
- The activation and derivative use separate lookup approximations; the derivative is not the exact slope of the interpolated activation table.
- Some seeds or learning rates may stall or diverge. Accuracy and numerical correctness are separate checks.

The largest models in the demos have 337 parameters. Earlier scaling and synchronization work is preserved in [experiments/](experiments/README.md) and [diagnostics/](diagnostics/README.md).

## Release

The site is static and supports a GitHub Pages project subpath. Serve the repository root; there are no external fonts, CDN scripts, samples, analytics or runtime dependencies. [Release notes for 0.2.0](docs/RELEASE-0.2.0.md) cover both echo experiments and browser checks.

[MIT license](LICENSE).
