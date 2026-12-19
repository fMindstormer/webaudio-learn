# A mixer that learns

A neural network learns inside a fixed graph of native Web Audio nodes. Forward evaluation, backpropagation, and weight updates run in the browser audio renderer. The original experiment trains five parameters on XOR; the new streamed experiment uses a 337-parameter network with two hidden layers to learn a visible classification boundary.

No AudioWorklet, ScriptProcessor, WASM, custom shader, or JavaScript training callback is used. JavaScript constructs the graph, supplies examples and random initialization, starts one offline render, then reads the results and runs an independent numerical audit. Training is silent. The release demo adds optional musical sonification of captured predictions; that playback is separate from training.

## Try it

Open `xor.html` in a browser, or serve this directory:

```sh
python3 serve.py
```

Visit <http://127.0.0.1:8765/xor.html> and click **Train in the audio engine**. The default is XOR, seed 1, 5,000 updates, learning rate 0.03. Change the four target labels or seed and rerun. Every run starts from fresh initialization.

For the larger network, visit <http://127.0.0.1:8765/stream.html>. The default is two moons, seed 1, 20,000 stochastic-gradient updates, learning rate 0.02. After rendering and auditing finish, replay the captured checkpoints to inspect the changing decision boundary. This is a replay of recorded weights, not a live feed during training. Training and held-out examples can be displayed separately. The saved Chromium run loads automatically and is labeled as recorded; loading it does not start playback, train or validate the current browser. **Watch it learn** replays its checkpoints in about 15 seconds, with accuracy computed at the displayed checkpoint. Expand **Run it yourself** for a short native verification or **Train in the audio engine** for a full fresh run.

![The recorded native training run, with its learned boundary and held-out results](../assets/demo-overview.jpg)

## Original XOR experiment: measured results

Verified on October 30, 2026, in Firefox 159 and the Codex in-app Chromium 155 browser. These are results for this small problem and these seeds, not a guarantee of convergence or general browser compatibility.

| Check | Firefox | Chromium |
| --- | ---: | ---: |
| Browser test cases passed | 14/14 | 14/14 |
| Random XOR seeds reaching MSE below 1e-6 | 10/10 | 10/10 |
| Default seed initial MSE | 0.4003377 | 0.4003378 |
| Default seed final MSE | 3.02e-12 | 3.02e-12 |
| Default 5,000-update native render | 80 ms | 141 ms |
| Largest weight difference from float64 reference, over every update and case | 8.72e-6 | 9.31e-6 |
| Largest within-quantum sample difference | 0 | 0 |

The default final predictions for `(0,0), (0,1), (1,0), (1,1)` are approximately `[0.00000175, 0.99999821, 0.99999833, 0.00000174]`.

The tests include a hand-checkable first update, a zero-learning-rate control, XOR and XNOR from the same initial weights, and ten random XOR initializations. Each run checks predictions and loss against its captured weights, all weight updates against an independent reference, every sample lane, and finite values. The browser suite separately asserts convergence for the cases expected to learn.

Raw final results: [Firefox](../results/results-firefox.json), [Chromium](../results/results-chromium.json). Native render timings exclude graph construction, output analysis, reference calculation and UI work.

## Network and optimizer

```text
z = w1*x1 + w2*x2 + b
prediction = v*z*z + c
error = prediction - target
```

All five parameters `[w1, w2, b, v, c]` are trained. Full-batch gradient descent differentiates half the mean squared error over the four examples. The interface reports the full mean squared error.

For each example, the gradient is:

```text
d = 2*error*v*z
gradient = [d*x1, d*x2, d, error*z*z, error]
nextWeights = weights - learningRate * mean(gradient)
```

XOR is representable because `(x1-x2)^2` is XOR on binary inputs. The square activation and its derivative require only addition and multiplication. The gradient reference also passes a central finite-difference check with maximum error about 2.23e-11.

## The native graph

The fixed graph contains 113 nodes:

- 92 GainNodes for multiplication, scaling and summation.
- One five-channel DelayNode for all learned state.
- One ChannelSplitterNode and two ChannelMergerNodes for state routing and measurement.
- Five AudioBufferSourceNodes, each containing one 128-sample initialization pulse.
- Twelve ConstantSourceNodes holding the input coordinates and target labels.

For a dynamic multiplication, one signal connects to the GainNode's input and the other to its audio-rate `gain` parameter; the intrinsic gain is zero. Multiple connections sum signals. Constants and initialized weights are input data; no intermediate gradients or trained weights are precomputed.

Each weight is constant across 128 samples. At 32,768 Hz, one quantum corresponds to one simultaneous full-batch update. Rendering 5,001 quanta captures initialization plus 5,000 updates. Increasing the update count increases render length, **not graph size**.

```text
                    native audio graph
                ┌───────────────────────────┐
initial pulse → weights → predictions → gradients → updated weights
                  ↑                              │
                  └──── shared delayed state ────┘
```

## An important browser scheduling detail

The first graph, with five separate delays explicitly set to one quantum, passed in Firefox but failed in Chromium. It could even reach low loss while following the wrong update sequence. Checking only the final loss would have missed this.

The working graph packs all five weights into one shared delay, requests `delayTime=0`, and connects that memory directly to the first measurement channel before the computational branches. The Web Audio specification requires a cyclic delay to retain at least one rendering quantum. Firefox implements the cyclic minimum; Chromium's recursive pull/cached-output behavior requires the explicit memory-first arrangement to produce the intended recurrence in the tested engine. The extra measurement channel is not a training input.

This arrangement passed the full trajectory checks in both tested browsers. It should not be assumed portable to every engine or future implementation: the demo audits each run and clearly flags numerical disagreement. There is no JavaScript-training fallback. Safari has not been tested.

Sources: [Web Audio rendering and cycle rules](https://www.w3.org/TR/webaudio-1.0/), [Chromium AudioHandler](https://raw.githubusercontent.com/chromium/chromium/main/third_party/blink/renderer/modules/webaudio/audio_handler.cc), [existing Chromium cycle-handling issue](https://issues.chromium.org/issues/40656986).

## Reproduce the checks

```sh
node check-reference.cjs
python3 serve.py --report results-local.json
```

Open <http://127.0.0.1:8765/test.html>. The browser runs all 14 cases and posts the measured report back to the local server. The test page shows the same results. `ok` requires both numerical agreement and the case-specific controls/convergence checks.

`engine.js` contains the native graph and independent reference; `app.js` only presents results. `test.js` defines the browser suite. Reports from the unsuccessful graph arrangements are retained in `diagnostics/` as evidence of the compatibility issue.

## Scope of the original experiment

This establishes a working, bounded-size native audio graph that repeatedly trains a tiny nonlinear network. It does not establish novelty, minimum possible node count, scalability to large networks, or convergence for arbitrary seeds, labels, and learning rates. Some settings can stall or diverge. A natural next experiment is to minimize the graph and isolate the browser cycle discrepancy into a small reproducible test.

## Streamed training: 337 parameters and a decision boundary

`stream.html` trains a **2→16→16→1** network: 48 parameters in the first layer, 272 in the second, and 17 in the output layer. All 337 weights and biases are trainable. The graph contains **5,348 native nodes**, including its state, timing and recording branches. Its size does not grow with the number of examples or updates; the input buffers and rendered recording do grow.

Each hidden neuron uses a native WaveShaperNode with a 65,537-entry Float32 approximation of `tanh(z)` over `[-4,4]`. A second waveshaper supplies a table approximating `1−tanh(z)²` for backpropagation. Inputs outside that interval are clamped by the activation table; the derivative table is zero at and outside its endpoints. This is a lookup approximation to tanh and its derivative, **not exact differentiation of the piecewise-linear Float32 activation table**. The output neuron is linear.

Training minimizes half the squared error, one labeled example at a time, with targets −1 and +1. The 256 training examples are shuffled once with a seeded generator, then that fixed order repeats cyclically. Input and target buffers supply examples; they contain no gradients, evolving weights or precomputed training results. A separate set of 1,024 examples is held out from all updates. Changing the experiment seed changes the initialization, examples and order. The reference and test harness also support circles and continuous XOR.

### Native state and synchronization

Two sets of delayed state banks hold the current weights and the candidate next weights. Each bank has at most 32 channels. One SGD update occupies six 128-sample rendering quanta:

1. For five quanta, the current weights and example stay fixed while the native forward and backward graph repeatedly computes the same candidate update into the second bank.
2. In the sixth quantum, the candidate is copied into the current-weight bank.
3. The next example begins the following cycle. Recording occurs after the current state has settled.

The repeated compute phases allow shared nodes to refresh before the copy. These are not five SGD updates: the candidate is always computed from the same held current weights. Native buffer sources provide immutable compute/copy gates; JavaScript does not clock individual updates or intervene during rendering.

The five-compute/one-copy arrangement is an empirical synchronization construction for this graph and the tested engines. Shorter schedules exposed cached intermediate values in Chromium despite accurate forward predictions. Six phases are **not a general guarantee for arbitrary graphs or browsers**. Every production run is audited, and an incompatible run is flagged instead of silently falling back to JavaScript training. Safari remains untested.

### What the audit checks

All 337 parameters are captured at every update. Rather than assigning one output channel per parameter, immutable one-sample gates pack the weights into three channels and 113 time slots within an observation quantum. A separate trigger channel forces state evaluation; two other channels record the prediction and half-squared error. This measurement branch does not supply training inputs.

After the offline render finishes, the independent reference checks:

- Every captured parameter against the next value predicted from the preceding captured weight vector and the correct streamed example: **337 × update count** parameter-update comparisons.
- The first update separately, and native predictions and losses against the captured weights.
- Finite recorded values and prediction constancy across all 128 samples of each observation quantum.
- Training and held-out accuracy, evaluated afterward from the final captured weights.

Each parameter is observed at one assigned sample position per observation quantum. The audit does not independently inspect every sample position of every weight. It assumes the intended state is constant across that quantum and separately checks the prediction's within-quantum constancy. The report also includes accumulated deviation from a freely evolving Float64 reference trajectory; the pass criterion uses the local one-step errors, not accumulated drift alone.

The acceptance bounds are 3e-6 for each parameter update, 5e-5 for prediction error, 1e-4 for loss error and 1e-6 for within-quantum prediction spread, with finite values required throughout. Convergence is a separate test-suite requirement, not implied by numerical agreement.

The JavaScript reference's gradient passed finite-difference checks over all 337 parameters on four initial and four trained examples, with maximum absolute error below 4e-5 against a 5e-5 tolerance. [Reference-only results](../results/stream-reference-results.json) are explicitly separate from native-browser measurements. The executable check below repeats the broader eight-example gradient check and three seeded reference learning runs.

### Streamed experiment measurements

<!-- STREAM_RESULTS_START -->
Measured on October 30, 2026 in Firefox 159 and Chromium 155. Both browsers passed the three short controls and the default 20,000-update moons run. Firefox additionally passed a second moons seed and circles, each at 10,000 updates.

| Default moons run: seed 1, 20,000 updates | Firefox | Chromium |
| --- | ---: | ---: |
| Held-out accuracy, 1,024 examples | 100% | 100% |
| Training accuracy, 256 examples | 100% | 100% |
| Initial training half-MSE | 0.7403 | 0.7403 |
| Final training half-MSE | 0.026391 | 0.026391 |
| Native render time | 176.77 s | 330.12 s |
| JavaScript audit time, after rendering | 979 ms | 680 ms |
| Parameter-update comparisons | 6,740,000 | 6,740,000 |
| Maximum one-step parameter error | 1.28e-07 | 1.28e-07 |
| Maximum accumulated deviation from Float64 trajectory | 2.91e-05 | 4.08e-05 |
| Recorded audio buffer | 351.6 MiB | 351.6 MiB |

The second Firefox moons seed reached **99.51%** held-out accuracy, and circles reached **100%**. All six Firefox cases passed their numerical and case-specific checks. The Chromium checks comprise three short controls and the default full run; its extra-seed/circles cases were not run. Initial held-out accuracy for the default seed was 13.96%.

These are individual runs on this machine. The two browser experiments ran concurrently for part of the measurement, so their timings are illustrative and should not be treated as a controlled browser speed comparison. Correctness is evaluated against the local recurrence at every update; small accumulated Float64 trajectory differences are reported separately. The held-out results apply to these synthetic distributions, seeds and sample counts.

Reports: [Firefox suite](../results/stream-firefox.json), [Chromium short controls](../results/stream-quick-chromium.json), [Chromium full run and all captured checkpoints](../results/stream-chromium.json). The demo's **Export run JSON** button saves its full captured run, metrics and settings. Earlier unsuccessful four-phase and successful eight-phase short probes are preserved in [four-phase diagnostics](../diagnostics/stream-4phase-chromium.json) and [eight-phase diagnostics](../diagnostics/stream-8phase-chromium.json); the current implementation uses six phases.
<!-- STREAM_RESULTS_END -->

### Reproduce the streamed experiment

```sh
node check-stream-reference.cjs
python3 serve.py --report stream-local.json
```

The Node command validates only the mathematical reference: parameter layout, all gradient components on representative examples before and after training, and reference learning on three seeds. It executes no native audio graph.

Open <http://127.0.0.1:8765/stream-test.html> for first-update and zero-learning-rate controls, a short stream, and longer moons/circles runs. Add `?quick` to run only the three short controls. The report is posted to the server and also shown on the page. Long cases require both the numerical audit and held-out accuracy above 95%; the zero-learning-rate control requires unchanged weights.

`stream-reference.js` defines data generation and the independent numerical reference. `stream-state.js` builds the native double-buffered state and timing. `stream-engine.js` builds forward computation, gradients and recording, then audits the completed render. `stream-ui.js` draws predictions from captured weights after training; its boundary animation is visualization, not the training mechanism.

Offline recording remains a practical cost: six output channels require `6 × 4 × 128 × (6 × updates + 4)` bytes, approximately 352 MiB at 20,000 updates. Native render timings should be reported separately from graph construction, audit and visualization. Streaming removes the per-example duplication in the older batch graph; it does not make this competitive with ordinary tensor libraries.

## Earlier scaling results

Additional measurements on October 30, 2026 extend the experiment in two directions. These are single-run measurements on this machine, not stable cross-device performance promises. Native render times exclude construction and reference checking.

### Larger individual networks

`experiments/scale.html` / `experiments/scale.js` build one square-activation hidden layer with arbitrary input dimension, hidden width and parallel batch size. All parameters are trained. The synthetic regression target is quadratic, and the dataset is small; this tests arithmetic and performance rather than generalization. The benchmark combines the gradient-mean scale and learning-rate scale into one node and reserves only one quantum of delay capacity.

| Architecture | Parameters | Batch | Native nodes | Firefox, 500 updates | Reference check |
| --- | ---: | ---: | ---: | ---: | --- |
| 2→7→1 | 29 | 4 | 516 | 68 ms | Pass |
| 2→24→1 | 97 | 4 | 1,682 | 244 ms | Pass |
| 2→64→1 | 257 | 4 | 4,417 | 653 ms | Pass |
| 2→256→1 | 1,025 | 4 | 17,547 | 2.82 s | Pass |
| 16→32→1 | 577 | 8 | 13,675 | 2.34 s | Pass |
| 16→64→1 | 1,153 | 16 | 47,307 | 10.16 s | Pass |
| 2→7→1 | 29 | 64 | 5,556 | 1.06 s | Pass |

For up to 29 parameters the audit observes every weight at every update. Larger cases observe a spread of 15–17 weights, including state-bank boundaries, plus loss at every update. Their passing result is **not an exhaustive audit of all weights**. All nine Firefox cases passed; the largest observed weight-trajectory discrepancy was below 1.6e-6. A finite-difference check of the wider-network reference gradient gave maximum error 4.56e-12.

**In this original `scale.js` benchmark, Chromium portability remains unresolved beyond one bank.** The 29-parameter single-bank cases pass, but the first 33-parameter/two-bank case and every larger multi-bank case fail the numerical audit. Loss still falls, so convergence alone does not validate the implementation. Treat these larger-network measurements as Firefox results. The newer streamed experiment uses a different double-buffered synchronization construction; its progress does not retroactively validate these older benchmark runs.

Reports: [Firefox scaling](../results/scale-firefox.json), [Chromium scaling](../results/scale-chromium.json). Open `/experiments/scale.html` while running `serve.py --report scale-local.json` to repeat the suite.

### 128 independent networks in one graph

`experiments/ensemble.html` / `experiments/ensemble.js` initialize each of the 128 sample positions differently, preserving each position through the delay. This trains 128 independent five-parameter XOR networks in the original 113-node graph. It does not make one network 128 times larger.

| Measurement, 2,000 updates per network | Firefox | Chromium |
| --- | ---: | ---: |
| Native render time | 50 ms | 76.8 ms |
| JavaScript audit time, after rendering | 182 ms | 120 ms |
| Networks passing every-update audit | 128/128 | 128/128 |
| Networks reaching MSE < 1e-6 | 108/128 | 108/128 |
| Largest single-update error from captured previous weights | 6.46e-8 | 6.26e-8 |
| Largest accumulated trajectory difference from float64 reference | 2.54e-5 | 2.22e-5 |

The remaining 20 seeds are slower or stalled; numerical agreement and convergence are separate checks. All five parameters, predictions and loss are audited in every lane at every update.

Reports: [Firefox ensemble](../results/ensemble-firefox.json), [Chromium ensemble](../results/ensemble-chromium.json). Open `/experiments/ensemble.html` while running `serve.py --report ensemble-local.json` to repeat it.

### What these experiments imply

- Around 1,000 parameters are demonstrated in Firefox, not an upper bound. More demanding batches already produce tens of thousands of native nodes.
- The streamed experiment now reuses the arithmetic graph across examples and checks every parameter update; its results are documented separately above.
- Extra width in a single square-activation layer still represents a quadratic function. The streamed experiment instead uses two tanh-like hidden layers.
- In the older one-quantum-per-update graphs, offline recording consumes `4 × channels × 128 × (updates+1)` bytes. The streamed graph reduces output channels by packing weights into time slots, but uses six quanta per update.
- Multiple state banks need an independently checked synchronization construction. The new double-buffered schedule addresses this for its specific graph; neither small-model success nor falling loss establishes portability on its own.
