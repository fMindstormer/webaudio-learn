# Learn an echo

The [listening experiment](../echo.html) uses the same two-input, 337-parameter architecture as the two-moons classifier. This time the output is one audio sample. The aim is to learn a delayed, distorted copy of an input from paired dry and processed recordings.

Run `python3 serve.py` from the repository root and open [the demo](http://127.0.0.1:8765/echo.html). On load, the browser renders the comparison from saved model weights and checks every output sample. Playback begins on request. **Try a hidden delay** runs a fresh short search. **Retrain both models** repeats the original search, fits both networks and updates the clips and downloads.

The recorded search and model pair retain their original `0.2.0-dev` source fingerprint. Version 0.2.0 fills the playback buffer before assigning it to an audio source for Firefox compatibility. The numerical checks replay the original models and compare the output samples with the stored WAV.

## Listening test

[The 16-second WAV](../assets/echo-comparison.wav) contains four 3.5-second excerpts, each followed by half a second of silence. Every excerpt has the same gain and short edge fades. The first is a synthetic plucked phrase which never enters training or validation.

| Start | Signal | Relative waveform error |
| --- | --- | ---: |
| 0 s | Dry input | — |
| 4 s | Target echo with soft clipping | — |
| 8 s | Neural copy with the estimated delay | 2.57% |
| 12 s | Separately trained network without a delayed input | 63.65% |

The metric is the RMS of the difference divided by the RMS of the target over all 112,000 samples, before playback gain and fades. It measures waveform agreement. It cannot establish perceptual indistinguishability. These values come from one melody, one initialization and one effect setting in [headless Chromium 156](../results/echo-chromium.json).

## Finding the delay

The synthetic target is `tanh(2.8 x[t] + 1.65 x[t−d])`. The default delay is 6,000 samples at 32 kHz, or 187.5 ms. The target generator creates paired recordings using deterministic broadband noise. The search receives only these dry and processed arrays. A pre-roll of 16,000 samples provides a complete history for every candidate.

In [the search graph](../echo-search.js), sample position j of a 128-sample render quantum carries a separate linear predictor with delay 125 × (j + 1) samples. Delays range from 3.90625 to 500 ms. JavaScript packs the current sample, 128 candidate past samples and target into input buffers. A single native graph trains the two coefficients per lane by stochastic gradient descent on half squared error. A shared two-channel feedback delay preserves the 128 independent states. Each starts at zero.

After 2,048 updates at learning rate 0.035, a zero learning rate holds every coefficient fixed over 1,024 new validation examples. JavaScript then checks every native prediction and coefficient update against the scalar recurrence, checks zero drift during validation and ranks the native predictions by relative RMS error. This model only selects the delay. Its errors are measured on noise and are separate from the neural network's errors on music.

On initial probes, no-echo and off-grid signals had nearly tied scores. We chose to return no match when the best two errors differ by less than 0.05. This is an empirical threshold specific to this test. The subsequent [160-case sweep](../results/echo-sweep-chromium.json) uses separate seeds.

| Probe | Result |
| --- | ---: |
| One test at each candidate delay | 128/128 exact matches |
| No separate echo (zero delay) | 16/16 no clear match |
| Delay 17 samples beyond a grid point | 16/16 no clear match |

The smallest on-grid gap was 16.88 percentage points. The largest control gap was below 0.063 percentage points. Off-grid noise need not correlate with the nearest candidate. The search does not estimate arbitrary continuous delays. Real recordings, multiple echoes and unknown filtering remain untested.

## Training and playback

The winning tap supplies the second feature for a new noise recording. Two separate 2 → 16 → 16 → 1 networks receive identical initialization, training order, targets and 256 examples. For the control we replace the second feature with zero in both training and inference. Both networks train for 20,000 updates at learning rate 0.02. The input records and target formula are in [echo-data.js](../echo-data.js).

The existing [stream trainer](../stream-engine.js) accepts a regression problem with continuous targets. The original audio arithmetic, double buffering and [six-phase numerical audit](EXPERIMENTS.md) are shared. Each render checks all 6,740,000 parameter updates. The two runs took approximately 161 and 164 seconds of native rendering on the test machine. Their largest single-update deviations were below 7 × 10⁻⁸. Each render uses about 352 MiB for audit output.

After training, JavaScript transfers the captured weights into a separate [native inference graph](../echo-engine.js). The target and copy have independent DelayNodes. Fixed gains, summed connections and WaveShaperNodes produce each output sample. JavaScript checks the rendered samples against the scalar reference, with maximum absolute difference below 1.4 × 10⁻⁶ across all three processed signals. No JavaScript callback computes training updates or audio samples during the native renders. The search, fitting and listening stages use separate renders with JavaScript coordination between them.

## Reproduction

- Open [echo-test.html](http://127.0.0.1:8765/echo-test.html) for the deterministic native delay sweep and a downloadable JSON report. The local server also saves it to the configured report filename.
- Retrain on the listening page for the full native experiment. The JSON download includes the settings, search coefficients and scores, final weights, checks, browser identity and source fingerprint.
- Run `npm test` for local consistency checks. These independently recompute the default search fits and scores, compare the final weights to reference training, validate the sweep summaries, and compare the WAV to reference inference within one PCM unit. They do not run Web Audio.

The saved experiment was verified in Chromium. The earlier Firefox classifier results do not establish compatibility for the echo graph.
