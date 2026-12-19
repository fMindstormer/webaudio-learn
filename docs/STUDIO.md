# How the live echo works

Open [the listening lab](http://127.0.0.1:8765/) after running `python3 serve.py`. The audio renderer trains the candidates as the page opens. Only a user action starts sound. [The recorded tour](../assets/hear-it-learn.wav) plays the target at 0 seconds, the eight-update copy at 4 seconds and the 4,096-update copy at 8 seconds.

[Hear the error disappear](../assets/hear-the-error.wav) plays the signed difference between target and copy. The four phrases start at 0, 4, 8 and 12 seconds. All use the same playback gain. The last phrase is deliberately very quiet.

## One render, 128 hypotheses

![Position 48 of the audio block tests 187.5 ms. A feedback delay preserves the weights for the next example.](../assets/audio-graph.svg)

JavaScript synthesizes two pairs of dry and processed noise recordings. The target is a soft-clipped echo. The hidden delay is 6,000 samples at 32 kHz by default.

```text
target[t] = tanh(2.8 × dry[t] + 1.65 × dry[t − 6000])
```

The trainer receives the two recordings without those settings. Each sample position in a block of 128 audio samples represents one candidate delay. The candidates are 125, 250, …, 16,000 samples, spaced 3.90625 ms apart. These delays refer to the original recordings. The packed training buffers use samples as parallel arithmetic lanes.

Every neuron starts from zero. For its current and delayed inputs x and y, it computes the following recurrence.

```text
p = tanh(a × x + b × y)
d = 0.18 × (target − p) × (1 − p²)
a ← a + d × x
b ← b + d × y
```

The [native graph](../studio-engine.js) uses a WaveShaperNode to interpolate a tanh table, GainNodes for products and sums, and a shared two-channel feedback delay for the weights. It uses the analytic tanh derivative evaluated at the approximate output. After 4,096 training examples, a zero learning rate freezes the gains for 1,024 independent validation examples.

JavaScript reads the completed render, checks 1,048,576 individual weight updates and verifies predictions and zero validation drift. It ranks candidates by relative RMS error on validation noise. When the top two errors differ by less than five percentage points, the experiment reports no clear match. This heuristic comes from the earlier [deep echo experiment](ECHO.md).

The [listening graph](../studio-audio.js) applies the winning delay and six captured weight pairs to a separate instrument recording. Choosing a previous step replays the eventual winner at that step. The winner is chosen using final validation scores. The listening graph starts separate copies of the input at the chosen sample offsets, uses an independent target path and checks every processed sample against a scalar calculation.

## What to listen for

Press **Hear the error disappear** to compare the residual at 8, 128, 512 and 4,096 updates. After the tour, **Try the harder mix** repeats it with 32% dry signal. On harder targets the tour button reads **Hear what remains**.

Turn on **Loop**, play **Difference** and move the slider from 8 to 4,096. All copies share a playback clock. Switching stages crossfades between them while preserving the position in the phrase. The residual is target minus copy at the same gain as the other tracks. Near silence indicates a close waveform match.

| Updates | Plucks | Keys |
| ---: | ---: | ---: |
| 8 | 79.95% | 81.05% |
| 32 | 57.24% | 59.28% |
| 128 | 33.92% | 35.81% |
| 512 | 12.91% | 14.07% |
| 2,048 | 1.45% | 1.58% |
| 4,096 | 0.10% | 0.11% |

These are measured relative waveform errors on two synthetic musical phrases in [Chromium 156](../results/studio-chromium.json). The denominator is the RMS of the target. No playback gain or listening fades are included. The learned gains for the default run were about 2.796 and 1.648. This is an intentionally matched model with just two unknown gains per delay.

The harder target mixes 32% of the dry signal with 68% of the clipped echo. One tanh neuron cannot in general express that sum. The final pluck error rose to **8.55%**. Moving the delay 17 samples off the grid gave **62.79%** and no clear match. Removing the echo also gave no clear delay match, even though the best model copied that signal to within 0.01%. A good reconstruction can coexist with an unidentifiable delay.

For a less constrained nonlinear mapping, the [337-parameter experiment](../echo.html) learns the distortion with two hidden layers. It uses a separate delay search and takes minutes to retrain. The small and deep models use different assumptions and training data.

## Reproduce

- Open [the native test page](http://127.0.0.1:8765/studio-test.html) to run the delay sweep and six musical cases. Chromium 156 and [Firefox 157](../results/studio-firefox.json) each found all 128 on-grid delays and returned no clear match for 16 no-echo and 16 off-grid controls. Each on-grid delay was tested once with the default gains. This is a controlled synthetic test.
- Run `npm test` for the independent numerical replay and saved-artifact checks. It does not execute Web Audio.
- The listening page accepts audio files up to 12 MiB and uses the first three seconds, mixed to mono, faded and peak-normalized. Decoding and playback happen locally. The measurements export excludes audio and filenames. A WAV export includes the selected input, target, copy and residual, starting at 0, 4, 8 and 12 seconds.
- Both guided tours, loop switching, the four target modes and measurement export were exercised in headless Chromium 156, Firefox 157 and Playwright WebKit 26.5. The [WebKit sweep](../diagnostics/studio-webkit.json) detected changed weights during validation. Repeated runs stopped at different cases. Use Chromium or Firefox for the full experiment. Safari itself was not tested.
- If a render fails its numerical check, the studio disables playback of that result and offers a recorded comparison. Downloaded JSON includes the source fingerprint and the time the listening render completed. The file contains no audio samples.
