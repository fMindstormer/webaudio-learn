# Audio / Learn 0.2.0 — Hear a browser learn an echo

What happens if each sample in a block of audio represents a different neuron? In Audio / Learn, a browser trains 128 of them in parallel. Native audio nodes perform the gradient updates. A feedback delay carries the weights from one block to the next.

## Listen

**[Try the live demo](https://fmindstormer.github.io/webaudio-learn/)** · [Hear the error disappear](https://fmindstormer.github.io/webaudio-learn/assets/hear-the-error.wav)

To run locally, start `python3 serve.py` from the extracted folder and open `http://127.0.0.1:8765/` in Chromium or Firefox. No build or package installation is required.

- **Hear it learn** plays the target, an early copy and the trained copy on a melody held out of training.
- **Hear the error disappear** plays the difference at four checkpoints. The volume stays fixed as the two signals nearly cancel.
- **Try the harder mix** introduces an effect the neuron cannot fully reproduce. Switch instruments, load a short local clip or export the comparison as a WAV.

## What the results show

On the default melody, relative waveform error fell from 79.95% to 0.10%. With 32% dry signal bypassing the distortion, 8.55% remained. Without an echo, the model matched the signal within 0.01% but could not identify a delay.

The default model assumes the shape of the effect and learns two gains per candidate delay. A separate 337-parameter network also learns the distortion. The two-moons classifier and five-parameter XOR example remain available.

## Verification

Chromium 156 and Firefox 157 each passed 128 on-grid trials, 32 negative controls and six musical cases. WebKit 26.5 passed the listening walkthrough but intermittently changed weights during a longer sweep. Failed renders are rejected. The diagnostic and passing reports are included.

Run `npm test` with Node 22 or newer for independent numerical and audio checks. Open `studio-test.html` on the local server for fresh native training. The results apply to this synthetic experiment and these browser builds.
