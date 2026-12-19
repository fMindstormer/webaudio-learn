// Deterministic synthetic instrument, probe recordings and scoring. No musical
// samples are used to fit the models or rank delay hypotheses.
(function (root) {
  'use strict';
  const rate = 32000, spacing = 125, lanes = 128, maxLag = lanes * spacing;
  const ms = lag => 1000 * lag / rate;
  const lagAt = lane => (lane + 1) * spacing;
  const teacher = (x, past) => Math.fround(Math.tanh(2.8 * x + 1.65 * past));
  function record(seed, lag, count) {
    if (!Number.isInteger(lag) || lag < 0 || lag > maxLag) throw Error('Invalid teacher delay.');
    let state = seed >>> 0;
    const dry = Float32Array.from({ length: maxLag + count }, () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return 2 * state / 4294967296 - 1;
    });
    // Keep the full pre-roll so every candidate has an equally long history.
    const wet = Float32Array.from({ length: count }, (_, i) =>
      teacher(dry[maxLag + i], dry[maxLag + i - lag]));
    return { dry, wet };
  }
  function examples({ dry, wet }, lag) {
    return Array.from(wet, (y, i) => ({ x: [dry[maxLag + i], lag ? dry[maxLag + i - lag] : 0], y }));
  }
  function problem(seed, recordings, lag) {
    const { initialWeights, order } = StreamReference.createProblem(seed);
    return { initialWeights, order, train: examples(recordings.train, lag), test: examples(recordings.test, lag),
      seed, dataset: lag ? 'echo' : 'no-memory' };
  }
  function phrase() {
    const dry = new Float32Array(3.5 * rate);
    for (const [i, midi] of [57,64,69,72,71,64,62,57].entries()) {
      const offset = i * rate * .375, hz = 440 * 2 ** ((midi - 69) / 12);
      for (let j = 0; j < rate * .52; j++) {
        const t = j / rate, a = 2 * Math.PI * hz * t;
        dry[offset+j] += [.78,.53,.62,.71,.68,.53,.61,.75][i] * (1 - Math.exp(-t*650)) * Math.exp(-t*14) *
          (Math.sin(a) + .2*Math.sin(2*a)*Math.exp(-7*t) + .095*Math.sin(3*a)*Math.exp(-16*t)) * Math.min(1,(.52-t)/.02);
      }
    }
    return dry;
  }
  function relativeError(samples, target) {
    if (samples.length !== target.length) throw Error('Mismatched signal lengths.');
    let energy = 0, residual = 0;
    for (let i = 0; i < samples.length; i++) {
      residual += (samples[i] - target[i]) ** 2;
      energy += target[i] ** 2;
    }
    const ratio = Math.sqrt(residual / energy);
    if (!Number.isFinite(ratio)) throw Error('Invalid signal energy.');
    return ratio;
  }
  root.EchoData = { rate, spacing, lanes, maxLag, ms, lagAt, teacher, record, problem, phrase, relativeError };
  if (typeof module !== 'undefined') module.exports = root.EchoData;
})(globalThis);
