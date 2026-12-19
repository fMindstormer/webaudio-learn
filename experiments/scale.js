/* Scaling experiment: a wider square-activation network, native training only. */
(function () {
  const { Graph, BLOCK, RATE } = AudioLearner;
  function rng(seed) {
    let s = seed >>> 0;
    return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
  }
  function problem(d, h, batch) {
    const random = rng(42);
    const weights = [];
    for (let j = 0; j < h; j++) {
      for (let k = 0; k < d; k++) weights.push(Math.fround((random() * 2 - 1) / Math.sqrt(d)));
      weights.push(Math.fround((random() * 2 - 1) * .1));
    }
    for (let j = 0; j < h; j++) weights.push(Math.fround((random() * 2 - 1) * .5 / Math.sqrt(h)));
    weights.push(0);
    const data = Array.from({ length: batch }, () => {
      const x = Array.from({ length: d }, () => Math.fround(random() * 2 - 1));
      const z = x.reduce((sum, v, i) => sum + v * (i % 2 ? -1 : 1), 0) / Math.sqrt(d);
      return { x, y: Math.fround(.3 * z * z - .1) };
    });
    return { weights, data };
  }
  function reference(w, data, d, h) {
    const outStart = h * (d + 1);
    const grad = new Float64Array(w.length);
    let loss = 0;
    for (const { x, y } of data) {
      const z = Array.from({ length: h }, (_, j) => {
        let s = w[j * (d + 1) + d];
        for (let k = 0; k < d; k++) s += w[j * (d + 1) + k] * x[k];
        return s;
      });
      let prediction = w.at(-1);
      for (let j = 0; j < h; j++) prediction += w[outStart + j] * z[j] * z[j];
      const e = prediction - y;
      loss += e * e / data.length;
      grad[grad.length - 1] += e / data.length;
      for (let j = 0; j < h; j++) {
        const dz = 2 * e * w[outStart + j] * z[j] / data.length;
        for (let k = 0; k < d; k++) grad[j * (d + 1) + k] += dz * x[k];
        grad[j * (d + 1) + d] += dz;
        grad[outStart + j] += e * z[j] * z[j] / data.length;
      }
    }
    return { grad, loss };
  }
  function trigger(graph, nodes) {
    if (nodes.length === 1) return nodes[0];
    const next = [];
    for (let i = 0; i < nodes.length; i += 32) {
      const group = nodes.slice(i, i + 32);
      const merger = graph.add(graph.context.createChannelMerger(group.length));
      group.forEach((node, j) => node.connect(merger, 0, j));
      next.push(merger);
    }
    return next.length === 1 ? next[0] : trigger(graph, next);
  }
  async function run({ d = 2, h = 1, batch = 4, steps = 500, rate = .03, bankSize = 32, name }) {
    const began = performance.now();
    const { weights: initial, data } = problem(d, h, batch);
    const p = initial.length, outStart = h * (d + 1);
    // Observe every parameter for small models, a spread including bank boundaries otherwise.
    const observed = p <= 29 ? Array.from({ length: p }, (_, i) => i)
      : [...new Set([0, 1, 30, 31, 32, 33, p - 1, ...Array.from({ length: 12 }, (_, i) => Math.floor(i * (p - 1) / 11))])].filter(i => i < p);
    const context = new OfflineAudioContext(observed.length + 2, (steps + 1) * BLOCK, RATE);
    context.destination.channelInterpretation = 'discrete';
    const g = new Graph(context), banks = [], w = [], writers = [];
    for (let base = 0; base < p; base += bankSize) {
      const n = Math.min(bankSize, p - base);
      // Reserve only one quantum, rather than a full second of delay capacity.
      const memory = g.add(context.createDelay(BLOCK / RATE));
      memory.delayTime.value = 0;
      memory.channelCount = n;
      const split = g.add(context.createChannelSplitter(n));
      const merge = g.add(context.createChannelMerger(n));
      merge.connect(memory); memory.connect(split); banks.push(memory); writers.push(merge);
      for (let j = 0; j < n; j++) {
        const lane = g.add(context.createGain()); split.connect(lane, j, 0);
        w.push(g.sum(lane, g.pulse(initial[base + j])));
      }
    }
    const gradients = Array.from({ length: p }, () => []), losses = [];
    for (const { x, y } of data) {
      const input = x.map(value => g.constant(value));
      const target = g.constant(y), z = [], squares = [], outputTerms = [];
      for (let j = 0; j < h; j++) {
        const terms = input.map((node, k) => g.multiply(w[j * (d + 1) + k], node));
        terms.push(w[j * (d + 1) + d]);
        z.push(g.sum(...terms)); squares.push(g.multiply(z[j], z[j]));
        outputTerms.push(g.multiply(w[outStart + j], squares[j]));
      }
      const prediction = g.sum(...outputTerms, w.at(-1));
      const e = g.sum(prediction, g.scale(target, -1)); losses.push(g.multiply(e, e));
      gradients[p - 1].push(e);
      for (let j = 0; j < h; j++) {
        const dz = g.scale(g.multiply(g.multiply(e, w[outStart + j]), z[j]), 2);
        for (let k = 0; k < d; k++) gradients[j * (d + 1) + k].push(g.multiply(dz, input[k]));
        gradients[j * (d + 1) + d].push(dz);
        gradients[outStart + j].push(g.multiply(e, squares[j]));
      }
    }
    gradients.forEach((terms, i) => {
      const next = g.sum(w[i], g.scale(g.sum(...terms), -rate / batch));
      next.connect(writers[Math.floor(i / bankSize)], 0, i % bankSize);
    });
    const loss = g.scale(g.sum(...losses), 1 / batch);
    const output = g.add(context.createChannelMerger(observed.length + 2));
    trigger(g, banks).connect(output, 0, 0);
    observed.forEach((index, j) => w[index].connect(output, 0, j + 1));
    loss.connect(output, 0, observed.length + 1); output.connect(context.destination);
    const buildMs = performance.now() - began;
    const renderStart = performance.now(), audio = await context.startRendering();
    const renderMs = performance.now() - renderStart;
    const signals = observed.map((_, j) => audio.getChannelData(j + 1));
    const lossSignal = audio.getChannelData(observed.length + 1);
    let ref = initial.slice(), referenceMaxError = 0, lossMaxError = 0, firstUpdateMaxError = 0, blockMaxSpread = 0;
    for (let step = 0; step <= steps; step++) {
      const offset = step * BLOCK, r = reference(ref, data, d, h);
      signals.forEach((signal, j) => {
        const difference = Math.abs(signal[offset] - ref[observed[j]]);
        referenceMaxError = Math.max(referenceMaxError, difference);
        if (step === 1) firstUpdateMaxError = Math.max(firstUpdateMaxError, difference);
        for (let lane = 1; lane < BLOCK; lane++) blockMaxSpread = Math.max(blockMaxSpread, Math.abs(signal[offset + lane] - signal[offset]));
      });
      lossMaxError = Math.max(lossMaxError, Math.abs(lossSignal[offset] - r.loss));
      if (step < steps) ref = ref.map((v, i) => v - rate * r.grad[i]);
    }
    const counts = g.nodes, nodes = Object.values(counts).reduce((a, b) => a + b, 0);
    const result = { name, d, h, batch, steps, rate, parameters: p, banks: banks.length, bankSize,
      nodes, nodeTypes: counts, buildMs, renderMs, totalMs: performance.now() - began,
      initialLoss: lossSignal[0], finalLoss: lossSignal[steps * BLOCK], referenceFinalLoss: reference(ref, data, d, h).loss,
      referenceMaxError, firstUpdateMaxError, lossMaxError, blockMaxSpread,
      observedParameters: observed.length, allParametersObserved: observed.length === p,
      recordedMiB: audio.numberOfChannels * audio.length * 4 / 1048576,
      passed: referenceMaxError < 1e-4 && firstUpdateMaxError < 2e-6 && lossMaxError < 1e-5 && blockMaxSpread === 0,
      userAgent: navigator.userAgent };
    g.keepAlive.forEach(node => node.disconnect());
    return result;
  }
  globalThis.AudioScale = { run, reference, problem };
})();
