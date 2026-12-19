// One 128-sample quantum = one example for each of 128 two-tap linear
// predictors. Each lane is a distinct lag. Only dry and wet audio enter here.
(function (root) {
  'use strict';
  const D = EchoData, { Graph, BLOCK, RATE } = AudioLearner;
  async function search(train, validation) {
    const steps = train.wet.length, total = steps + validation.wet.length;
    const ctx = new OfflineAudioContext(4, total * BLOCK, RATE);
    ctx.destination.channelInterpretation = 'discrete';
    const g = new Graph(ctx);
    function stream(get) {
      const buffer = ctx.createBuffer(1, total * BLOCK, RATE);
      const samples = buffer.getChannelData(0);
      for (let t = 0; t < total; t++) {
        const set = t < steps ? train : validation;
        const index = t < steps ? t : t - steps;
        for (let j = 0; j < BLOCK; j++) samples[t*BLOCK+j] = get(set, index, j, t);
      }
      const source = g.add(ctx.createBufferSource());
      source.buffer = buffer; source.start(); return source;
    }
    const x = stream((set,i) => set.dry[D.maxLag+i]);
    const past = stream((set,i,j) => set.dry[D.maxLag+i-D.lagAt(j)]);
    const y = stream((set,i) => set.wet[i]);
    const eta = .035;
    const rate = stream((set,i,j,t) => t < steps ? -eta : 0);
    const delay = g.memory(); delay.channelCount = 2;
    const reader = g.add(ctx.createChannelSplitter(2)), writer = g.add(ctx.createChannelMerger(2));
    writer.connect(delay); delay.connect(reader);
    const weights = [0,1].map(i => {
      const tap = g.add(ctx.createGain()); reader.connect(tap, i); return tap;
    });
    const prediction = g.sum(g.multiply(x, weights[0]), g.multiply(past, weights[1]));
    const change = g.multiply(g.sum(prediction, g.scale(y, -1)), rate);
    [x, past].forEach((feature, i) =>
      g.sum(weights[i], g.multiply(change, feature)).connect(writer, 0, i));
    const out = g.add(ctx.createChannelMerger(4));
    [delay, ...weights, prediction].forEach((node, i) => node.connect(out, 0, i));
    out.connect(ctx.destination);
    const start = performance.now();
    const buffer = await ctx.startRendering();
    const renderMs = performance.now() - start;
    const [a,b,p] = [1,2,3].map(c => buffer.getChannelData(c));
    const errors = Array(BLOCK).fill(0), coefficients = [];
    let updateMax = 0, predictionMax = 0, drift = 0, energy = 0;
    for (let t = 0; t < total; t++) {
      const set = t < steps ? train : validation, i = t < steps ? t : t-steps;
      const now = set.dry[D.maxLag+i], target = set.wet[i];
      if (t >= steps) energy += target ** 2;
      for (let j = 0; j < BLOCK; j++) {
        const k = t*BLOCK+j, old = set.dry[D.maxLag+i-D.lagAt(j)];
        const expected = a[k]*now + b[k]*old;
        predictionMax = Math.max(predictionMax, Math.abs(p[k]-expected));
        if (t === 0) updateMax = Math.max(updateMax, Math.abs(a[k]), Math.abs(b[k]));
        if (t < steps) {
          const delta = eta*(expected-target);
          updateMax = Math.max(updateMax, Math.abs(a[k+BLOCK]-(a[k]-delta*now)),
            Math.abs(b[k+BLOCK]-(b[k]-delta*old)));
        } else {
          if (t === steps) coefficients.push([a[k], b[k]]);
          drift = Math.max(drift, Math.abs(a[k]-coefficients[j][0]), Math.abs(b[k]-coefficients[j][1]));
          errors[j] += (p[k]-target)**2;
        }
      }
    }
    g.keepAlive.forEach(node => node.disconnect());
    const scores = errors.map(v => Math.sqrt(v/energy));
    const best = scores.indexOf(Math.min(...scores));
    const passed = predictionMax < 3e-6 && updateMax < 3e-6 && drift === 0 && scores.every(Number.isFinite);
    return { passed, steps, validationSamples: total-steps, eta, scores, coefficients, lag: D.lagAt(best),
      updateMax, predictionMax, drift, renderMs, auditedUpdates: 2*BLOCK*steps, nodes: g.nodes };
  }
  root.EchoSearch = { search };
})(globalThis);
