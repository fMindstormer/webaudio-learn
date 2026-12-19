/* Native reconstruction and replay. Training uses the existing streamed SGD
   graph; inference is a separate, fixed feed-forward audio effect. */
(function (root) {
  'use strict';
  const D = EchoData, R = StreamReference;
  const defaults = { lag: 6000, searchSeed: 919, trainSeed: 79421, testSeed: 92214,
    seed: 1, steps: 20000, learningRate: .02 };
  function decision(run) {
    if (!run.passed) throw Error('The native search failed its numerical audit.');
    const [first, second] = run.scores.slice().sort((a,b) => a-b);
    // Empirical separation rule for this synthetic probe, not a statistical test.
    return { found: second-first >= .05 ? run.lag : null, first, second, gap: second-first };
  }
  async function discover(lag, seed) {
    const train = D.record(seed, lag, 2048), validation = D.record(seed+1, lag, 1024);
    return EchoSearch.search(train, validation);
  }
  async function fit(config, found, report) {
    const recordings = { train: D.record(config.trainSeed, config.lag, 256),
      test: D.record(config.testSeed, config.lag, 1024) };
    const models = [];
    for (const lag of [found, 0]) {
      const regressionProblem = D.problem(config.seed, recordings, lag);
      const run = await StreamAudio.train({ dataset: regressionProblem.dataset, regressionProblem,
        seed: config.seed, steps: config.steps, learningRate: config.learningRate,
        onProgress: text => report((lag ? 'With memory · ' : 'Without memory · ') + text) });
      if (!run.passed) throw Error('A training update failed the numerical audit.');
      const { snapshots, trainData, testData, ...summary } = run;
      models.push({ lag, ...summary });
    }
    return models;
  }
  function nonlinear(g, input, curve, range) {
    const node = g.add(g.context.createWaveShaper());
    node.curve = curve;
    node.oversample = 'none';
    g.scale(input, 1/range).connect(node);
    return node;
  }
  function network(g, now, old, weights) {
    if (weights.length !== R.parameterCount || !weights.every(Number.isFinite)) throw Error('Missing or invalid model weights.');
    const curves = R.makeCurves();
    let inputs = [now, old];
    for (const [layer, units] of R.layout.entries()) {
      inputs = units.map(unit => {
        const terms = inputs.map((node,j) => g.scale(node, weights[unit.offset+j]));
        const sum = g.sum(...terms, g.constant(weights[unit.bias]));
        return layer === R.layout.length-1 ? sum : nonlinear(g, sum, curves.activation, curves.range);
      });
    }
    return inputs[0];
  }
  async function render(config, models) {
    const [model, ablation] = models;
    if (!model.passed || !ablation.passed || !model.lag || ablation.lag !== 0) throw Error('Unverified model pair.');
    const dry = D.phrase();
    const ctx = new OfflineAudioContext(3, dry.length, D.rate);
    ctx.destination.channelInterpretation = 'discrete';
    const g = new AudioLearner.Graph(ctx);
    const input = g.add(ctx.createBufferSource());
    const phrase = ctx.createBuffer(1, dry.length, D.rate);
    phrase.copyToChannel(dry, 0);
    input.buffer = phrase;
    function delayed(lag) {
      const node = g.add(ctx.createDelay(1));
      node.delayTime.value = lag/D.rate; input.connect(node); return node;
    }
    // The teacher and the fitted model receive independent delay nodes. Only
    // the teacher gets the true lag. The ablation's second input is silent.
    const curve = Float32Array.from({ length: 65537 }, (_,i) => Math.tanh(5*(i/32768-1)));
    const target = nonlinear(g, g.sum(g.scale(input,2.8), g.scale(delayed(config.lag),1.65)), curve,5);
    const learned = network(g,input,delayed(model.lag),model.finalWeights);
    const control = network(g,input,g.constant(0),ablation.finalWeights);
    const output = g.add(ctx.createChannelMerger(3));
    [target,learned,control].forEach((node,i) => node.connect(output,0,i));
    output.connect(ctx.destination); input.start();
    const start = performance.now();
    const buffer = await ctx.startRendering();
    const renderMs = performance.now()-start;
    const clips = [dry,...[0,1,2].map(i => buffer.getChannelData(i).slice())];
    g.keepAlive.forEach(node => node.disconnect());
    const peaks = [0,0,0];
    for (let i = 0; i < dry.length; i++) {
      const x = dry[i];
      const reference = [D.teacher(x,dry[i-config.lag] ?? 0),
        R.forward(model.finalWeights,[x,dry[i-model.lag] ?? 0]).prediction,
        R.forward(ablation.finalWeights,[x,0]).prediction];
      for (let j = 0; j < 3; j++) peaks[j] = Math.max(peaks[j], Math.abs(clips[j+1][i]-reference[j]));
    }
    if (!peaks.every(value => value < 5e-5)) throw Error('Native inference disagrees with the reference. Maxima ' + peaks.join(', '));
    return { clips, audit: { samples: dry.length, renderMs, maxSampleErrors: peaks,
      learnedError: D.relativeError(clips[2],clips[1]), controlError: D.relativeError(clips[3],clips[1]) } };
  }
  // Each excerpt receives the same gain and edge fades. Scores always use raw samples.
  function listeningCopy(clip) {
    return clip.map((value,i) => {
      const v = .55*value*Math.min(1,i/80,(clip.length-1-i)/320);
      if (!Number.isFinite(v) || Math.abs(v) > 1) throw Error('Unsafe preview level.');
      return v;
    });
  }
  function wave(clips) {
    const frames = 4*D.rate*clips.length;
    const bytes = new ArrayBuffer(44+frames*2), view = new DataView(bytes);
    function text(offset, s) { for(let i=0;i<s.length;i++) view.setUint8(offset+i,s.charCodeAt(i)); }
    text(0,'RIFF'); view.setUint32(4,bytes.byteLength-8,true); text(8,'WAVEfmt ');
    view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
    view.setUint32(24,D.rate,true); view.setUint32(28,D.rate*2,true);
    view.setUint16(32,2,true); view.setUint16(34,16,true); text(36,'data'); view.setUint32(40,frames*2,true);
    clips.forEach((clip,k) => listeningCopy(clip).forEach((value,i) =>
      view.setInt16(44+2*(k*4*D.rate+i),Math.round(value*32767),true)));
    return bytes;
  }
  root.EchoEngine = { defaults, decision, discover, fit, render, listeningCopy, wave };
})(globalThis);
