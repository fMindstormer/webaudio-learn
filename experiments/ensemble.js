/* 128 independent training runs, one per sample lane, in one native audio graph. */
(function (root) {
  'use strict';
  const BLOCK = 128;
  const RATE = 32768;
  const INPUTS = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const LABELS = [0, 1, 1, 0];

  function initialWeights(seed) {
    let state = seed >>> 0;
    return Array.from({ length: 5 }, () => {
      state += 0x6D2B79F5;
      let t = state;
      t = Math.imul(t ^ t >>> 15, t | 1);
      t ^= t + Math.imul(t ^ t >>> 7, t | 61);
      return Math.fround(((t ^ t >>> 14) >>> 0) / 4294967296 * 1.6 - 0.8);
    });
  }

  // Independent float64 reference; never used as an evolving graph input.
  function evaluate(weights) {
    const [a, b, bias, v, c] = weights;
    const gradient = [0, 0, 0, 0, 0];
    let loss = 0;
    const predictions = INPUTS.map(([x, y], i) => {
      const z = a * x + b * y + bias;
      const prediction = v * z * z + c;
      const error = prediction - LABELS[i];
      const d = 2 * error * v * z;
      [d * x, d * y, d, error * z * z, error].forEach((g, j) => { gradient[j] += g / 4; });
      loss += error * error / 4;
      return prediction;
    });
    return { gradient, loss, predictions };
  }

  async function train({ steps = 2000, learningRate = 0.03 } = {}) {
    if (!Number.isInteger(steps) || steps < 1 || steps > 20000) throw new Error('Invalid update count.');
    if (!Number.isFinite(learningRate) || learningRate < 0 || learningRate > 0.1) throw new Error('Invalid learning rate.');
    const context = new OfflineAudioContext(11, (steps + 1) * BLOCK, RATE);
    context.destination.channelInterpretation = 'discrete';
    const nodes = {};
    const retained = [];
    function add(node) {
      nodes[node.constructor.name] = (nodes[node.constructor.name] || 0) + 1;
      retained.push(node);
      if (!(node instanceof ChannelMergerNode) && !(node instanceof ChannelSplitterNode)) {
        node.channelCount = 1;
        node.channelCountMode = 'explicit';
        node.channelInterpretation = 'discrete';
      }
      return node;
    }
    function constant(value) {
      const node = add(context.createConstantSource());
      node.offset.value = value;
      node.start();
      return node;
    }
    function sum(...inputs) {
      if (new Set(inputs).size !== inputs.length) throw new Error('Repeated connection in sum.');
      const node = add(context.createGain());
      inputs.forEach(input => input.connect(node));
      return node;
    }
    function scale(input, factor) {
      const node = add(context.createGain());
      node.gain.value = factor;
      input.connect(node);
      return node;
    }
    function multiply(left, right) {
      const node = add(context.createGain());
      node.gain.value = 0;
      node.gain.automationRate = 'a-rate';
      left.connect(node);
      right.connect(node.gain);
      return node;
    }
    const starts = Array.from({ length: BLOCK }, (_, seed) => initialWeights(seed));
    function initializationPulse(parameter) {
      const buffer = context.createBuffer(1, BLOCK, RATE);
      const data = buffer.getChannelData(0);
      starts.forEach((weights, lane) => { data[lane] = weights[parameter]; });
      const node = add(context.createBufferSource());
      node.buffer = buffer;
      node.start();
      return node;
    }
    const memory = add(context.createDelay(1));
    memory.delayTime.value = 0;
    memory.channelCount = 5;
    const reader = add(context.createChannelSplitter(5));
    const writer = add(context.createChannelMerger(5));
    writer.connect(memory);
    memory.connect(reader);
    const weights = Array.from({ length: 5 }, (_, i) => {
      const lane = add(context.createGain());
      reader.connect(lane, i, 0);
      return sum(lane, initializationPulse(i));
    });
    const [a, b, bias, v, c] = weights;
    const predictions = [];
    const errorsSquared = [];
    const gradients = [[], [], [], [], []];
    INPUTS.forEach(([x, y], i) => {
      const inputX = constant(x);
      const inputY = constant(y);
      const target = constant(LABELS[i]);
      const z = sum(multiply(a, inputX), multiply(b, inputY), bias);
      const squared = multiply(z, z);
      const prediction = sum(multiply(v, squared), c);
      const error = sum(prediction, scale(target, -1));
      const d = scale(multiply(multiply(error, v), z), 2);
      gradients[0].push(multiply(d, inputX));
      gradients[1].push(multiply(d, inputY));
      gradients[2].push(d);
      gradients[3].push(multiply(error, squared));
      gradients[4].push(error);
      predictions.push(prediction);
      errorsSquared.push(multiply(error, error));
    });
    gradients.forEach((terms, i) => {
      const mean = scale(sum(...terms), 0.25);
      sum(weights[i], scale(mean, -learningRate)).connect(writer, 0, i);
    });
    const loss = scale(sum(...errorsSquared), 0.25);
    const output = add(context.createChannelMerger(11));
    // Preserve the audited memory-first traversal from the scalar experiment.
    memory.connect(output, 0, 0);
    [...weights, ...predictions, loss].forEach((node, i) => node.connect(output, 0, i + 1));
    output.connect(context.destination);
    const renderStart = performance.now();
    const buffer = await context.startRendering();
    const renderMs = performance.now() - renderStart;
    const channels = Array.from({ length: 10 }, (_, i) => buffer.getChannelData(i + 1));
    const auditStart = performance.now();
    const cases = starts.map((start, lane) => {
      let reference = start.slice();
      let expectedNext = start.slice();
      let referenceMaxError = 0;
      let stepMaxError = 0;
      let predictionMaxError = 0;
      let lossMaxError = 0;
      let finite = true;
      let actual;
      for (let step = 0; step <= steps; step++) {
        const offset = step * BLOCK + lane;
        actual = channels.slice(0, 5).map(data => data[offset]);
        channels.forEach(data => { if (!Number.isFinite(data[offset])) finite = false; });
        actual.forEach((weight, i) => {
          referenceMaxError = Math.max(referenceMaxError, Math.abs(weight - reference[i]));
          stepMaxError = Math.max(stepMaxError, Math.abs(weight - expectedNext[i]));
        });
        const forward = evaluate(actual);
        forward.predictions.forEach((p, i) => {
          predictionMaxError = Math.max(predictionMaxError, Math.abs(p - channels[i + 5][offset]));
        });
        lossMaxError = Math.max(lossMaxError, Math.abs(forward.loss - channels[9][offset]));
        if (step < steps) {
          const { gradient } = evaluate(reference);
          reference = reference.map((weight, i) => weight - learningRate * gradient[i]);
          expectedNext = actual.map((weight, i) => weight - learningRate * forward.gradient[i]);
        }
      }
      const finalOffset = steps * BLOCK + lane;
      const finalLoss = channels[9][finalOffset];
      return {
        seed: lane, initialWeights: start, finalWeights: actual,
        initialLoss: channels[9][lane], finalLoss,
        predictions: channels.slice(5, 9).map(data => data[finalOffset]),
        referenceFinalLoss: evaluate(reference).loss,
        referenceMaxError, stepMaxError, predictionMaxError, lossMaxError, finite,
        converged: finite && finalLoss < 1e-6,
        passed: finite && referenceMaxError < 1e-4 && stepMaxError < 2e-6
          && predictionMaxError < 1e-5 && lossMaxError < 1e-5,
      };
    });
    retained.forEach(node => node.disconnect());
    return {
      ok: cases.every(result => result.passed), steps, learningRate, lanes: BLOCK,
      nodes, nodeCount: Object.values(nodes).reduce((a, b) => a + b, 0),
      renderMs, auditMs: performance.now() - auditStart,
      convergedCount: cases.filter(result => result.converged).length,
      referenceMaxError: Math.max(...cases.map(result => result.referenceMaxError)),
      stepMaxError: Math.max(...cases.map(result => result.stepMaxError)),
      passedCount: cases.filter(result => result.passed).length,
      userAgent: navigator.userAgent, cases,
    };
  }
  root.AudioEnsemble = { train, evaluate, initialWeights };
})(globalThis);

if (typeof document !== 'undefined') {
  (async () => {
    let result;
    try { result = await AudioEnsemble.train(); }
    catch (error) { result = { ok: false, error: error.stack }; }
    document.getElementById('status').textContent = JSON.stringify(result, null, 2);
    await BrowserReports.finish(result);
  })();
}
