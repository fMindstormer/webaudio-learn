/* Native Web Audio training. JavaScript builds the graph and audits its output. */
(function (root) {
  'use strict';
  const BLOCK = 128;
  const RATE = 32768;
  const INPUTS = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const f = Math.fround;

  function initialWeights(seed) {
    let state = seed >>> 0;
    return Array.from({ length: 5 }, () => {
      state += 0x6D2B79F5;
      let t = state;
      t = Math.imul(t ^ t >>> 15, t | 1);
      t ^= t + Math.imul(t ^ t >>> 7, t | 61);
      return f(((t ^ t >>> 14) >>> 0) / 4294967296 * 1.6 - 0.8);
    });
  }

  // Independent scalar reference, never used to populate any evolving audio input.
  function evaluate(weights, labels) {
    const [a, b, bias, v, c] = weights;
    const gradient = [0, 0, 0, 0, 0];
    let loss = 0;
    const predictions = INPUTS.map(([x, y], i) => {
      const z = a * x + b * y + bias;
      const prediction = v * z * z + c;
      const e = prediction - labels[i];
      const d = 2 * e * v * z;
      const terms = [d * x, d * y, d, e * z * z, e];
      terms.forEach((term, j) => { gradient[j] += term / 4; });
      loss += e * e / 4;
      return prediction;
    });
    return { gradient, loss, predictions };
  }

  class Graph {
    constructor(context) {
      this.context = context;
      this.nodes = {};
      this.keepAlive = [];
    }
    add(node) {
      const name = node.constructor.name;
      this.nodes[name] = (this.nodes[name] || 0) + 1;
      this.keepAlive.push(node);
      if (!(node instanceof ChannelMergerNode) && !(node instanceof ChannelSplitterNode)) {
        node.channelCount = 1;
        node.channelCountMode = 'explicit';
        node.channelInterpretation = 'discrete';
      }
      return node;
    }
    constant(value) {
      const node = this.add(this.context.createConstantSource());
      node.offset.value = value;
      node.start();
      return node;
    }
    pulse(value) {
      const buffer = this.context.createBuffer(1, BLOCK, RATE);
      buffer.getChannelData(0).fill(value);
      const node = this.add(this.context.createBufferSource());
      node.buffer = buffer;
      node.start();
      return node;
    }
    sum(...inputs) {
      if (new Set(inputs).size !== inputs.length) {
        throw new Error('Duplicate native connections do not add twice; use a scale node.');
      }
      const node = this.add(this.context.createGain());
      inputs.forEach(input => input.connect(node));
      return node;
    }
    scale(input, value) {
      const node = this.add(this.context.createGain());
      node.gain.value = value;
      input.connect(node);
      return node;
    }
    multiply(left, right) {
      const node = this.add(this.context.createGain());
      node.gain.value = 0; // AudioParam inputs add to the intrinsic parameter value.
      node.gain.automationRate = 'a-rate';
      left.connect(node);
      right.connect(node.gain);
      return node;
    }
    memory() {
      const node = this.add(this.context.createDelay(1));
      node.delayTime.value = 0; // Cyclic delays must retain at least one render quantum.
      return node;
    }
  }

  async function train(options = {}) {
    const steps = options.steps ?? 5000;
    const learningRate = options.learningRate ?? 0.03;
    const seed = options.seed ?? 1;
    const labels = (options.labels ?? [0, 1, 1, 0]).map(f);
    const start = (options.initialWeights ?? initialWeights(seed)).map(f);
    if (!Number.isInteger(steps) || steps < 1 || steps > 20000) throw new Error('Steps must be 1–20000.');
    if (!Number.isFinite(learningRate) || learningRate < 0 || learningRate > 0.1) throw new Error('Learning rate must be 0–0.1.');
    if (labels.length !== 4 || !labels.every(Number.isFinite)) throw new Error('Supply four finite labels.');
    if (start.length !== 5 || !start.every(Number.isFinite)) throw new Error('Supply five finite initial weights.');
    if (!root.OfflineAudioContext) throw new Error('This browser does not support OfflineAudioContext.');

    const context = new OfflineAudioContext(11, (steps + 1) * BLOCK, RATE);
    context.destination.channelInterpretation = 'discrete';
    const graph = new Graph(context);
    // Keep all weights in one delay so readers share one snapshot of the state.
    const memory = graph.memory();
    memory.channelCount = 5;
    const reader = graph.add(context.createChannelSplitter(5));
    const writer = graph.add(context.createChannelMerger(5));
    writer.connect(memory);
    memory.connect(reader);
    const delays = start.map((_, i) => {
      const lane = graph.add(context.createGain());
      reader.connect(lane, i, 0);
      return lane;
    });
    // The initialization pulse is visible immediately, before the first gradient.
    const weights = start.map((value, i) => graph.sum(delays[i], graph.pulse(value)));
    const [a, b, bias, v, c] = weights;
    const predictions = [];
    const errorsSquared = [];
    const gradients = [[], [], [], [], []];

    INPUTS.forEach(([x, y], i) => {
      const inputX = graph.constant(x);
      const inputY = graph.constant(y);
      const target = graph.constant(labels[i]);
      const z = graph.sum(graph.multiply(a, inputX), graph.multiply(b, inputY), bias);
      const squared = graph.multiply(z, z);
      const prediction = graph.sum(graph.multiply(v, squared), c);
      const error = graph.sum(prediction, graph.scale(target, -1));
      const hiddenDerivative = graph.scale(graph.multiply(graph.multiply(error, v), z), 2);
      gradients[0].push(graph.multiply(hiddenDerivative, inputX));
      gradients[1].push(graph.multiply(hiddenDerivative, inputY));
      gradients[2].push(hiddenDerivative);
      gradients[3].push(graph.multiply(error, squared));
      gradients[4].push(error);
      predictions.push(prediction);
      errorsSquared.push(graph.multiply(error, error));
    });

    gradients.forEach((terms, i) => {
      const mean = graph.scale(graph.sum(...terms), 0.25);
      const next = graph.sum(weights[i], graph.scale(mean, -learningRate));
      next.connect(writer, 0, i);
    });
    const loss = graph.scale(graph.sum(...errorsSquared), 0.25);
    const merger = graph.add(context.createChannelMerger(11));
    // Read memory first: Blink's recursive pull/cached bus handling otherwise
    // reads mixed generations of state. Its cached bus provides the quantum of
    // memory at delayTime=0; Firefox enforces the specified cyclic minimum.
    // The full reference check below detects incompatible scheduling.
    memory.connect(merger, 0, 0);
    [...weights, ...predictions, loss].forEach((node, i) => node.connect(merger, 0, i + 1));
    merger.connect(context.destination);

    // One render call runs all updates. No JS callback participates in training.
    const began = performance.now();
    const buffer = await context.startRendering();
    const renderMs = performance.now() - began;
    const channels = Array.from({ length: 10 }, (_, i) => buffer.getChannelData(i + 1));
    const trace = [];
    let reference = start.slice();
    let referenceMaxError = 0;
    let blockMaxSpread = 0;
    let firstUpdateMaxError = 0;
    let predictionMaxError = 0;
    let lossMaxError = 0;
    let finite = true;
    const stride = Math.max(1, Math.floor(steps / 500));
    const expectedFirst = evaluate(start, labels).gradient.map((g, i) => start[i] - learningRate * g);
    for (let step = 0; step <= steps; step++) {
      const offset = step * BLOCK;
      const actual = channels.slice(0, 5).map(data => data[offset]);
      for (let j = 0; j < channels.length; j++) {
        const value = channels[j][offset];
        if (!Number.isFinite(value)) finite = false;
        for (let lane = 1; lane < BLOCK; lane++) {
          const sample = channels[j][offset + lane];
          if (!Number.isFinite(sample)) finite = false;
          blockMaxSpread = Math.max(blockMaxSpread, Math.abs(sample - value));
        }
      }
      actual.forEach((w, i) => { referenceMaxError = Math.max(referenceMaxError, Math.abs(w - reference[i])); });
      const forward = evaluate(actual, labels);
      forward.predictions.forEach((p, i) => { predictionMaxError = Math.max(predictionMaxError, Math.abs(p - channels[i + 5][offset])); });
      lossMaxError = Math.max(lossMaxError, Math.abs(forward.loss - channels[9][offset]));
      if (step === 1) firstUpdateMaxError = Math.max(...actual.map((w, i) => Math.abs(w - expectedFirst[i])));
      if (step % stride === 0 || step === steps) {
        trace.push({ step, weights: actual, loss: channels[9][offset] });
      }
      if (step < steps) {
        const { gradient } = evaluate(reference, labels);
        reference = reference.map((w, i) => w - learningRate * gradient[i]);
      }
    }
    const offset = steps * BLOCK;
    const result = {
      initialWeights: start,
      finalWeights: channels.slice(0, 5).map(data => data[offset]),
      initialLoss: channels[9][0], finalLoss: channels[9][offset],
      predictions: channels.slice(5, 9).map(data => data[offset]),
      trace, nodes: graph.nodes, renderMs, sampleRate: RATE, blockSize: BLOCK,
      referenceMaxError, firstUpdateMaxError, blockMaxSpread, predictionMaxError, lossMaxError,
      passed: finite && referenceMaxError < 0.0001 && firstUpdateMaxError < 0.000002
        && blockMaxSpread < 0.000001 && predictionMaxError < 0.00001 && lossMaxError < 0.00001,
      steps, learningRate, seed, labels, userAgent: navigator.userAgent,
    };
    // The raw buffer is deliberately not retained; all chart values were captured above.
    graph.keepAlive.forEach(node => node.disconnect());
    return result;
  }
  root.AudioLearner = { train, evaluate, initialWeights, BLOCK, RATE, Graph };
})(globalThis);
