/* Streamed SGD runs entirely in native audio nodes. Auditing starts after rendering. */
(function (root) {
  'use strict';
  const { Graph, BLOCK, RATE } = AudioLearner;
  const R = StreamReference;
  const PACKED_CHANNELS = 3;

  function source(graph, values, { loop = true, startQuantum = 0 } = {}) {
    const buffer = graph.context.createBuffer(1, values.length, RATE);
    buffer.copyToChannel(values, 0);
    const node = graph.add(graph.context.createBufferSource());
    node.buffer = buffer;
    node.loop = loop;
    node.start(startQuantum * BLOCK / RATE);
    return node;
  }

  async function train(options = {}) {
    const { seed = 1, steps = 20000, learningRate = .02, dataset = 'moons' } = options;
    if (!Number.isInteger(steps) || steps < 1 || steps > 50000) throw new Error('Use 1–50,000 updates.');
    if (!Number.isFinite(learningRate) || learningRate < 0 || learningRate > .1) throw new Error('Use a learning rate between 0 and 0.1.');
    if (!root.OfflineAudioContext) throw new Error('OfflineAudioContext is unavailable.');
    const progress = message => options.onProgress?.(message);
    const problem = options.regressionProblem ?? R.createProblem(seed, dataset);
    if (options.regressionProblem && (problem.seed !== seed || problem.dataset !== dataset)) {
      throw new Error('Regression data and training configuration disagree.');
    }
    const initial = problem.initialWeights, count = initial.length;
    const started = performance.now();
    progress('Building the native network, learning rule and input stream…');
    const quanta = StreamState.captureQuantum(steps) + 1;
    // Three time-multiplexed parameter channels, prediction, error and a trigger.
    const context = new OfflineAudioContext(PACKED_CHANNELS + 3, quanta * BLOCK, RATE);
    context.destination.channelInterpretation = 'discrete';
    const g = new Graph(context);
    const state = StreamState.createState(g, initial);
    const weights = state.weights;

    // The finite dataset loops. Its buffers contain examples, never computed weights.
    const inputStreams = Array.from({ length: 3 }, (_, feature) => {
      const values = new Float32Array(problem.order.length * StreamState.QUANTA_PER_STEP * BLOCK);
      problem.order.forEach((index, i) => {
        const item = problem.train[index], value = feature < 2 ? item.x[feature] : item.y;
        values.fill(value, i * StreamState.QUANTA_PER_STEP * BLOCK, (i + 1) * StreamState.QUANTA_PER_STEP * BLOCK);
      });
      return source(g, values, { startQuantum: StreamState.WARMUP });
    });
    const curves = R.makeCurves();
    function shape(node, curve) {
      const normalized = g.scale(node, 1 / curves.range);
      const shaper = g.add(context.createWaveShaper());
      shaper.curve = curve;
      shaper.oversample = 'none';
      normalized.connect(shaper);
      return shaper;
    }

    const activations = [inputStreams.slice(0, 2)], derivatives = [];
    for (let layer = 0; layer < R.layout.length; layer++) {
      const values = [], slopes = [];
      for (const neuron of R.layout[layer]) {
        const terms = activations[layer].map((node, i) => g.multiply(weights[neuron.offset + i], node));
        const z = g.sum(...terms, weights[neuron.bias]);
        if (layer === R.layout.length - 1) values.push(z);
        else {
          values.push(shape(z, curves.activation));
          slopes.push(shape(z, curves.derivative));
        }
      }
      activations.push(values);
      derivatives.push(slopes);
    }
    const prediction = activations.at(-1)[0];
    const error = g.sum(prediction, g.scale(inputStreams[2], -1));
    const loss = g.scale(g.multiply(error, error), .5);
    const gradients = new Array(count);
    let delta = [error];
    for (let layer = R.layout.length - 1; layer >= 0; layer--) {
      const propagated = Array.from({ length: R.sizes[layer] }, () => []);
      R.layout[layer].forEach((neuron, unit) => {
        for (let i = 0; i < neuron.inputs; i++) {
          gradients[neuron.offset + i] = g.multiply(delta[unit], activations[layer][i]);
          if (layer > 0) propagated[i].push(g.multiply(weights[neuron.offset + i], delta[unit]));
        }
        gradients[neuron.bias] = delta[unit];
      });
      if (layer > 0) delta = propagated.map((terms, i) => g.multiply(g.sum(...terms), derivatives[layer - 1][i]));
    }
    state.connectUpdates(weights.map((weight, i) => g.sum(weight, g.scale(gradients[i], -learningRate))));

    // Capture ALL parameters without one output channel per weight. During each
    // quantum every weight is constant; immutable one-sample gates assign each
    // one a unique (channel, sample-position) pair. This branch only observes.
    const slots = Math.ceil(count / PACKED_CHANNELS);
    const gates = Array.from({ length: slots }, (_, slot) => {
      const pulse = new Float32Array(BLOCK); pulse[slot] = 1;
      return source(g, pulse);
    });
    const packed = Array.from({ length: PACKED_CHANNELS }, () => []);
    weights.forEach((weight, i) => packed[i % PACKED_CHANNELS].push(g.multiply(weight, gates[Math.floor(i / PACKED_CHANNELS)])));
    const output = g.add(context.createChannelMerger(PACKED_CHANNELS + 3));
    state.trigger().connect(output, 0, 0);
    packed.forEach((terms, i) => g.sum(...terms).connect(output, 0, i + 1));
    prediction.connect(output, 0, PACKED_CHANNELS + 1);
    loss.connect(output, 0, PACKED_CHANNELS + 2);
    output.connect(context.destination);
    const buildMs = performance.now() - started;
    progress(`Rendering ${steps.toLocaleString()} native SGD updates…`);
    const renderStart = performance.now();
    const audio = await context.startRendering();
    const renderMs = performance.now() - renderStart;
    progress('Checking every parameter update and held-out predictions…');
    const auditStart = performance.now();
    const channels = Array.from({ length: PACKED_CHANNELS }, (_, i) => audio.getChannelData(i + 1));
    const predictionSignal = audio.getChannelData(PACKED_CHANNELS + 1);
    const lossSignal = audio.getChannelData(PACKED_CHANNELS + 2);
    const readWeights = step => {
      const base = state.captureQuantum(step) * BLOCK;
      return Array.from({ length: count }, (_, i) => channels[i % PACKED_CHANNELS][base + Math.floor(i / PACKED_CHANNELS)]);
    };
    let reference = initial.slice(), expectedNext = initial.slice(), actual;
    let referenceMaxError = 0, oneStepMaxError = 0, firstUpdateMaxError = 0;
    let predictionMaxError = 0, lossMaxError = 0, blockMaxSpread = 0, finite = true;
    const snapshots = [];
    const stride = Math.max(1, Math.floor(steps / 80));
    for (let step = 0; step <= steps; step++) {
      actual = readWeights(step);
      const offset = state.captureQuantum(step) * BLOCK;
      actual.forEach((value, i) => {
        if (!Number.isFinite(value)) finite = false;
        referenceMaxError = Math.max(referenceMaxError, Math.abs(value - reference[i]));
        oneStepMaxError = Math.max(oneStepMaxError, Math.abs(value - expectedNext[i]));
        if (step === 1) firstUpdateMaxError = Math.max(firstUpdateMaxError, Math.abs(value - expectedNext[i]));
      });
      const example = problem.train[problem.order[step % problem.order.length]];
      const evaluated = R.gradient(actual, example);
      predictionMaxError = Math.max(predictionMaxError, Math.abs(evaluated.prediction - predictionSignal[offset]));
      lossMaxError = Math.max(lossMaxError, Math.abs(evaluated.loss - lossSignal[offset]));
      for (let i = 0; i < BLOCK; i++) {
        if (!Number.isFinite(predictionSignal[offset + i]) || !Number.isFinite(lossSignal[offset + i])) finite = false;
        blockMaxSpread = Math.max(blockMaxSpread, Math.abs(predictionSignal[offset + i] - predictionSignal[offset]));
      }
      if (step % stride === 0 || step === steps || [1, 2, 10, 50, 100].includes(step)) {
        snapshots.push({ step, weights: actual.slice(), loss: R.metrics(actual, problem.train).loss });
      }
      if (step < steps) {
        expectedNext = actual.map((value, i) => value - learningRate * evaluated.gradient[i]);
        const refGradient = R.gradient(reference, example).gradient;
        reference = reference.map((value, i) => value - learningRate * refGradient[i]);
      }
      if (step % 1000 === 0 && step > 0) {
        progress(`Audited ${step.toLocaleString()} / ${steps.toLocaleString()} updates…`);
        await new Promise(resolve => setTimeout(resolve, 0));
      }
    }
    const initialTrain = R.metrics(initial, problem.train), finalTrain = R.metrics(actual, problem.train);
    const finalTest = R.metrics(actual, problem.test);
    const passed = finite && oneStepMaxError < 3e-6 && firstUpdateMaxError < 3e-6
      && predictionMaxError < 5e-5 && lossMaxError < 1e-4 && blockMaxSpread < 1e-6;
    const result = {
      snapshots, initialWeights: initial, finalWeights: actual,
      trainData: problem.train, testData: problem.test,
      initialTrainLoss: initialTrain.loss, finalTrainLoss: finalTrain.loss,
      ...(options.regressionProblem ? {} : {
        trainAccuracy: finalTrain.accuracy, testAccuracy: finalTest.accuracy,
        initialTestAccuracy: R.metrics(initial, problem.test).accuracy,
      }),
      finalTestLoss: finalTest.loss, buildMs, renderMs, auditMs: performance.now() - auditStart,
      nodes: g.nodes, nodeCount: Object.values(g.nodes).reduce((sum, n) => sum + n, 0),
      parameters: count, steps, seed, learningRate, dataset,
      referenceMaxError, oneStepMaxError, firstUpdateMaxError, predictionMaxError, lossMaxError,
      blockMaxSpread, passed, finite, quantaPerStep: state.quantaPerStep,
      auditedParameterUpdates: count * steps,
      recordedMiB: audio.numberOfChannels * audio.length * 4 / 1048576,
      userAgent: navigator.userAgent,
      warning: passed ? null : 'The native output failed the numerical audit; these results are not verified.',
    };
    g.keepAlive.forEach(node => node.disconnect());
    progress(passed ? 'Finished. Every weight update passed the audit.' : result.warning);
    return result;
  }
  root.StreamAudio = { train };
})(globalThis);
