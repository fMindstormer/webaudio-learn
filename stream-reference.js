/* Independent numerical reference. This never participates in audio training. */
(function (root) {
  'use strict';
  const sizes = [2, 16, 16, 1];
  const curveLength = 65537;
  const activationRange = 4;
  const activationCurve = new Float32Array(curveLength);
  const derivativeCurve = new Float32Array(curveLength);
  for (let i = 0; i < curveLength; i++) {
    const z = activationRange * (2 * i / (curveLength - 1) - 1);
    const value = Math.tanh(z);
    activationCurve[i] = value;
    derivativeCurve[i] = i === 0 || i === curveLength - 1 ? 0 : 1 - value * value;
  }

  const layout = [];
  let parameterCount = 0;
  for (let layer = 1; layer < sizes.length; layer++) {
    const neurons = [];
    for (let unit = 0; unit < sizes[layer]; unit++) {
      neurons.push({ offset: parameterCount, inputs: sizes[layer - 1], bias: parameterCount + sizes[layer - 1] });
      parameterCount += sizes[layer - 1] + 1;
    }
    layout.push(neurons);
  }

  function random(seed) {
    let state = seed >>> 0;
    return function () {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rng) {
    return Math.sqrt(-2 * Math.log(Math.max(1e-12, rng()))) * Math.cos(2 * Math.PI * rng());
  }
  function lookup(curve, z) {
    const position = (Math.max(-1, Math.min(1, z / activationRange)) + 1) * (curveLength - 1) / 2;
    const left = Math.floor(position);
    if (left >= curveLength - 1) return curve[curveLength - 1];
    return curve[left] + (curve[left + 1] - curve[left]) * (position - left);
  }
  function activation(z) { return lookup(activationCurve, z); }
  function derivative(z) { return lookup(derivativeCurve, z); }
  function makeCurves() {
    return { activation: activationCurve.slice(), derivative: derivativeCurve.slice(), range: activationRange };
  }
  function shuffle(indices, rng) {
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    return indices;
  }
  function makeDataset(count, rng, dataset) {
    const examples = [];
    for (let i = 0; i < count; i++) {
      const label = i % 2;
      let x;
      if (dataset === 'circles') {
        const angle = 2 * Math.PI * rng();
        const radius = (label ? 0.42 : 0.88) + 0.045 * gaussian(rng);
        x = [radius * Math.cos(angle), radius * Math.sin(angle)];
      } else if (dataset === 'xor') {
        const x1 = rng() * 2 - 1;
        const x2 = rng() * 2 - 1;
        examples.push({ x: [Math.fround(x1), Math.fround(x2)], y: x1 * x2 < 0 ? 1 : -1 });
        continue;
      } else if (dataset === 'moons') {
        const angle = Math.PI * rng();
        const x1 = label ? 1 - Math.cos(angle) : Math.cos(angle);
        const x2 = label ? 0.5 - Math.sin(angle) : Math.sin(angle);
        x = [(x1 - 0.5 + 0.07 * gaussian(rng)) / 1.5,
          (x2 - 0.25 + 0.07 * gaussian(rng)) / 0.9];
      } else {
        throw new Error('Unknown dataset: ' + dataset);
      }
      examples.push({ x: x.map(Math.fround), y: label ? 1 : -1 });
    }
    return examples;
  }
  function createProblem(seed = 1, dataset = 'moons') {
    const initRng = random((seed >>> 0) ^ 0x812743ab);
    const initialWeights = [];
    for (let layer = 0; layer < layout.length; layer++) {
      const limit = Math.sqrt(6 / (sizes[layer] + sizes[layer + 1]));
      for (const neuron of layout[layer]) {
        for (let i = 0; i < neuron.inputs; i++) initialWeights.push(Math.fround((initRng() * 2 - 1) * limit));
        initialWeights.push(0);
      }
    }
    const train = makeDataset(256, random((seed >>> 0) ^ 0x419ad137), dataset);
    const test = makeDataset(1024, random((seed >>> 0) ^ 0xc81a3b2e), dataset);
    const order = shuffle(Array.from({ length: train.length }, (_, i) => i), random((seed >>> 0) ^ 0x137a8c91));
    return { sizes: sizes.slice(), initialWeights, train, test, order, seed, dataset, parameterCount };
  }
  function forward(weights, x) {
    const activations = [x.slice()];
    const z = [];
    for (let layer = 0; layer < layout.length; layer++) {
      const sums = [], values = [];
      for (const neuron of layout[layer]) {
        let sum = weights[neuron.bias];
        for (let i = 0; i < neuron.inputs; i++) sum += weights[neuron.offset + i] * activations[layer][i];
        sums.push(sum);
        values.push(layer === layout.length - 1 ? sum : activation(sum));
      }
      z.push(sums);
      activations.push(values);
    }
    return { prediction: activations[activations.length - 1][0], activations, z };
  }
  function gradient(weights, example) {
    const evaluated = forward(weights, example.x);
    const error = evaluated.prediction - example.y;
    const result = new Array(parameterCount).fill(0);
    let delta = [error];
    for (let layer = layout.length - 1; layer >= 0; layer--) {
      const nextDelta = new Array(sizes[layer]).fill(0);
      for (let unit = 0; unit < layout[layer].length; unit++) {
        const neuron = layout[layer][unit];
        for (let i = 0; i < neuron.inputs; i++) {
          result[neuron.offset + i] = delta[unit] * evaluated.activations[layer][i];
          nextDelta[i] += weights[neuron.offset + i] * delta[unit];
        }
        result[neuron.bias] = delta[unit];
      }
      if (layer > 0) delta = nextDelta.map((value, i) => value * derivative(evaluated.z[layer - 1][i]));
    }
    return { gradient: result, loss: error * error / 2, prediction: evaluated.prediction };
  }
  function metrics(weights, examples) {
    let squaredError = 0, correct = 0;
    for (const example of examples) {
      const prediction = forward(weights, example.x).prediction;
      squaredError += (prediction - example.y) ** 2;
      if ((prediction >= 0 ? 1 : -1) === example.y) correct++;
    }
    return { loss: squaredError / (2 * examples.length), mse: squaredError / examples.length, accuracy: correct / examples.length, count: examples.length };
  }
  function trainReference(options = {}) {
    const { seed = 1, steps = 20000, learningRate = 0.01, dataset = 'moons' } = options;
    const problem = options.problem || createProblem(seed, dataset);
    const weights = problem.initialWeights.slice();
    const initialTrain = metrics(weights, problem.train);
    const initialTest = metrics(weights, problem.test);
    for (let step = 0; step < steps; step++) {
      const example = problem.train[problem.order[step % problem.order.length]];
      const evaluated = gradient(weights, example);
      for (let i = 0; i < weights.length; i++) weights[i] -= learningRate * evaluated.gradient[i];
      if (options.onStep) options.onStep(step + 1, weights, evaluated);
    }
    return { weights, initialTrain, initialTest, train: metrics(weights, problem.train), test: metrics(weights, problem.test), seed: problem.seed, steps, learningRate, dataset: problem.dataset, parameterCount };
  }
  const api = { sizes, layout, parameterCount, curveLength, activationRange, makeCurves, activation, derivative, createProblem, forward, gradient, metrics, trainReference };
  root.StreamReference = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(globalThis);
