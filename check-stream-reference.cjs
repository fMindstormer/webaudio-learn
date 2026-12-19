// Pure numerical checks. No browser or native audio graph runs in this script.
'use strict';
const assert = require('node:assert/strict');
const R = require('./stream-reference.js');

assert.deepEqual(R.sizes, [2, 16, 16, 1]);
assert.equal(R.parameterCount, 337);
const indices = [];
for (let layer = 0; layer < R.layout.length; layer++) {
  assert.equal(R.layout[layer].length, R.sizes[layer + 1]);
  for (const neuron of R.layout[layer]) {
    assert.equal(neuron.inputs, R.sizes[layer]);
    assert.equal(neuron.bias, neuron.offset + neuron.inputs);
    for (let i = 0; i <= neuron.inputs; i++) indices.push(neuron.offset + i);
  }
}
assert.deepEqual(indices, Array.from({ length: 337 }, (_, i) => i));

const steps = 20000, learningRate = 0.02;
const runs = [1, 2, 3].map(seed => R.trainReference({ seed, steps, learningRate, dataset: 'moons' }));
for (const run of runs) {
  assert.equal(run.weights.length, 337);
  assert.ok(run.weights.every(Number.isFinite));
  assert.ok(run.train.accuracy >= 0.98, `Seed ${run.seed}: expected training accuracy >= 98%.`);
  assert.ok(run.test.accuracy >= 0.98, `Seed ${run.seed}: expected held-out accuracy >= 98%.`);
  assert.ok(run.test.loss < run.initialTest.loss, `Seed ${run.seed}: held-out loss should decrease.`);
}

const problem = R.createProblem(1);
const epsilon = 1e-3;
const tolerance = 5e-5;
const gradientChecks = [];
for (const [stage, weights] of [['initial', problem.initialWeights], ['trained', runs[0].weights]]) {
  for (const streamPosition of [0, 1, 5, 60]) {
    const example = problem.train[problem.order[streamPosition]];
    const gradient = R.gradient(weights, example).gradient;
    assert.equal(gradient.length, 337);
    let maxAbsoluteError = 0, worstParameter = -1;
    for (let parameter = 0; parameter < weights.length; parameter++) {
      const plus = weights.slice(), minus = weights.slice();
      plus[parameter] += epsilon;
      minus[parameter] -= epsilon;
      const loss = candidate => 0.5 * (R.forward(candidate, example.x).prediction - example.y) ** 2;
      const finiteDifference = (loss(plus) - loss(minus)) / (2 * epsilon);
      const error = Math.abs(finiteDifference - gradient[parameter]);
      assert.ok(Number.isFinite(error));
      if (error > maxAbsoluteError) {
        maxAbsoluteError = error;
        worstParameter = parameter;
      }
    }
    assert.ok(maxAbsoluteError < tolerance,
      `${stage}, stream position ${streamPosition}: gradient error ${maxAbsoluteError} exceeds ${tolerance}.`);
    gradientChecks.push({ stage, streamPosition, parametersChecked: 337, maxAbsoluteError, worstParameter });
  }
}

console.log(JSON.stringify({
  ok: true,
  description: 'Pure JavaScript mathematical reference checks; no native audio graph is executed or validated.',
  parameterLayout: { sizes: R.sizes, parameters: 337, contiguousUniqueIndices: true },
  gradientCheck: {
    epsilon, tolerance,
    note: 'The derivative lookup approximates tanh derivative, not the exact slope of its Float32 interpolated activation table.',
    cases: gradientChecks,
  },
  learningChecks: runs.map(({ weights, ...summary }) => summary),
}, null, 2));
