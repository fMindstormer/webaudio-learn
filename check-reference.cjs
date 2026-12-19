// Numerical gradient check independent of the audio graph. No dependencies.
require('./engine.js');
const weights = [.6, -.5, .1, .7, .1];
const labels = [0, 1, 1, 0];
const epsilon = 1e-5;
const analytical = AudioLearner.evaluate(weights, labels).gradient;
let maxError = 0;
for (let i = 0; i < weights.length; i++) {
  const plus = weights.slice(), minus = weights.slice();
  plus[i] += epsilon;
  minus[i] -= epsilon;
  // evaluate() reports MSE; the optimizer differentiates half MSE.
  const numerical = (AudioLearner.evaluate(plus, labels).loss
    - AudioLearner.evaluate(minus, labels).loss) / (4 * epsilon);
  maxError = Math.max(maxError, Math.abs(analytical[i] - numerical));
}
console.log(JSON.stringify({ finiteDifferenceGradientMaxError: maxError }));
if (!Number.isFinite(maxError) || maxError > 1e-8) process.exit(1);
