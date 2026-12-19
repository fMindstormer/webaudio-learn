// Static and saved-artifact checks. These do not execute a browser audio graph.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const vm = require('node:vm');

const root = path.resolve(__dirname, '..');
const R = require(path.join(root, 'stream-reference.js'));
require(path.join(root, 'engine.js'));
require(path.join(root, 'stream-state.js'));

function filesUnder(directory) {
  return fs.readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
    if (['.git', 'node_modules', '__pycache__', 'release'].includes(entry.name)) return [];
    const target = path.join(directory, entry.name);
    return entry.isDirectory() ? filesUnder(target) : [target];
  });
}
const files = filesUnder(root);
let checkedScripts = 0, checkedLinks = 0;
for (const filename of files.filter(name => /\.(?:js|cjs|mjs)$/.test(name))) {
  execFileSync(process.execPath, ['--check', filename], { stdio: 'pipe' });
  checkedScripts++;
}

function localTarget(sourceFile, reference) {
  if (/^(?:[a-z][a-z\d+.-]*:|\/\/|#)/i.test(reference)) return null;
  const pathname = decodeURIComponent(reference.split(/[?#]/)[0]);
  if (!pathname) return null;
  const target = pathname.startsWith('/')
    ? path.resolve(root, `.${pathname}`)
    : path.resolve(path.dirname(sourceFile), pathname);
  assert.ok(target === root || target.startsWith(`${root}${path.sep}`),
    `${sourceFile}: local link escapes the project: ${reference}`);
  return target;
}
function checkTarget(sourceFile, reference) {
  const target = localTarget(sourceFile, reference);
  if (target === null) return;
  const from = path.relative(root, sourceFile);
  assert.ok(fs.existsSync(target), `${from}: missing local file ${reference}`);
  if (fs.statSync(target).isDirectory() && !from.endsWith('.md')) {
    assert.ok(fs.existsSync(path.join(target, 'index.html')),
      `${from}: directory link lacks index.html: ${reference}`);
  }
  checkedLinks++;
}
for (const filename of files.filter(name => name.endsWith('.html'))) {
  const source = fs.readFileSync(filename, 'utf8');
  for (const match of source.matchAll(/\b(?:src|href)\s*=\s*(["'])(.*?)\1/g)) {
    checkTarget(filename, match[2]);
  }
  for (const [index, match] of Array.from(source.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)).entries()) {
    if (/\bsrc\s*=|\btype\s*=\s*["'](?:application\/ld\+json|application\/json|module)["']/i.test(match[1])) continue;
    new vm.Script(match[2], { filename: `${path.relative(root, filename)} inline script ${index + 1}` });
    checkedScripts++;
  }
}
// Check the relative links and image paths in the public documentation.
for (const filename of files.filter(name => name.endsWith('.md'))) {
  const source = fs.readFileSync(filename, 'utf8');
  for (const match of source.matchAll(/\]\(([^)\s]+)\)/g)) checkTarget(filename, match[1]);
}
const fetchedReports = new Set();
for (const filename of files.filter(name => /\.(?:js|html)$/.test(name))) {
  const source = fs.readFileSync(filename, 'utf8');
  for (const match of source.matchAll(/\bfetch\(\s*(["'])([^"']+\.json(?:[?#][^"']*)?)\1/g)) {
    checkTarget(filename, match[2]);
    const target = localTarget(filename, match[2]);
    if (target) {
      JSON.parse(fs.readFileSync(target, 'utf8'));
      fetchedReports.add(path.relative(root, target));
    }
  }
}

function close(actual, expected, description, tolerance = 1e-10) {
  assert.ok(Number.isFinite(actual), `${description}: expected a finite number`);
  assert.ok(Math.abs(actual - expected) <= tolerance,
    `${description}: saved ${actual}, recomputed ${expected}`);
}
function weights(values, description) {
  assert.ok(Array.isArray(values), `${description}: expected an array`);
  assert.equal(values.length, R.parameterCount, `${description}: wrong parameter count`);
  assert.ok(values.every(Number.isFinite), `${description}: all weights must be finite`);
}
function auditResult(result, label) {
  assert.equal(result.parameters, R.parameterCount, `${label}: model size changed`);
  assert.equal(result.quantaPerStep, StreamState.QUANTA_PER_STEP, `${label}: state timing changed`);
  assert.ok(Number.isInteger(result.steps) && result.steps > 0, `${label}: invalid update count`);
  assert.ok(Number.isFinite(result.learningRate) && result.learningRate >= 0, `${label}: invalid learning rate`);
  assert.equal(result.auditedParameterUpdates, R.parameterCount * result.steps, `${label}: audit coverage mismatch`);
  assert.equal(result.passed, true, `${label}: saved native audit failed`);
  assert.equal(result.finite, true, `${label}: saved native audit reported nonfinite output`);
  assert.equal(result.warning, null, `${label}: saved native run has a warning`);
  assert.ok(typeof result.userAgent === 'string' && result.userAgent.length > 0, `${label}: browser provenance missing`);
  for (const [key, threshold] of Object.entries({
    oneStepMaxError: 3e-6, firstUpdateMaxError: 3e-6,
    predictionMaxError: 5e-5, lossMaxError: 1e-4, blockMaxSpread: 1e-6,
  })) {
    assert.ok(Number.isFinite(result[key]) && result[key] >= 0 && result[key] < threshold,
      `${label}: saved ${key} does not support the passed flag`);
  }
  for (const key of ['referenceMaxError', 'buildMs', 'renderMs', 'auditMs', 'recordedMiB']) {
    assert.ok(Number.isFinite(result[key]) && result[key] >= 0, `${label}: invalid ${key}`);
  }
  assert.equal(result.nodeCount, Object.values(result.nodes).reduce((sum, count) => {
    assert.ok(Number.isInteger(count) && count > 0, `${label}: invalid native node count`);
    return sum + count;
  }, 0), `${label}: native node counts disagree`);

  const problem = R.createProblem(result.seed, result.dataset);
  weights(result.initialWeights, `${label}: initial weights`);
  weights(result.finalWeights, `${label}: final weights`);
  assert.deepEqual(result.initialWeights, problem.initialWeights, `${label}: current initialization differs`);
  const initialTrain = R.metrics(result.initialWeights, problem.train);
  const finalTrain = R.metrics(result.finalWeights, problem.train);
  const initialTest = R.metrics(result.initialWeights, problem.test);
  const finalTest = R.metrics(result.finalWeights, problem.test);
  for (const [key, expected] of Object.entries({
    initialTrainLoss: initialTrain.loss, finalTrainLoss: finalTrain.loss,
    trainAccuracy: finalTrain.accuracy, initialTestAccuracy: initialTest.accuracy,
    testAccuracy: finalTest.accuracy, finalTestLoss: finalTest.loss,
  })) close(result[key], expected, `${label}: ${key}`);
  if (result.learningRate === 0) {
    assert.deepEqual(result.finalWeights, result.initialWeights, `${label}: zero-rate control changed weights`);
  }
  if (result.snapshots) {
    assert.deepEqual(result.trainData, problem.train, `${label}: current training dataset differs`);
    assert.deepEqual(result.testData, problem.test, `${label}: current held-out dataset differs`);
    assert.ok(result.snapshots.length > 1, `${label}: missing replay snapshots`);
    let previousStep = -1;
    for (const snapshot of result.snapshots) {
      assert.ok(Number.isInteger(snapshot.step) && snapshot.step > previousStep && snapshot.step <= result.steps,
        `${label}: snapshots must have increasing, in-range steps`);
      previousStep = snapshot.step;
      weights(snapshot.weights, `${label}: snapshot ${snapshot.step}`);
      close(snapshot.loss, R.metrics(snapshot.weights, problem.train).loss,
        `${label}: snapshot ${snapshot.step} half-MSE`);
    }
    assert.equal(result.snapshots[0].step, 0, `${label}: replay does not start at initialization`);
    assert.deepEqual(result.snapshots[0].weights, result.initialWeights, `${label}: initial snapshot differs`);
    assert.equal(result.snapshots.at(-1).step, result.steps, `${label}: replay does not end at the final update`);
    assert.deepEqual(result.snapshots.at(-1).weights, result.finalWeights, `${label}: final snapshot differs`);

    // Re-run the independent numerical trajectory and compare every stored
    // checkpoint. The original audit's maximum includes all intermediate
    // native states; the exported replay contains only these checkpoints.
    let reference = problem.initialWeights.slice(), nextSnapshot = 0;
    for (let step = 0; step <= result.steps; step++) {
      const snapshot = result.snapshots[nextSnapshot];
      if (snapshot?.step === step) {
        snapshot.weights.forEach((value, index) => close(value, reference[index],
          `${label}: reference trajectory at step ${step}, weight ${index}`,
          result.referenceMaxError + 1e-10));
        nextSnapshot++;
      }
      if (step < result.steps) {
        const example = problem.train[problem.order[step % problem.order.length]];
        const gradient = R.gradient(reference, example).gradient;
        reference = reference.map((value, index) => value - result.learningRate * gradient[index]);
      }
    }
  }
}

const recording = JSON.parse(fs.readFileSync(path.join(root, 'results/stream-chromium.json'), 'utf8'));
assert.equal(recording.format, 'audio-learn-stream-run-v1');
assert.ok(Number.isFinite(Date.parse(recording.completedAt)), 'Saved recording lacks a completion timestamp');
for (const key of ['seed', 'steps', 'learningRate']) {
  assert.equal(recording.configuration[key], recording.result[key], `Saved recording configuration disagrees on ${key}`);
}
auditResult(recording.result, 'recorded Chromium demo');
assert.ok(fetchedReports.has('results/stream-chromium.json'), 'No demo script loads the checked Chromium recording');
const firefox = JSON.parse(fs.readFileSync(path.join(root, 'results/stream-firefox.json'), 'utf8'));
assert.equal(firefox.ok, true, 'Saved Firefox suite did not pass');
assert.ok(firefox.cases.length > 0, 'Saved Firefox suite is empty');
for (const result of firefox.cases) {
  assert.equal(result.checksPassed, true, `Saved Firefox case failed: ${result.name}`);
  auditResult(result, `Firefox ${result.name}`);
}
console.log(JSON.stringify({
  ok: true,
  description: 'Static assets and saved result consistency only; no native browser audio graph was executed.',
  checkedScripts, checkedLinks, fetchedReports: [...fetchedReports],
  savedResultsChecked: 1 + firefox.cases.length,
  replaySnapshotsChecked: recording.result.snapshots.length,
  note: 'Historical diagnostic failures are retained as evidence and are not release pass criteria.',
}, null, 2));
