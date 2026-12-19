/* Explain one captured update. This module never participates in training. */
(function (root) {
  'use strict';
  const R = root.StreamReference || (typeof require === 'function' ? require('./stream-reference.js') : null);
  const tolerance = 3e-6;
  let historyPromise;

  function parameterDescription(index) {
    if (!Number.isInteger(index) || index < 0 || index >= R.parameterCount) throw new Error('Choose a valid parameter index.');
    for (let layer = 0; layer < R.layout.length; layer++) {
      for (let unit = 0; unit < R.layout[layer].length; unit++) {
        const neuron = R.layout[layer][unit];
        if (index < neuron.offset || index > neuron.bias) continue;
        const location = layer === R.layout.length - 1 ? 'Output neuron' : `Hidden layer ${layer + 1}, neuron ${unit + 1}`;
        const bias = index === neuron.bias;
        return { index, layer, unit, bias, input: bias ? null : index - neuron.offset, label: `${location} · ${bias ? 'bias' : `input ${index - neuron.offset + 1} weight`}` };
      }
    }
    throw new Error('This parameter is not in the network layout.');
  }
  function sameExamples(a, b) {
    return Array.isArray(a) && a.length === b.length && a.every((point, i) => point && point.y === b[i].y
      && Array.isArray(point.x) && point.x.length === b[i].x.length && point.x.every((value, j) => value === b[i].x[j]));
  }
  function weightsAt(result, step) {
    const snapshot = result.snapshots?.find(item => item && item.step === step);
    if (!snapshot || !snapshot.weights || snapshot.weights.length !== R.parameterCount || !Array.from(snapshot.weights).every(Number.isFinite)) {
      throw new Error(`A finite native capture at update ${step} is needed to explain the first update.`);
    }
    return Array.from(snapshot.weights);
  }
  function inspectFirstUpdate(result, config = {}, parameterIndex = 0) {
    if (!R || !result) throw new Error('Load a captured run to inspect its first update.');
    const parameter = parameterDescription(parameterIndex);
    const seed = config.seed ?? result.seed;
    const learningRate = config.learningRate ?? result.learningRate;
    const dataset = config.dataset ?? result.dataset ?? 'moons';
    if (!Number.isInteger(seed) || !Number.isFinite(learningRate) || learningRate < 0) throw new Error('The run needs a valid seed and learning rate.');
    if (result.seed !== undefined && seed !== result.seed) throw new Error('The supplied seed does not match the captured run.');
    if (result.learningRate !== undefined && learningRate !== result.learningRate) throw new Error('The supplied learning rate does not match the captured run.');
    if (result.dataset !== undefined && dataset !== result.dataset) throw new Error('The supplied dataset does not match the captured run.');
    const problem = R.createProblem(seed, dataset);
    if (!sameExamples(result.trainData, problem.train)) throw new Error('The captured training data does not match the seeded stream, so its first example cannot be reconstructed reliably.');
    const beforeWeights = weightsAt(result, 0), afterWeights = weightsAt(result, 1);
    const exampleIndex = problem.order[0], example = result.trainData[exampleIndex];
    const evaluated = R.gradient(beforeWeights, example);
    const before = beforeWeights[parameterIndex], gradient = evaluated.gradient[parameterIndex];
    const expected = before - learningRate * gradient, actual = afterWeights[parameterIndex];
    if (![gradient, evaluated.prediction, expected, actual].every(Number.isFinite)) throw new Error('This update has non-finite reference values.');
    const difference = Math.abs(actual - expected);
    return {
      parameter, seed, dataset, exampleIndex,
      example: { x: example.x.slice(), y: example.y },
      learningRate, before, gradient, prediction: evaluated.prediction,
      expected, actual, difference, tolerance, withinTolerance: difference < tolerance
    };
  }

  const representatives = R ? R.layout.flatMap(neurons => [neurons[0].offset, neurons[0].bias]).map(parameterDescription) : [];
  const format = value => value === 0 ? '0' : Math.abs(value) < 1e-5 ? value.toExponential(6) : value.toFixed(9);
  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function numberRow(label, value, origin) {
    const row = element('div', 'inspection-value');
    row.append(element('dt', '', label), element('dd', '', format(value)), element('small', '', origin));
    return row;
  }
  function historySummary(report, phases) {
    const item = report?.cases?.find(entry => entry.name === 'short stream' && entry.steps === 300 && entry.quantaPerStep === phases);
    if (!item || ![item.initialTrainLoss, item.finalTrainLoss, item.oneStepMaxError].every(Number.isFinite)) throw new Error('The historical comparison report is incomplete.');
    return item;
  }
  function loadHistory() {
    if (!historyPromise) {
      historyPromise = Promise.all(['diagnostics/stream-4phase-chromium.json', 'results/stream-quick-chromium.json'].map(async url => {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`Could not load the historical report (${response.status}).`);
        return response.json();
      })).then(([oldReport, currentReport]) => [historySummary(oldReport, 4), historySummary(currentReport, 6)])
        .catch(error => { historyPromise = null; throw error; });
    }
    return historyPromise;
  }
  function historyDetails() {
    const details = element('details', 'inspection-history');
    details.append(element('summary', '', 'Why check the updates if the loss is falling?'));
    const content = element('div', 'inspection-history-content');
    content.append(element('p', '', 'Loading the historical comparison…'));
    details.append(content);
    let loaded = false, loading = false;
    details.addEventListener('toggle', async () => {
      if (!details.open || loaded || loading) return;
      loading = true;
      try {
        const cases = await loadHistory();
        content.replaceChildren(element('p', 'inspection-caption', 'Historical Chromium recordings from October 30, 2026 · 300 updates each. These are separate experiments, not a comparison performed on the run above.'));
        const table = element('table', 'inspection-comparison');
        const head = element('thead'), header = element('tr');
        for (const text of ['Native schedule', 'Training half-MSE', 'Largest update error', 'Full update audit']) header.append(element('th', '', text));
        head.append(header); table.append(head);
        const body = element('tbody');
        cases.forEach(item => {
          const row = element('tr');
          const title = element('th', '', `${item.quantaPerStep} phases`); title.scope = 'row'; row.append(title);
          row.append(element('td', '', `${item.initialTrainLoss.toFixed(4)} → ${item.finalTrainLoss.toFixed(4)}`));
          row.append(element('td', '', item.oneStepMaxError.toExponential(2)));
          row.append(element('td', item.passed ? 'inspection-agrees' : 'inspection-disagrees', item.passed ? 'Passed' : 'Failed'));
          body.append(row);
        });
        table.append(body);
        const scroll = element('div', 'inspection-table-scroll'); scroll.append(table); content.append(scroll);
        content.append(element('p', '', 'Both losses fell. The four-phase schedule still used incorrect updates; shared intermediate calculations had not settled. The six-phase schedule passed the numerical audit. Improving predictions alone would have missed the error.'));
        const links = element('p', 'inspection-source-links');
        const oldLink = element('a', '', 'Four-phase report'); oldLink.href = 'diagnostics/stream-4phase-chromium.json';
        const currentLink = element('a', '', 'Six-phase report'); currentLink.href = 'results/stream-quick-chromium.json';
        links.append(oldLink, document.createTextNode(' · '), currentLink); content.append(links);
        loaded = true;
      } catch (error) {
        content.replaceChildren(element('p', '', `${error.message} Close and reopen this panel to retry. The selected weight inspection is still available above.`));
      } finally { loading = false; }
    });
    return details;
  }

  function render(container, { result, config = {}, recorded = false } = {}) {
    if (!container) return;
    container.replaceChildren();
    const details = element('details', 'update-inspection');
    const summary = element('summary', '', 'Inspect one weight update');
    details.append(summary);
    const panel = element('div', 'inspection-panel');
    panel.append(element('p', 'inspection-caption', 'Update 0 → 1 · ' + (recorded ? 'weights captured in the saved native-audio run' : 'weights captured in this native-audio run')));
    const label = element('label', 'inspection-selector', 'Choose a parameter');
    const select = element('select'); select.setAttribute('aria-label', 'Parameter to inspect');
    representatives.forEach(parameter => { const option = element('option', '', parameter.label); option.value = parameter.index; select.append(option); });
    label.append(select); panel.append(label);
    const body = element('div', 'inspection-body'); panel.append(body);
    function update() {
      body.replaceChildren();
      try {
        const inspected = inspectFirstUpdate(result, config, Number(select.value));
        const example = element('div', 'inspection-example');
        example.append(element('strong', '', 'First streamed example'));
        example.append(element('span', '', `x = [${inspected.example.x.map(value => value.toFixed(6)).join(', ')}] · target = ${inspected.example.y}`));
        example.append(element('small', '', `Training row ${inspected.exampleIndex + 1}; order reconstructed from the seed after matching all training data.`));
        body.append(example);
        const values = element('dl', 'inspection-values');
        values.append(numberRow('Previous weight', inspected.before, 'Captured from native audio'));
        values.append(numberRow('Prediction', inspected.prediction, 'Independent reference calculation'));
        values.append(numberRow('Gradient', inspected.gradient, 'Independent reference calculation'));
        body.append(values);
        const formula = element('div', 'inspection-formula');
        formula.append(element('span', '', 'Expected next weight = previous weight − learning rate × gradient'));
        formula.append(element('code', '', `${format(inspected.before)} − ${format(inspected.learningRate)} × (${format(inspected.gradient)}) = ${format(inspected.expected)}`));
        body.append(formula);
        const comparison = element('dl', 'inspection-values inspection-final-values');
        comparison.append(numberRow('Expected next weight', inspected.expected, 'Independent reference calculation'));
        comparison.append(numberRow('Captured next weight', inspected.actual, 'Captured from native audio'));
        comparison.append(numberRow('Absolute difference', inspected.difference, `Acceptance bound: ${tolerance.toExponential(0)}`));
        body.append(comparison);
        const status = element('p', inspected.withinTolerance ? 'inspection-check inspection-agrees' : 'inspection-check inspection-disagrees', inspected.withinTolerance ? 'This parameter agrees with the expected update within the bound.' : 'This parameter does not agree with the expected update within the bound.');
        status.setAttribute('role', 'status'); body.append(status);
        body.append(element('p', 'inspection-footnote', `This view explains one parameter in the first update. The run’s complete numerical audit ${result.passed === true ? 'passed' : 'did not pass'}. Prediction and gradient here are recomputed afterward; only the before/after weights shown here are native captures. The derivative uses the same documented tanh lookup approximation as the trainer.`));
      } catch (error) {
        body.append(element('p', 'inspection-unavailable', error.message));
        body.append(element('p', 'inspection-footnote', 'This inspector needs the captured initialization, first update, and matching seeded training data. It never substitutes generated weights for a missing native capture.'));
      }
    }
    select.addEventListener('change', update); update();
    details.append(panel); container.append(details, historyDetails());
  }

  const api = { render, inspectFirstUpdate, parameterDescription, representatives, historySummary, tolerance };
  root.StreamInspection = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(globalThis);
