/* Presentation only. Training lives in engine.js and native Web Audio nodes. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const labels = [...document.querySelectorAll('.target')];
  const presets = { XOR: [0, 1, 1, 0], AND: [0, 0, 0, 1], OR: [0, 1, 1, 1] };
  const colors = ['#177b71', '#db9450', '#6779b3', '#b65d6c', '#818b53'];
  let lastResult = null;
  let running = false;

  function displayNumber(value, digits = 4) {
    if (!Number.isFinite(value)) return String(value);
    if (value === 0) return '0';
    if (Math.abs(value) < 0.0001 || Math.abs(value) >= 10000) return value.toExponential(2);
    return Number(value.toFixed(digits)).toString();
  }

  function weightsArray(weights) {
    if (Array.isArray(weights) || ArrayBuffer.isView(weights)) return Array.from(weights);
    return ['w1', 'w2', 'b', 'v', 'c'].map(name => weights?.[name]);
  }

  function markEdited() {
    for (const button of document.querySelectorAll('[data-preset]')) {
      const match = presets[button.dataset.preset].every((v, i) => v === Number(labels[i].value));
      button.classList.toggle('selected', match);
      button.setAttribute('aria-pressed', String(match));
    }
    if (lastResult && !running) {
      $('status').textContent = 'Settings changed. Train again to update the results.';
      $('prediction-note').textContent = 'These predictions are from the previous run.';
      document.querySelectorAll('.example-row output').forEach(el => el.classList.add('stale'));
    }
  }

  document.querySelectorAll('[data-preset]').forEach(button => {
    button.addEventListener('click', () => {
      presets[button.dataset.preset].forEach((value, i) => { labels[i].value = value; });
      markEdited();
    });
  });
  document.querySelectorAll('input,select').forEach(input => input.addEventListener('input', markEdited));

  function drawPlot(canvas, points, series, logarithmic) {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(rect.width * ratio);
    canvas.height = Math.round(rect.height * ratio);
    const ctx = canvas.getContext('2d');
    ctx.scale(ratio, ratio);
    const width = rect.width, height = rect.height;
    const margin = { left: 42, right: 9, top: 12, bottom: 28 };
    const pw = width - margin.left - margin.right, ph = height - margin.top - margin.bottom;
    const finiteValues = points.flatMap(p => series.map(s => s.value(p))).filter(Number.isFinite);
    const transform = value => logarithmic ? Math.log10(Math.max(value, 1e-14)) : value;
    let lo = finiteValues.length ? Math.min(...finiteValues.map(transform)) : (logarithmic ? -4 : -1);
    let hi = finiteValues.length ? Math.max(...finiteValues.map(transform)) : (logarithmic ? 0 : 1);
    if (logarithmic) { lo = Math.floor(lo); hi = Math.ceil(hi); }
    if (hi - lo < 0.01) { lo -= 0.5; hi += 0.5; }
    if (!logarithmic) { const padding = (hi - lo) * 0.12; lo -= padding; hi += padding; }
    const maxStep = points.length ? Math.max(...points.map(p => p.step)) || 1 : 5000;
    const px = step => margin.left + step / maxStep * pw;
    const py = value => margin.top + (hi - transform(value)) / (hi - lo) * ph;
    ctx.font = '9px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#e3e6db';
    ctx.fillStyle = '#899184';
    const tickValues = [];
    if (logarithmic) {
      const interval = Math.max(1, Math.ceil((hi - lo) / 4));
      for (let value = hi; value >= lo; value -= interval) tickValues.push(value);
      if (tickValues[tickValues.length - 1] !== lo) tickValues.push(lo);
    } else {
      for (let i = 0; i <= 4; i++) tickValues.push(hi - i * (hi - lo) / 4);
    }
    for (const val of tickValues) {
      const y = margin.top + (hi - val) / (hi - lo) * ph;
      ctx.beginPath(); ctx.moveTo(margin.left, y); ctx.lineTo(width - margin.right, y); ctx.stroke();
      ctx.textAlign = 'right';
      ctx.fillText(logarithmic ? `1e${Math.round(val)}` : val.toFixed(1), margin.left - 8, y + 3);
    }
    ctx.textAlign = 'center';
    for (let i = 0; i <= 4; i++) {
      const step = maxStep * i / 4;
      ctx.fillText(step >= 1000 ? `${Number((step / 1000).toFixed(1))}k` : Math.round(step), px(step), height - 10);
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(margin.left - 1, margin.top - 1, pw + 2, ph + 2); ctx.clip();
    for (const s of series) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.7;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      let active = false;
      for (const point of points) {
        const value = s.value(point);
        if (!Number.isFinite(value)) { active = false; continue; }
        if (active) ctx.lineTo(px(point.step), py(value));
        else { ctx.moveTo(px(point.step), py(value)); active = true; }
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawCharts() {
    const points = lastResult?.trace || [];
    drawPlot($('loss-plot'), points, [{ color: colors[0], value: p => p.loss }], true);
    drawPlot($('weights-plot'), points, colors.map((color, i) => ({ color, value: p => weightsArray(p.weights)[i] })), false);
  }

  function showResult(result, settings) {
    lastResult = result;
    result.predictions.forEach((prediction, i) => {
      const output = $(`prediction-${i}`);
      output.textContent = displayNumber(prediction);
      output.classList.remove('stale');
    });
    $('prediction-note').textContent = `Predictions after ${settings.steps.toLocaleString()} native audio updates.`;
    $('initial-loss').textContent = displayNumber(result.initialLoss);
    $('final-loss').textContent = displayNumber(result.finalLoss);
    const reduction = result.initialLoss > 0 ? 100 * (1 - result.finalLoss / result.initialLoss) : 0;
    const reductionText = reduction > 99.99 && reduction < 100 ? '>99.99' : Math.abs(reduction).toFixed(2);
    $('loss-change').textContent = Number.isFinite(reduction) ? `${reductionText}% ${reduction >= 0 ? 'lower' : 'higher'} than the start` : 'Training diverged';
    $('render-time').textContent = result.renderMs >= 1000 ? `${(result.renderMs / 1000).toFixed(2)} s` : `${Math.round(result.renderMs)} ms`;
    const nodeCount = typeof result.nodes === 'number' ? result.nodes : Object.values(result.nodes || {}).filter(v => typeof v === 'number').reduce((a, b) => a + b, 0);
    $('node-count').textContent = nodeCount.toLocaleString();
    $('run-description').textContent = `Seed ${settings.seed} · ${settings.steps.toLocaleString()} steps · η ${settings.learningRate}`;
    $('verification-mark').textContent = result.passed ? '✓' : '!';
    $('verification-title').textContent = result.passed ? 'Audio matches the reference' : 'Reference check needs attention';
    $('verification-detail').textContent = `Maximum weight difference ${displayNumber(result.referenceMaxError)} · within-block spread ${displayNumber(result.blockMaxSpread)} · ${result.blockSize} samples per step at ${result.sampleRate.toLocaleString()} Hz.`;
    document.querySelector('.verification').classList.toggle('pass', Boolean(result.passed));
    document.querySelector('.verification').classList.toggle('fail', !result.passed);
    document.querySelector('.plots').classList.add('has-data');
    $('status').textContent = result.passed ? 'Finished. The rendered signals agree with the reference calculation.' : 'Finished, but the audio and reference calculations differ. See the check below.';
    drawCharts();
  }

  $('training-form').addEventListener('submit', async event => {
    event.preventDefault();
    if (running) return;
    $('status').classList.remove('error');
    const settings = {
      steps: Number($('steps').value),
      learningRate: Number($('learning-rate').value),
      seed: Number($('seed').value),
      labels: labels.map(input => Number(input.value)),
    };
    if (labels.some(input => input.value === '' || !input.checkValidity()) || settings.labels.some(value => !Number.isFinite(value))) {
      $('status').textContent = 'Choose four finite target values between −2 and 2.';
      $('status').classList.add('error');
      return;
    }
    if (!window.AudioLearner?.train) {
      $('status').textContent = 'The training engine could not load. Open this folder through a local web server.';
      $('status').classList.add('error');
      return;
    }
    running = true;
    document.querySelectorAll('button,input,select').forEach(control => { control.disabled = true; });
    $('train').firstElementChild.textContent = 'Rendering the training graph…';
    $('status').textContent = 'The audio engine is updating the weights. No sound is played.';
    try {
      await new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));
      const result = await window.AudioLearner.train(settings);
      showResult(result, settings);
    } catch (error) {
      $('status').textContent = `Could not complete this run: ${error.message || error}`;
      $('status').classList.add('error');
      console.error(error);
    } finally {
      running = false;
      document.querySelectorAll('button,input,select').forEach(control => { control.disabled = false; });
      $('train').firstElementChild.textContent = 'Train in the audio engine';
    }
  });

  let resizeTimer;
  window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(drawCharts, 100); });
  drawCharts();
})();
