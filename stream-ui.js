(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const boundary = $('boundary');
  const lossCanvas = $('stream-loss');
  const slider = $('checkpoint');
  const replay = $('replay');
  const resultSection = document.querySelector('.stream-results');
  const state = {
    result: null, runConfig: null, completedAt: null, recorded: false, provenance: null,
    snapshots: [], losses: [], metrics: new Map(), index: 0, points: 'train',
    running: false, playing: false, timer: null, frame: null,
    soundingProbe: -1, audioPending: false, audioStage: null,
    heatmaps: new Map(), bounds: { xmin: -2, xmax: 2, ymin: -1.5, ymax: 1.5 }
  };
  const phraseButtons = Array.from(document.querySelectorAll('[data-listen-stage]'));
  const MUSIC_READY = 'Compare the same eight notes before, halfway through, and after training. Each phrase holds one checkpoint.';
  let listenRequest = 0, quickDownloadUrl;
  const music = window.StreamSonification.create({
    onStateChange(active) {
      if (!active) {
        state.soundingProbe = -1;
        $('music-note').textContent = '';
        if (!state.audioPending) {
          state.audioStage = null;
          $('music-status').textContent = MUSIC_READY;
        }
      }
      syncControls(); queueDraw();
    },
    onNote(note) {
      state.soundingProbe = note.index;
      $('music-note').textContent = `Probe ${note.index + 1} · ${note.timbre}`;
      queueDraw();
    }
  });
  const number = n => Number(n).toLocaleString(undefined, { maximumFractionDigits: 0 });
  const lossText = n => !Number.isFinite(n) ? '—' : n < 0.001 && n !== 0 ? n.toExponential(2) : n.toFixed(4);
  const duration = n => !Number.isFinite(n) ? '—' : n < 1000 ? `${Math.round(n)} ms` : `${(n / 1000).toFixed(2)} s`;
  const accuracy = n => Number.isFinite(n) ? `${(n * 100).toFixed(1)}%` : '—';
  const prediction = (weights, x) => {
    const value = window.StreamReference.forward(weights, x);
    return typeof value === 'number' ? value : value.prediction;
  };
  function canvasContext(canvas) {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, rect.width), h = Math.max(1, rect.height);
    const pw = Math.round(w * ratio), ph = Math.round(h * ratio);
    if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }
  function inferBounds(data) {
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const point of data) {
      xmin = Math.min(xmin, point.x[0]); xmax = Math.max(xmax, point.x[0]);
      ymin = Math.min(ymin, point.x[1]); ymax = Math.max(ymax, point.x[1]);
    }
    if (!Number.isFinite(xmin)) return state.bounds;
    const dx = Math.max(xmax - xmin, 0.5), dy = Math.max(ymax - ymin, 0.5);
    return { xmin: xmin - dx * 0.12, xmax: xmax + dx * 0.12, ymin: ymin - dy * 0.18, ymax: ymax + dy * 0.18 };
  }
  function heatmap(index) {
    if (state.heatmaps.has(index)) return state.heatmaps.get(index);
    const size = 96, { xmin, xmax, ymin, ymax } = state.bounds;
    const image = document.createElement('canvas'); image.width = size; image.height = size;
    const ctx = image.getContext('2d'), pixels = ctx.createImageData(size, size), values = new Float32Array(size * size);
    const weights = state.snapshots[index].weights;
    for (let iy = 0; iy < size; iy++) {
      for (let ix = 0; ix < size; ix++) {
        const p = prediction(weights, [xmin + ix / (size - 1) * (xmax - xmin), ymax - iy / (size - 1) * (ymax - ymin)]);
        values[iy * size + ix] = p;
        const colour = p < 0 ? [102, 163, 149] : [224, 171, 115];
        const amount = Number.isFinite(p) ? Math.min(0.72, Math.abs(p) * 0.42) : 0;
        const base = [249, 248, 239], offset = (iy * size + ix) * 4;
        for (let c = 0; c < 3; c++) pixels.data[offset + c] = Math.round(base[c] + (colour[c] - base[c]) * amount);
        pixels.data[offset + 3] = 255;
      }
    }
    ctx.putImageData(pixels, 0, 0);
    const entry = { image, values, size };
    state.heatmaps.set(index, entry);
    return entry;
  }
  function drawBoundary() {
    const { ctx, w, h } = canvasContext(boundary);
    const left = 29, top = 8, pw = Math.max(w - 38, 1), ph = Math.max(h - 33, 1);
    const { xmin, xmax, ymin, ymax } = state.bounds;
    const px = x => left + (x - xmin) / (xmax - xmin) * pw;
    const py = y => top + (ymax - y) / (ymax - ymin) * ph;
    ctx.fillStyle = '#f2f3e9'; ctx.fillRect(left, top, pw, ph);
    let map;
    if (state.snapshots.length) {
      map = heatmap(state.index);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(map.image, left, top, pw, ph);
    }
    ctx.font = '9px ui-sans-serif, system-ui, sans-serif'; ctx.fillStyle = '#8b9586';
    ctx.lineWidth = 0.6; ctx.strokeStyle = '#87977b22';
    for (let i = 0; i <= 4; i++) {
      const x = xmin + i / 4 * (xmax - xmin), y = ymin + i / 4 * (ymax - ymin);
      ctx.beginPath(); ctx.moveTo(px(x), top); ctx.lineTo(px(x), top + ph); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(left, py(y)); ctx.lineTo(left + pw, py(y)); ctx.stroke();
      ctx.textAlign = 'center'; ctx.fillText(x.toFixed(1), px(x), top + ph + 17);
      ctx.textAlign = 'right'; ctx.fillText(y.toFixed(1), left - 7, py(y) + 3);
    }
    if (!map) {
      ctx.fillStyle = '#74856f'; ctx.textAlign = 'center'; ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
      ctx.fillText('Load a recording or train the graph to see its boundary.', left + pw / 2, top + ph / 2);
      return;
    }
    // Interpolate the zero-prediction contour on the same displayed grid.
    ctx.strokeStyle = '#52756588'; ctx.lineWidth = 1.1; ctx.beginPath();
    const N = map.size, value = (x, y) => map.values[y * N + x];
    for (let y = 0; y < N - 1; y++) for (let x = 0; x < N - 1; x++) {
      const corners = [[x,y],[x+1,y],[x+1,y+1],[x,y+1]], crosses = [];
      for (let i = 0; i < 4; i++) {
        const a = corners[i], b = corners[(i + 1) % 4], va = value(...a), vb = value(...b);
        if ((va < 0) !== (vb < 0)) {
          const f = va / (va - vb);
          crosses.push([left + (a[0] + f * (b[0] - a[0])) / (N - 1) * pw, top + (a[1] + f * (b[1] - a[1])) / (N - 1) * ph]);
        }
      }
      for (let i = 0; i + 1 < crosses.length; i += 2) { ctx.moveTo(...crosses[i]); ctx.lineTo(...crosses[i + 1]); }
    }
    ctx.stroke();
    const train = state.result.trainData || [], test = state.result.testData || [];
    const drawPoints = (data, heldOut) => {
      for (const point of data) {
        ctx.beginPath(); ctx.arc(px(point.x[0]), py(point.x[1]), heldOut ? 3.2 : 2.6, 0, Math.PI * 2);
        ctx.fillStyle = point.y < 0 ? '#177b71' : '#c87e41';
        ctx.strokeStyle = heldOut ? ctx.fillStyle : '#fffef9'; ctx.lineWidth = heldOut ? 1.25 : 0.8;
        if (!heldOut) ctx.fill(); else { ctx.fillStyle = '#fffef9c9'; ctx.fill(); }
        ctx.stroke();
      }
    };
    if (state.points === 'train' || state.points === 'both') drawPoints(train, false);
    if (state.points === 'test' || state.points === 'both') drawPoints(test, true);
    if (music.playing) music.probes.forEach((point, index) => {
      ctx.beginPath(); ctx.arc(px(point.x[0]), py(point.x[1]), index === state.soundingProbe ? 11 : 8, 0, Math.PI * 2);
      ctx.fillStyle = index === state.soundingProbe ? '#173f38' : '#fffef9'; ctx.fill();
      ctx.strokeStyle = '#173f38'; ctx.lineWidth = 1.3; ctx.stroke();
      ctx.font = 'bold 10px ui-sans-serif, system-ui, sans-serif'; ctx.textAlign = 'center';
      ctx.fillStyle = index === state.soundingProbe ? '#fffef9' : '#173f38'; ctx.fillText(String(index + 1), px(point.x[0]), py(point.x[1]) + 3);
    });
    $('point-count').textContent = state.points === 'both' ? `${number(train.length)} filled · ${number(test.length)} held-out rings` : `${number(state.points === 'train' ? train.length : test.length)} ${state.points === 'train' ? 'training points' : 'held-out points'}`;
    boundary.setAttribute('aria-label', `Decision boundary after ${number(state.snapshots[state.index].step)} updates, displaying ${state.points === 'train' ? 'training' : state.points === 'test' ? 'held-out' : 'training and held-out'} examples. Teal is class minus one; amber is class plus one.`);
  }
  function drawLoss() {
    const { ctx, w, h } = canvasContext(lossCanvas);
    const l = 34, t = 12, pw = Math.max(w - l - 9, 1), ph = Math.max(h - t - 25, 1);
    ctx.font = '8px ui-sans-serif, system-ui, sans-serif'; ctx.fillStyle = '#8b9586';
    if (!state.losses.length) {
      ctx.textAlign = 'center'; ctx.fillText('Captured losses appear after training.', w / 2, h / 2); return;
    }
    const values = state.losses.map(v => Math.log10(Math.max(v, 1e-9)));
    let lo = Math.floor(Math.min(...values)), hi = Math.ceil(Math.max(...values));
    if (lo === hi) { lo -= 1; hi += 1; }
    const lastStep = state.snapshots.at(-1).step || 1;
    const x = step => l + step / lastStep * pw, y = value => t + (hi - value) / (hi - lo) * ph;
    for (let i = 0; i < 4; i++) {
      const exponent = lo + i / 3 * (hi - lo), yy = y(exponent);
      ctx.strokeStyle = '#dce1d3'; ctx.lineWidth = 0.6; ctx.beginPath(); ctx.moveTo(l, yy); ctx.lineTo(l + pw, yy); ctx.stroke();
      ctx.textAlign = 'right'; ctx.fillText(Math.pow(10, exponent).toExponential(0), l - 6, yy + 3);
    }
    ctx.textAlign = 'left'; ctx.fillText('0', l, t + ph + 16); ctx.textAlign = 'right'; ctx.fillText(number(lastStep), l + pw, t + ph + 16);
    ctx.beginPath(); values.forEach((v, i) => { if (i === 0) ctx.moveTo(x(state.snapshots[i].step), y(v)); else ctx.lineTo(x(state.snapshots[i].step), y(v)); });
    ctx.strokeStyle = '#177b71'; ctx.lineWidth = 1.8; ctx.stroke();
    const cx = x(state.snapshots[state.index].step), cy = y(values[state.index]);
    ctx.strokeStyle = '#177b7144'; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(cx, t); ctx.lineTo(cx, t + ph); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(cx, cy, 3, 0, Math.PI * 2); ctx.fillStyle = '#177b71'; ctx.fill();
  }
  function draw() { drawBoundary(); drawLoss(); }
  function queueDraw() { if (!state.frame) state.frame = requestAnimationFrame(() => { state.frame = null; draw(); }); }
  function checkpointMetrics(index) {
    if (!state.metrics.has(index)) {
      const weights = state.snapshots[index].weights;
      state.metrics.set(index, {
        train: StreamReference.metrics(weights, state.result.trainData),
        test: StreamReference.metrics(weights, state.result.testData)
      });
    }
    return state.metrics.get(index);
  }
  function setCheckpoint(index) {
    if (!state.snapshots.length) return;
    state.index = Math.max(0, Math.min(state.snapshots.length - 1, Math.round(index)));
    slider.value = state.index;
    $('checkpoint-label').textContent = `${number(state.snapshots[state.index].step)} updates`;
    const metrics = checkpointMetrics(state.index);
    $('test-accuracy').textContent = accuracy(metrics.test.accuracy);
    $('train-accuracy').textContent = accuracy(metrics.train.accuracy);
    $('accuracy-baseline').textContent = `Held out: ${accuracy(state.result.initialTestAccuracy)} initially → ${accuracy(state.result.testAccuracy)} finally. Cards show the selected checkpoint.`;
    queueDraw();
  }
  function syncControls() {
    const hasRun = state.snapshots.length > 0;
    $('stream-form').querySelectorAll('input,select,button').forEach(el => { el.disabled = state.running; });
    $('stream-load').disabled = state.running;
    $('quick-verify').disabled = state.running;
    $('stream-export').disabled = state.running || !hasRun;
    $('watch-replay').disabled = state.running || !hasRun;
    slider.disabled = state.running || !hasRun;
    replay.disabled = state.running || state.snapshots.length < 2;
    phraseButtons.forEach(button => {
      button.disabled = state.running || !hasRun;
      button.setAttribute('aria-pressed', String(state.audioStage === button.dataset.listenStage && (music.playing || state.audioPending)));
    });
    $('music-stop').disabled = !(music.playing || state.audioPending);
  }
  function stopPlayback() {
    listenRequest++;
    state.audioPending = false; state.audioStage = null;
    state.playing = false; clearTimeout(state.timer); state.timer = null;
    music.stop();
    $('music-status').textContent = MUSIC_READY;
    replay.textContent = '▶'; replay.setAttribute('aria-label', 'Play captured training checkpoints');
    syncControls();
  }
  function playNext() {
    if (!state.playing) return;
    if (state.index >= state.snapshots.length - 1) { stopPlayback(); return; }
    setCheckpoint(state.index + 1);
    // Spread the saved checkpoints across fifteen seconds, independent of their count.
    if (state.index === state.snapshots.length - 1) { stopPlayback(); return; }
    state.timer = setTimeout(playNext, 15000 / Math.max(1, state.snapshots.length - 1));
  }
  function startReplay(fromBeginning = false) {
    if (state.running || !state.snapshots.length) return;
    stopPlayback();
    if (fromBeginning || state.index >= state.snapshots.length - 1) setCheckpoint(0);
    state.playing = true; replay.textContent = 'Ⅱ'; replay.setAttribute('aria-label', 'Pause checkpoint replay');
    state.timer = setTimeout(playNext, 15000 / Math.max(1, state.snapshots.length - 1));
  }
  $('watch-replay').addEventListener('click', () => {
    startReplay(true);
    resultSection.scrollIntoView({ block: 'start', behavior: 'instant' });
  });
  document.querySelector('a[href="#run-yourself"]').addEventListener('click', () => {
    document.querySelector('#run-yourself details').open = true;
  });
  replay.addEventListener('click', () => {
    if (state.playing) stopPlayback(); else startReplay();
  });
  slider.addEventListener('input', () => { stopPlayback(); setCheckpoint(Number(slider.value)); });
  function stageIndex(stage) {
    if (stage === 'before') return 0;
    if (stage === 'after') return state.snapshots.length - 1;
    const target = state.snapshots.at(-1).step / 2;
    return state.snapshots.reduce((best, snapshot, index) =>
      Math.abs(snapshot.step - target) < Math.abs(state.snapshots[best].step - target) ? index : best, 0);
  }
  phraseButtons.forEach(button => button.addEventListener('click', async () => {
    if (state.running || !state.snapshots.length) return;
    const stage = button.dataset.listenStage;
    stopPlayback();
    const request = ++listenRequest;
    setCheckpoint(stageIndex(stage));
    state.audioPending = true; state.audioStage = stage; syncControls();
    $('music-status').textContent = 'Starting the fixed-checkpoint phrase…';
    try {
      const started = await music.playPhrase({
        snapshot: state.snapshots[state.index], points: state.result.testData, forward: StreamReference.forward
      });
      if (request !== listenRequest) return;
      if (!started || document.hidden) { stopPlayback(); return; }
      $('music-status').textContent = `${stage === 'halfway' ? 'Halfway' : stage === 'before' ? 'Before' : 'After'} · ${number(state.snapshots[state.index].step)} updates. Eight notes, one fixed checkpoint; the timeline is paused.`;
    } catch (error) {
      if (request === listenRequest) { stopPlayback(); $('music-status').textContent = `Sound unavailable: ${error.message || error}. Silent replay still works.`; }
    } finally {
      if (request === listenRequest) { state.audioPending = false; syncControls(); }
    }
  }));
  $('music-stop').addEventListener('click', stopPlayback);
  $('music-volume').addEventListener('input', () => music.setVolume(Number($('music-volume').value) / 100));
  document.querySelectorAll('[data-points]').forEach(button => button.addEventListener('click', () => {
    state.points = button.dataset.points;
    document.querySelectorAll('[data-points]').forEach(item => {
      const selected = item === button; item.classList.toggle('selected', selected); item.setAttribute('aria-pressed', String(selected));
    });
    queueDraw();
  }));
  function countNodes(nodes) {
    if (Number.isFinite(nodes)) return number(nodes);
    if (!nodes || typeof nodes !== 'object') return '—';
    const explicit = nodes.total ?? nodes.count;
    return number(Number.isFinite(explicit) ? explicit : Object.values(nodes).filter(Number.isFinite).reduce((a, b) => a + b, 0));
  }
  function showAudit(result) {
    const passed = result.passed === true;
    $('stream-audit').className = `stream-audit ${passed ? 'pass' : 'fail'}`;
    $('stream-audit-mark').textContent = passed ? '✓' : '!';
    $('stream-audit-title').textContent = passed ? `This ${state.recorded ? 'recorded ' : ''}run passed the independent reference check` : 'Unverified run — audio updates did not pass the reference check';
    const local = Number.isFinite(result.oneStepMaxError) ? result.oneStepMaxError.toExponential(2) : 'unavailable';
    const predicted = result.predictionMaxError ?? result.predictionError;
    const predictionNote = Number.isFinite(predicted) ? ` Prediction error: ${predicted.toExponential(2)}.` : '';
    $('stream-audit-detail').textContent = `Maximum checked one-step weight error: ${local}.${predictionNote}${state.recorded ? ' These checks belong to the saved Chromium run and do not validate your current browser.' : ''}${result.warning ? ` ${result.warning}` : ''}${passed ? '' : ' Accuracy and the boundary are shown for diagnosis, not as a validated training result.'}`;
    resultSection.classList.toggle('unverified', !passed);
  }
  function useResult(result, config, options = {}) {
    state.result = result;
    state.runConfig = { ...config };
    state.completedAt = options.completedAt || new Date().toISOString();
    state.recorded = options.recorded === true;
    state.provenance = state.recorded ? options.provenance || null : window.AudioLearnBuild || null;
    const snapshots = Array.from(result.snapshots || []).filter(s => s && s.weights && Number.isFinite(s.step)).sort((a, b) => a.step - b.step);
    if (!snapshots.length || snapshots[0].step !== 0) snapshots.unshift({ step: 0, weights: result.initialWeights, loss: result.initialTrainLoss });
    if (snapshots.at(-1).step !== result.steps) snapshots.push({ step: result.steps || config.steps, weights: result.finalWeights, loss: result.finalTrainLoss });
    state.snapshots = snapshots.filter(s => s.weights);
    if (!state.snapshots.length) throw new Error('The audio engine returned no captured weights.');
    state.losses = state.snapshots.map(s => {
      if (Number.isFinite(s.loss)) return s.loss;
      const data = result.trainData || [];
      return data.length ? data.reduce((sum, point) => sum + (prediction(s.weights, point.x) - point.y) ** 2, 0) / (2 * data.length) : NaN;
    });
    state.bounds = inferBounds([...(result.trainData || []), ...(result.testData || [])]); state.heatmaps.clear(); state.metrics.clear();
    slider.max = state.snapshots.length - 1; slider.disabled = false; replay.disabled = state.snapshots.length < 2;
    $('stream-initial-loss').textContent = lossText(result.initialTrainLoss); $('stream-final-loss').textContent = lossText(result.finalTrainLoss);
    $('stream-parameters').textContent = number(result.parameters || 337); $('stream-nodes').textContent = countNodes(result.nodes);
    $('stream-render-time').textContent = duration(result.renderMs); $('stream-audit-time').textContent = duration(result.auditMs);
    $('stream-run-label').textContent = `${state.recorded ? 'Recorded Chromium run · ' : ''}${number(result.steps || config.steps)} updates · seed ${config.seed} · η ${config.learningRate}`;
    document.querySelector('.stream-loss-panel .plot-title>span').textContent = 'HALF-MSE · LOG SCALE';
    const sourcePill = document.createElement('span'); sourcePill.className = 'recorded-pill';
    sourcePill.textContent = state.recorded ? 'Recorded example' : 'Fresh browser run';
    $('watch-caption').replaceChildren(sourcePill, document.createTextNode(' Silent replay · choose a musical snapshot below.'));
    showAudit(result); setCheckpoint(state.snapshots.length - 1);
    StreamInspection.render($('update-inspector'), { result, config, recorded: state.recorded });
    syncControls();
  }
  function progress(message) {
    if (typeof message === 'string') $('stream-status').textContent = message;
    else if (message && typeof message === 'object') {
      if (message.message) $('stream-status').textContent = String(message.message);
      else if (message.stage) $('stream-status').textContent = String(message.stage);
    }
  }
  $('stream-export').addEventListener('click', () => {
    if (!state.result || state.running) return;
    const report = {
      format: 'audio-learn-stream-run-v1',
      completedAt: state.completedAt,
      exportedAt: new Date().toISOString(),
      displaySource: state.recorded ? 'recorded-chromium-run' : 'fresh-browser-run',
      provenance: state.provenance,
      configuration: state.runConfig,
      result: state.result
    };
    const json = JSON.stringify(report, (_key, value) => ArrayBuffer.isView(value) ? Array.from(value) : value, 2);
    const url = URL.createObjectURL(new Blob([json], { type: 'application/json' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = `audio-learn-seed-${state.runConfig.seed}-${state.runConfig.steps}-updates-${state.completedAt.replace(/[:.]/g, '-')}.json`;
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  });
  async function loadRecorded() {
    if (state.running) return;
    stopPlayback(); state.running = true; syncControls();
    $('stream-load').textContent = 'Loading recorded example…';
    $('stream-status').className = 'status';
    $('stream-status').textContent = 'Loading a recorded Chromium run. No training or sound has started.';
    try {
      const response = await fetch('results/stream-chromium.json');
      if (!response.ok) throw new Error(`The saved example could not be loaded (${response.status}).`);
      const report = await response.json();
      if (report.format !== 'audio-learn-stream-run-v1' || !report.result || !report.configuration) throw new Error('The saved example has an unsupported format.');
      useResult(report.result, report.configuration, { recorded: true, completedAt: report.completedAt, provenance: report.provenance });
      $('stream-status').textContent = 'Recorded example ready. Watch the 15-second replay, compare a phrase, or run a fresh check below.';
    } catch (error) {
      $('stream-status').textContent = `Could not load the recorded example: ${error.message || error}. Retry below or run your own experiment.`;
      $('stream-status').classList.add('error');
      if (!state.result) {
        $('watch-caption').textContent = 'Recording unavailable. Retry below or open Run it yourself.';
        $('stream-run-label').textContent = 'Recording could not be loaded';
        $('stream-audit').className = 'stream-audit fail';
        $('stream-audit-mark').textContent = '!';
        $('stream-audit-title').textContent = 'The recorded example is unavailable';
        $('stream-audit-detail').textContent = $('stream-status').textContent;
        $('update-inspector').textContent = 'Load a recording or finish a fresh run to inspect its first weight update.';
      }
    } finally {
      state.running = false; $('stream-load').textContent = 'Reload recorded example'; syncControls();
    }
  }
  $('stream-load').addEventListener('click', loadRecorded);
  $('stream-form').addEventListener('submit', async event => {
    event.preventDefault(); if (state.running) return;
    stopPlayback(); state.running = true; syncControls();
    const config = { seed: Number($('stream-seed').value), steps: Number($('stream-steps').value), learningRate: Number($('stream-rate').value) };
    resultSection.classList.add('is-running');
    $('stream-status').className = 'status'; $('stream-status').textContent = 'Building the native graph. A full training run may take a few minutes…';
    $('stream-train').firstElementChild.textContent = 'Training and checking…';
    $('stream-audit').className = 'stream-audit pending'; $('stream-audit-mark').textContent = '○';
    $('stream-audit-title').textContent = 'New run in progress';
    $('stream-audit-detail').textContent = state.result ? 'The previous result remains visible until this run finishes. Its replacement has not been verified yet.' : 'The reference audit runs after native audio rendering.';
    try {
      await new Promise(resolve => setTimeout(resolve, 30));
      const result = await StreamAudio.train({ ...config, onProgress: progress });
      useResult(result, config);
      $('stream-status').textContent = result.passed ? 'Fresh run finished and audited. Replay the captured checkpoints or inspect its first update.' : 'The fresh run failed its numerical audit. Treat its displayed results as unverified.';
      $('stream-status').classList.toggle('error', !result.passed);
    } catch (error) {
      $('stream-status').textContent = `Could not complete this run: ${error.message || error}`; $('stream-status').classList.add('error');
      $('stream-audit').className = 'stream-audit fail'; $('stream-audit-mark').textContent = '!'; $('stream-audit-title').textContent = 'This run did not complete';
      $('stream-audit-detail').textContent = 'Any visible plot belongs to the previous run. No replacement result was produced.';
    } finally {
      state.running = false; syncControls(); resultSection.classList.remove('is-running');
      $('stream-train').firstElementChild.textContent = 'Train in the audio engine';
    }
  });
  $('quick-verify').addEventListener('click', async () => {
    if (state.running) return;
    stopPlayback(); state.running = true; syncControls();
    $('quick-verify').textContent = 'Checking this browser…';
    $('quick-status').className = 'quick-status';
    $('quick-status').textContent = 'Running fresh native updates. The displayed classifier is kept separate.';
    $('quick-download').hidden = true;
    const started = performance.now(), cases = [];
    try {
      for (const config of [{ name: 'First update', steps: 1 }, { name: 'Zero learning rate', steps: 32, learningRate: 0 }, { name: 'Streamed updates', steps: 300 }]) {
        const run = await StreamAudio.train({ ...config, seed: 1, onProgress: message => {
          $('quick-status').textContent = `${config.name}: ${message}`;
        }});
        const { snapshots, trainData, testData, ...summary } = run;
        const controlPassed = config.learningRate !== 0 || run.finalWeights.every((w, i) => w === run.initialWeights[i]);
        cases.push({ name: config.name, ...summary, checksPassed: run.passed && controlPassed });
      }
      const passed = cases.every(item => item.checksPassed);
      const report = { format: 'audio-learn-quick-check-v1', completedAt: new Date().toISOString(), provenance: window.AudioLearnBuild || null, ok: passed, cases };
      if (quickDownloadUrl) URL.revokeObjectURL(quickDownloadUrl);
      quickDownloadUrl = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
      $('quick-download').href = quickDownloadUrl;
      $('quick-download').download = 'audio-learn-browser-check.json'; $('quick-download').hidden = false;
      $('quick-status').textContent = passed
        ? `Passed all three native checks in ${duration(performance.now() - started)}. Checked ${number(cases.reduce((sum, item) => sum + item.auditedParameterUpdates, 0))} parameter updates, including the zero-rate control. This short check does not establish full convergence or validate the recorded run in this browser.`
        : 'This browser failed at least one native numerical check. The recorded example remains available; download the check report for details.';
      $('quick-status').classList.toggle('error', !passed);
    } catch (error) {
      $('quick-status').textContent = `The native check could not finish: ${error.message || error}. The recorded example remains available.`;
      $('quick-status').classList.add('error');
    } finally {
      state.running = false; $('quick-verify').textContent = 'Check this browser'; syncControls();
    }
  });
  window.addEventListener('pagehide', stopPlayback);
  window.addEventListener('resize', queueDraw);
  document.addEventListener('visibilitychange', () => { if (document.hidden) stopPlayback(); });
  queueDraw();
  void loadRecorded();
})();
