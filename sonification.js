/* Optional music from captured predictions. This is playback, never training. */
(function (root) {
  'use strict';
  const beatSeconds = 0.42;
  const noteSeconds = 1.24;
  const motif = [60, 64, 67, 69, 67, 64, 62, 60]; // C major pentatonic.
  const leadSeconds = 0.05;
  const phraseSeconds = Number((leadSeconds + (motif.length - 1) * beatSeconds + noteSeconds + 0.01).toFixed(6));
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const midiHz = midi => 440 * Math.pow(2, (midi - 69) / 12);

  // Deterministic farthest-point sampling spreads the eight probes across the
  // displayed data. Labels are deliberately not used to choose or play notes.
  function selectProbes(points) {
    if (!Array.isArray(points) || points.length < 8) throw new Error('Music needs at least eight example points.');
    const pool = points.map(point => {
      const x = Array.from(point.x || []);
      if (x.length !== 2 || !x.every(Number.isFinite)) throw new Error('Music received an invalid example point.');
      return x;
    }).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const selected = [pool[0]], used = new Set([0]);
    while (selected.length < 8) {
      let best = -1, distance = -1;
      for (let i = 0; i < pool.length; i++) {
        if (used.has(i)) continue;
        const nearest = Math.min(...selected.map(p => (p[0] - pool[i][0]) ** 2 + (p[1] - pool[i][1]) ** 2));
        if (nearest > distance) { best = i; distance = nearest; }
      }
      used.add(best); selected.push(pool[best]);
    }
    const centre = selected.reduce((c, x) => [c[0] + x[0] / 8, c[1] + x[1] / 8], [0, 0]);
    return selected.sort((a, b) => Math.atan2(a[1] - centre[1], a[0] - centre[0]) - Math.atan2(b[1] - centre[1], b[0] - centre[0])).map(x => ({ x: x.slice() }));
  }

  function mapSnapshot(snapshot, probes, forward) {
    if (!snapshot || !snapshot.weights || typeof forward !== 'function' || probes.length !== 8) throw new Error('Music needs a captured checkpoint, eight probes and a prediction function.');
    return probes.map((point, index) => {
      const evaluated = forward(snapshot.weights, point.x);
      const prediction = typeof evaluated === 'number' ? evaluated : evaluated.prediction;
      if (!Number.isFinite(prediction)) throw new Error('This checkpoint has a non-finite prediction.');
      const confidence = clamp(Math.abs(prediction), 0, 1);
      const positive = prediction >= 0;
      const midi = motif[index] - (positive ? 0 : 12);
      return {
        index, x: point.x.slice(), prediction, confidence,
        class: positive ? 1 : -1,
        midi, frequency: midiHz(midi),
        timbre: positive ? 'soft bell' : 'low wood',
        attack: 0.012 + (1 - confidence) * 0.038,
        amplitude: 0.07 + confidence * 0.03,
        overtone: positive ? 0.015 + confidence * 0.02 : 0.01 + confidence * 0.008,
        pan: clamp(point.x[0] * 0.35, -0.4, 0.4)
      };
    });
  }

  // A phrase is a value object: all eight predictions are evaluated immediately
  // at one checkpoint. Later changes to the source weights cannot alter it.
  function mapPhrase({ snapshot, points, forward }) {
    const probes = selectProbes(points);
    const notes = mapSnapshot(snapshot, probes, forward).map((note, index) => ({
      ...note, onset: leadSeconds + index * beatSeconds,
      checkpointStep: Number.isFinite(snapshot.step) ? snapshot.step : null
    }));
    return { probes, notes, seconds: phraseSeconds, checkpointStep: notes[0].checkpointStep };
  }

  // Two sine partials give a rounded pluck, with no noise source or detuning.
  // Each note is bounded by 0.135 before master gain. At this tempo at most
  // three notes overlap; master gain never exceeds 0.6 (bound < 0.243).
  function scheduleNote(context, output, note, time, active, onComplete) {
    const panner = context.createStereoPanner();
    panner.pan.value = note.pan; panner.connect(output);
    const nodes = [panner], oscillators = [];
    let ended = 0;
    const voice = { stop(when) { for (const oscillator of oscillators) { try { oscillator.stop(when); } catch (_) {} } }, disconnect() { for (const node of nodes) node.disconnect(); } };
    for (let partial = 0; partial < 2; partial++) {
      const oscillator = context.createOscillator(), envelope = context.createGain();
      oscillator.type = 'sine'; oscillator.frequency.value = note.frequency * (partial + 1);
      const amplitude = partial === 0 ? note.amplitude : note.overtone;
      const length = partial === 0 ? noteSeconds : 0.58;
      envelope.gain.setValueAtTime(0, time);
      envelope.gain.linearRampToValueAtTime(amplitude, time + note.attack);
      envelope.gain.exponentialRampToValueAtTime(0.00001, time + length - 0.025);
      envelope.gain.linearRampToValueAtTime(0, time + length);
      oscillator.connect(envelope); envelope.connect(panner);
      nodes.push(oscillator, envelope); oscillators.push(oscillator);
      oscillator.onended = () => {
        ended++;
        if (ended === 2) { voice.disconnect(); if (active) active.delete(voice); if (onComplete) onComplete(); }
      };
      oscillator.start(time); oscillator.stop(time + length + 0.01);
    }
    if (active) active.add(voice);
    return voice;
  }

  function create(options = {}) {
    let context = null, master = null, timer = null, active = false, disposed = false;
    let version = 0, volume = 0.35, nextTime = 0, nextNote = 0;
    let probes = [], notes = [], predictionFunction = null, fixedPhrase = false;
    const voices = new Set(), noteTimers = new Set();
    const announce = () => { if (options.onStateChange) options.onStateChange(active); };
    function tick() {
      if (!active || !context) return;
      // A throttled background tab cannot accumulate a burst of overdue notes.
      if (nextTime < context.currentTime) nextTime = context.currentTime + 0.02;
      while (nextTime < context.currentTime + 0.12) {
        const note = notes[nextNote % notes.length];
        scheduleNote(context, master, note, nextTime, voices);
        if (options.onNote) options.onNote({ ...note, time: nextTime });
        nextNote++; nextTime += beatSeconds;
      }
      timer = setTimeout(tick, 30);
    }
    function stop() {
      version++; active = false;
      clearTimeout(timer); timer = null;
      for (const id of noteTimers) clearTimeout(id);
      noteTimers.clear();
      if (context && master) {
        const now = context.currentTime;
        master.gain.cancelScheduledValues(now);
        master.gain.setValueAtTime(master.gain.value, now);
        master.gain.linearRampToValueAtTime(0, now + 0.035);
        for (const voice of voices) voice.stop(now + 0.04);
      }
      announce();
    }
    async function openContext(current) {
      // Called only by explicit start/playPhrase, never by create or update.
      if (!context) {
        const AudioContext = root.AudioContext || root.webkitAudioContext;
        if (!AudioContext) throw new Error('This browser does not support audio playback.');
        context = new AudioContext();
        master = context.createGain(); master.gain.value = 0; master.connect(context.destination);
      }
      await context.resume();
      if (current !== version || disposed) return false;
      const now = context.currentTime;
      master.gain.cancelScheduledValues(now); master.gain.setValueAtTime(0, now);
      master.gain.linearRampToValueAtTime(volume * 0.6, now + 0.04);
      return true;
    }
    return {
      async playPhrase({ snapshot, points, forward }) {
        if (disposed) throw new Error('This music player has been disposed.');
        const phrase = mapPhrase({ snapshot, points, forward });
        stop();
        probes = phrase.probes; notes = phrase.notes; predictionFunction = null; fixedPhrase = true;
        const current = ++version;
        if (!await openContext(current)) return false;
        const startedAt = context.currentTime;
        active = true; announce();
        // Native audio scheduling fixes the complete phrase at one checkpoint.
        // JavaScript timers only highlight the currently audible probe.
        for (const [index, note] of notes.entries()) {
          const time = startedAt + note.onset;
          const last = index === notes.length - 1;
          scheduleNote(context, master, note, time, voices, last ? () => {
            if (current === version && active) stop();
          } : null);
          if (options.onNote) {
            const id = setTimeout(() => {
              noteTimers.delete(id);
              if (current === version && active) options.onNote({ ...note, x: note.x.slice(), time });
            }, Math.max(0, time - context.currentTime) * 1000);
            noteTimers.add(id);
          }
        }
        return true;
      },
      async start({ snapshot, points, forward }) {
        if (disposed) throw new Error('This music player has been disposed.');
        const selected = selectProbes(points);
        const mapped = mapSnapshot(snapshot, selected, forward);
        stop();
        probes = selected; notes = mapped; predictionFunction = forward; fixedPhrase = false;
        const current = ++version;
        if (!await openContext(current)) return false;
        const now = context.currentTime;
        nextTime = now + leadSeconds; nextNote = 0; active = true;
        announce(); tick();
        return true;
      },
      update(snapshot) {
        if (fixedPhrase || !probes.length || !predictionFunction) return;
        notes = mapSnapshot(snapshot, probes, predictionFunction);
      },
      setVolume(value) {
        if (!Number.isFinite(value)) return;
        volume = clamp(value, 0, 1);
        if (context && master && active) {
          const now = context.currentTime;
          master.gain.cancelScheduledValues(now); master.gain.setValueAtTime(master.gain.value, now);
          master.gain.linearRampToValueAtTime(volume * 0.6, now + 0.025);
        }
      },
      stop,
      async dispose() {
        stop(); disposed = true;
        if (context && context.state !== 'closed') await context.close();
        for (const voice of voices) voice.disconnect();
        voices.clear();
      },
      get playing() { return active; },
      get probes() { return probes.map(point => ({ x: point.x.slice() })); }
    };
  }

  // A silent offline render supports numerical verification and an optional
  // listenable test preview. It never creates or resumes a live AudioContext.
  async function renderPreview({ snapshots, points, forward, duration = 15, volume = 0.35, sampleRate = 44100 }) {
    if (!snapshots || !snapshots.length || !Number.isFinite(duration) || duration < 2 || duration > 60) throw new Error('Preview needs checkpoints and a duration between 2 and 60 seconds.');
    const OfflineAudioContext = root.OfflineAudioContext || root.webkitOfflineAudioContext;
    if (!OfflineAudioContext) throw new Error('Offline audio rendering is unavailable.');
    const context = new OfflineAudioContext(2, Math.ceil(duration * sampleRate), sampleRate);
    const master = context.createGain(); master.gain.value = clamp(volume, 0, 1) * 0.6; master.connect(context.destination);
    const probes = selectProbes(points), mapped = snapshots.map(snapshot => mapSnapshot(snapshot, probes, forward));
    const notes = [];
    for (let index = 0, time = 0.05; time + noteSeconds < duration; index++, time += beatSeconds) {
      const checkpoint = Math.min(mapped.length - 1, Math.floor(time / (duration - noteSeconds) * mapped.length));
      const note = mapped[checkpoint][index % 8];
      scheduleNote(context, master, note, time);
      notes.push({ time, checkpoint, midi: note.midi, confidence: note.confidence });
    }
    const buffer = await context.startRendering();
    return { buffer, notes, probes, ...signalStats(buffer) };
  }

  function signalStats(buffer) {
    let peak = 0, squares = 0, sum = 0, finite = true;
    for (let channel = 0; channel < buffer.numberOfChannels; channel++) for (const value of buffer.getChannelData(channel)) {
      finite = finite && Number.isFinite(value); peak = Math.max(peak, Math.abs(value)); squares += value * value; sum += value;
    }
    const count = buffer.length * buffer.numberOfChannels;
    return { peak, rms: Math.sqrt(squares / count), mean: sum / count, finite };
  }

  async function renderPhrase({ snapshot, points, forward, volume = 0.35, sampleRate = 44100 }) {
    const phrase = mapPhrase({ snapshot, points, forward });
    const OfflineAudioContext = root.OfflineAudioContext || root.webkitOfflineAudioContext;
    if (!OfflineAudioContext) throw new Error('Offline audio rendering is unavailable.');
    const context = new OfflineAudioContext(2, Math.ceil(phraseSeconds * sampleRate), sampleRate);
    const master = context.createGain(); master.gain.value = clamp(volume, 0, 1) * 0.6; master.connect(context.destination);
    for (const note of phrase.notes) scheduleNote(context, master, note, note.onset);
    const buffer = await context.startRendering();
    return { ...phrase, buffer, ...signalStats(buffer) };
  }

  const api = { create, selectProbes, mapSnapshot, mapPhrase, renderPreview, renderPhrase, beatSeconds, noteSeconds, phraseSeconds, motif: motif.slice() };
  root.StreamSonification = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(globalThis);
