/* These checks cover musical mapping and the absence of an autoplay context. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const music = require('./sonification.js');
const reference = require('./stream-reference.js');
const report = JSON.parse(fs.readFileSync(path.join(__dirname, 'results/stream-chromium.json'), 'utf8'));
const result = report.result;
let contextsCreated = 0;
global.AudioContext = class { constructor() { contextsCreated++; throw new Error('Context should not be constructed by these checks.'); } };
const player = music.create();
player.setVolume(0.4); player.stop();
assert.equal(contextsCreated, 0, 'creating and stopping a player must not open audio');
const probes = music.selectProbes(result.testData);
assert.equal(probes.length, 8);
assert.deepEqual(probes, music.selectProbes(result.testData));
assert.deepEqual(probes, music.selectProbes(result.testData.map(p => ({x:p.x,y:-p.y}))), 'labels must not influence music');
for (const snapshot of result.snapshots) {
  const notes = music.mapSnapshot(snapshot, probes, reference.forward);
  assert.deepEqual(notes, music.mapSnapshot(snapshot, probes, reference.forward));
  for (const note of notes) {
    assert.ok([0,2,4,7,9].includes(note.midi % 12));
    assert.ok(note.midi >= 48 && note.midi <= 69);
    assert.ok(note.frequency >= 130 && note.frequency <= 440);
    assert.ok(note.confidence >= 0 && note.confidence <= 1);
    assert.ok(note.amplitude + note.overtone <= 0.135);
    assert.equal(note.class, note.prediction >= 0 ? 1 : -1);
  }
}
assert.throws(() => music.mapSnapshot({weights:[0]}, probes, () => NaN), /non-finite/);
console.log(`PASS: ${result.snapshots.length} captured checkpoints × 8 probes; bounded pentatonic notes, label-independent deterministic mapping, no autoplay.`);

const before = result.snapshots[0], after = result.snapshots.at(-1);
const phrase = music.mapPhrase({snapshot: before, points: result.testData, forward: reference.forward});
assert.equal(phrase.notes.length, 8, 'one phrase must have exactly eight notes');
assert.equal(phrase.seconds, music.phraseSeconds);
phrase.notes.forEach((note, i) => {
  assert.equal(note.onset, 0.05 + i * music.beatSeconds);
  assert.equal(note.checkpointStep, before.step);
});
assert.deepEqual(phrase.probes, music.mapPhrase({snapshot: after, points: result.testData, forward: reference.forward}).probes, 'comparison phrases must use identical probe positions');
const mutable = {step: before.step, weights: before.weights.slice()};
const detached = music.mapPhrase({snapshot: mutable, points: result.testData, forward: reference.forward});
mutable.weights.fill(999);
assert.deepEqual(detached, phrase, 'mapped phrase must not retain mutable weight references');

// A scheduling fake tests lifecycle and cancellation, not the sound renderer.
// Native signal level checks remain in sonification-test.html.
const vm = require('node:vm');
const scheduledTimers = new Map();
let timerSequence = 0, resumeWait = null, fakeContext;
const fakeParam = () => ({value: 0, setValueAtTime(v) { this.value = v; }, linearRampToValueAtTime(v) { this.value = v; }, exponentialRampToValueAtTime(v) { this.value = v; }, cancelScheduledValues() {}});
const fakeNode = () => ({connect() {}, disconnect() {}});
class FakeAudioContext {
  constructor() { this.currentTime = 0; this.state = 'running'; this.destination = {}; this.oscillators = []; fakeContext = this; }
  resume() { return resumeWait || Promise.resolve(); }
  close() { this.state = 'closed'; return Promise.resolve(); }
  createGain() { return {...fakeNode(), gain: fakeParam()}; }
  createStereoPanner() { return {...fakeNode(), pan: fakeParam()}; }
  createOscillator() {
    const node = {...fakeNode(), frequency: fakeParam(), stops: [], start(time) { this.startsAt = time; }, stop(time) { this.stops.push(time); }};
    this.oscillators.push(node); return node;
  }
}
const scope = {
  AudioContext: FakeAudioContext,
  setTimeout(callback, delay) { const id = ++timerSequence; scheduledTimers.set(id, {callback, delay}); return id; },
  clearTimeout(id) { scheduledTimers.delete(id); }
};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, 'sonification.js'), 'utf8'), scope);
(async () => {
  const heard = [], states = [];
  const subject = scope.StreamSonification.create({onNote:n=>heard.push(n), onStateChange:active=>states.push(active)});
  assert.equal(fakeContext, undefined, 'construction must not open an audio context');
  let forwards = 0;
  const snapshot = {step: before.step, weights: before.weights.slice()};
  const started = subject.playPhrase({snapshot, points:result.testData, forward:(...args)=>{forwards++;return reference.forward(...args);}});
  snapshot.weights.fill(999); // Resume is asynchronous; mapping must already be fixed.
  assert.equal(await started, true);
  assert.equal(forwards, 8, 'all predictions are evaluated exactly once before playback');
  assert.equal(fakeContext.oscillators.length, 16, 'eight two-partial notes must be scheduled');
  assert.equal(heard.length, 0, 'onNote must not fire for all notes at scheduling time');
  assert.equal(scheduledTimers.size, 8);
  fakeContext.oscillators.forEach((oscillator, i) => {
    assert.equal(oscillator.startsAt, phrase.notes[Math.floor(i / 2)].onset);
    assert.equal(oscillator.frequency.value, phrase.notes[Math.floor(i / 2)].frequency * (i % 2 + 1));
  });
  subject.update(after);
  assert.equal(forwards, 8, 'update must not remap a fixed-checkpoint phrase');
  const [firstTimerId, firstTimer] = [...scheduledTimers.entries()][0];
  assert.equal(firstTimer.delay, 50);
  scheduledTimers.delete(firstTimerId); firstTimer.callback();
  assert.equal(heard.length, 1); assert.equal(heard[0].index, 0);
  const previousVoices = fakeContext.oscillators.slice();
  subject.stop();
  assert.equal(subject.playing, false); assert.equal(scheduledTimers.size, 0);
  assert.ok(previousVoices.every(voice=>voice.stops.at(-1)===0.04), 'stop must cancel future as well as active notes');

  await subject.playPhrase({snapshot:after, points:result.testData, forward:reference.forward});
  const heardBeforeSecondPhrase = heard.length;
  for (const [id, timer] of [...scheduledTimers.entries()].sort((a,b)=>a[1].delay-b[1].delay)) {
    scheduledTimers.delete(id); timer.callback();
  }
  assert.deepEqual(heard.slice(heardBeforeSecondPhrase).map(note=>note.index), [0,1,2,3,4,5,6,7], 'highlights must follow the fixed motif order');
  assert.ok(heard.slice(heardBeforeSecondPhrase).every(note=>note.checkpointStep===after.step));
  previousVoices.at(-2).onended(); previousVoices.at(-1).onended();
  assert.equal(subject.playing, true, 'late completion of a superseded phrase must not stop the new one');
  fakeContext.oscillators.at(-2).onended(); fakeContext.oscillators.at(-1).onended();
  assert.equal(subject.playing, false, 'phrase must stop when its final note ends');
  assert.equal(scheduledTimers.size, 0);

  let resume;
  resumeWait = new Promise(resolve=>{resume=resolve;});
  const count = fakeContext.oscillators.length;
  const pending = subject.playPhrase({snapshot:before, points:result.testData, forward:reference.forward});
  subject.stop(); resume();
  assert.equal(await pending, false, 'stopping during resume must cancel startup');
  assert.equal(fakeContext.oscillators.length, count);
  assert.equal(subject.playing, false);

  resumeWait = new Promise(resolve=>{resume=resolve;});
  const superseded = subject.playPhrase({snapshot:before, points:result.testData, forward:reference.forward});
  const replacement = subject.playPhrase({snapshot:after, points:result.testData, forward:reference.forward});
  resume();
  assert.equal(await superseded, false, 'a superseded pending resume must never schedule notes');
  assert.equal(await replacement, true);
  assert.equal(fakeContext.oscillators.length, count + 16, 'only the replacement schedules its eight notes');
  assert.equal(states.at(-1), true);
  await subject.dispose();
  assert.equal(states.at(-1), false);
  assert.equal(scheduledTimers.size, 0);
  console.log('PASS: fixed eight-note phrases, immutable checkpoint mapping, timed highlights, stop/supersede/resume cancellation and automatic completion.');
})().catch(error=>{console.error(error);process.exitCode=1;});
