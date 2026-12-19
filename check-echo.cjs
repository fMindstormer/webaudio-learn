// Recompute the recorded search and musical predictions without a browser.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const R = require('./stream-reference.js'), D = require('./echo-data.js');
require('./build-info.js');
require('./echo-engine.js');
const E = globalThis.EchoEngine;
const sweep = require('./results/echo-sweep-chromium.json');
const report = require('./results/echo-chromium.json');
const { config, search, models, audit } = report;
assert.deepEqual(config,E.defaults);
// These captures predate the studio and the Firefox playback buffer fix.
// Pin their original manifest independently and check the shared sources.
assert.deepEqual(sweep.provenance,report.provenance);
const {version,files,coreSourceSha256}=report.provenance;
assert.equal(version,'0.2.0-dev');
assert.equal(coreSourceSha256,'f7e9ff1a764f98687b4c5f6080c260728352985261e5e9d9f4656495d68837f3');
assert.equal(require('node:crypto').createHash('sha256').update(JSON.stringify(files)).digest('hex'),coreSourceSha256);
for (const [name,digest] of Object.entries(files)) {
  if (name!=='echo-engine.js') assert.equal(AudioLearnBuild.files[name],digest,name);
}
assert.equal(sweep.ok,true);
assert.equal(sweep.cases.length,160);
for (const [i,c] of sweep.cases.entries()) {
  assert.ok(c.passed && c.drift===0 && c.updateMax<3e-6 && c.predictionMax<3e-6);
  assert.equal(c.lag,i<128 ? D.lagAt(i) : i<144 ? 0 : D.lagAt((i-144)*8)+17);
  assert.equal(c.found,i<128 ? c.lag : null);
  assert.equal(c.second-c.first>=.05,i<128);
}
const train = D.record(config.searchSeed,config.lag,2048);
const validation = D.record(config.searchSeed+1,config.lag,1024);
assert.equal(E.decision(search).found,config.lag);
assert.equal(search.scores.length,128);
for(let j=0;j<128;j++) {
  const lag = D.lagAt(j);
  let a=0,b=0;
  for(let i=0;i<train.wet.length;i++) {
    const x=train.dry[D.maxLag+i], y=train.dry[D.maxLag+i-lag];
    const delta=search.eta*(a*x+b*y-train.wet[i]);
    a-=delta*x; b-=delta*y;
  }
  assert.ok(Math.abs(a-search.coefficients[j][0])<3e-6 && Math.abs(b-search.coefficients[j][1])<3e-6);
  const predictions=validation.wet.map((_,i)=>a*validation.dry[D.maxLag+i]+b*validation.dry[D.maxLag+i-lag]);
  assert.ok(Math.abs(D.relativeError(predictions,validation.wet)-search.scores[j])<3e-6);
}
const recordings={train:D.record(config.trainSeed,config.lag,256),test:D.record(config.testSeed,config.lag,1024)};
const dry=D.phrase(), target=dry.map((x,i)=>D.teacher(x,dry[i-config.lag]??0));
assert.deepEqual(models.map(m=>m.lag),[search.lag,0]);
assert.equal(audit.samples,dry.length);
assert.ok(audit.maxSampleErrors.every(v=>v<5e-5));
const clips=[dry,target];
for(const [index,m] of models.entries()) {
  assert.ok(m.passed && m.finite && m.oneStepMaxError<3e-6 && m.predictionMaxError<5e-5);
  assert.equal(m.auditedParameterUpdates,337*config.steps);
  const problem=D.problem(config.seed,recordings,m.lag);
  assert.deepEqual(m.initialWeights,problem.initialWeights);
  const ref=R.trainReference({problem,steps:config.steps,learningRate:config.learningRate});
  assert.equal(m.finalWeights.length,337);
  assert.ok(ref.weights.every((v,i)=>Math.abs(v-m.finalWeights[i])<=m.referenceMaxError+1e-10));
  const output=dry.map((x,i)=>R.forward(m.finalWeights,[x,m.lag?(dry[i-m.lag]??0):0]).prediction);
  assert.ok(Math.abs(D.relativeError(output,target)-(index?audit.controlError:audit.learnedError))<5e-6);
  clips.push(output);
}
assert.ok(audit.learnedError<.05 && audit.controlError>.5);
const wav=fs.readFileSync('assets/echo-comparison.wav'), reference=Buffer.from(E.wave(clips));
assert.deepEqual(wav.subarray(0,44),reference.subarray(0,44));
assert.equal(wav.length,reference.length);
for(let i=44;i<wav.length;i+=2) assert.ok(Math.abs(wav.readInt16LE(i)-reference.readInt16LE(i))<=1);
console.log('PASS: 128 delay fits, 160 saved search cases, both training trajectories and four WAV segments match the reference checks.');
