// Independent Float64 replay of the live experiment. No Web Audio in Node.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const D=require('./echo-data.js');
require('./studio-engine.js');
require('./studio-audio.js');
require('./build-info.js');
const S=globalThis.Studio, A=globalThis.StudioAudio;
function checkTour(data,residual,filename) {
  const parts=A.tour(data,residual);
  assert.deepEqual(parts.map(p=>[p.track,p.index]),residual?
    [[3,0],[3,2],[3,3],[3,5]]:[[1,undefined],[2,0],[2,5]]);
  for(const {signal,index,track} of parts) {
    const expected=track===1?data.goal:track===2?data.copies[index]:
      data.goal.map((v,j)=>v-data.copies[index][j]);
    assert.deepEqual(signal,expected);
  }
  const actual=fs.readFileSync('assets/'+filename);
  const expected=Buffer.from(A.wav(parts.map(p=>p.signal)));
  assert.equal(actual.length,expected.length);
  assert.deepEqual(actual.subarray(0,44),expected.subarray(0,44));
  for(let j=44;j<actual.length;j+=2) assert.ok(Math.abs(actual.readInt16LE(j)-expected.readInt16LE(j))<=1);
}

function verify(result,browser) {
  assert.deepEqual(result.provenance,AudioLearnBuild);
  assert.ok(Number.isFinite(Date.parse(result.completedAt)));
  assert.equal(result.ok,true);
  assert.equal(result.cases.length,160);
  assert.equal(result.music.length,6);
  for(const [i,c] of result.cases.entries()) {
    const expected=i<128?D.lagAt(i):null;
    assert.equal(c.found,expected);
    assert.equal(c.settings.lag,i<128?expected:i<144?6000:D.lagAt((i-144)*8)+17);
    assert.equal(c.settings.echo,i>=128&&i<144?0:S.defaults.echo);
    assert.equal(c.gap>=.05,i<128);
    assert.ok(c.updateMax<3e-6 && c.predictionMax<5e-6 && c.drift===0);
  }
  const {settings,run}=result.music[0];
  assert.deepEqual(settings,S.defaults);
  assert.equal(run.found,settings.lag);
  assert.equal(run.auditedUpdates,128*2*4096);
  assert.deepEqual(run.history.map(h=>h.step),S.checkpoints);
  const train=S.recording(settings,settings.seed,4096);
  const validation=S.recording(settings,settings.seed+1,1024);
  const scores=[];
  for(let lane=0;lane<128;lane++) {
    let a=0,b=0;
    const lag=D.lagAt(lane);
    for(let t=0;t<4096;t++) {
      const x=train.dry[D.maxLag+t],y=train.dry[D.maxLag+t-lag];
      const prediction=Math.tanh(a*x+b*y);
      const correction=.18*(train.wet[t]-prediction)*(1-prediction**2);
      a+=x*correction; b+=y*correction;
      if(lane===run.winner && S.checkpoints.includes(t+1)) {
        const capture=run.history.find(item=>item.step===t+1);
        assert.ok(Math.max(Math.abs(a-capture.a),Math.abs(b-capture.b))<2e-5);
      }
    }
    const output=validation.wet.map((_,i)=>Math.tanh(a*validation.dry[D.maxLag+i]+b*validation.dry[D.maxLag+i-lag]));
    scores.push(D.relativeError(output,validation.wet));
    assert.ok(Math.abs(scores[lane]-run.scores[lane])<2e-5);
  }
  assert.equal(S.rank(scores).winner,run.winner);
  for(const {settings:cfg,run:r,samples} of result.music) {
    const winner=S.rank(r.scores);
    assert.equal(winner.found,r.found);
    assert.equal(winner.winner,r.winner);
    assert.equal(winner.found,cfg.echo && !(cfg.lag%D.spacing) ? cfg.lag : null);
    for(const [i,dry] of [D.phrase(),A.keys()].entries()) {
      const target=dry.map((v,t)=>cfg.mix*Math.tanh(cfg.drive*v+cfg.echo*(dry[t-cfg.lag]??0))+(1-cfg.mix)*v);
      const copies=r.history.map(({a,b})=>dry.map((v,t)=>Math.tanh(a*v+b*(dry[t-D.lagAt(r.winner)]??0))));
      assert.ok(samples[i].maxError<1e-5);
      for(const [k,copy] of copies.entries()) {
        assert.ok(Math.abs(D.relativeError(copy,target)-samples[i].errors[k])<1e-5);
      }
      if(r===run && i===0 && browser==='chromium') {
        checkTour({goal:target,copies},false,'hear-it-learn.wav');
        checkTour({goal:target,copies},true,'hear-the-error.wav');
      }
    }
  }
  console.log('PASS: '+browser+' · 160 searches, 128 reference trajectories and six musical cases.');
}

for(const browser of ['chromium','firefox']) verify(require('./results/studio-'+browser+'.json'),browser);
console.log('PASS: both guided WAVs match the selected checkpoints, including the fixed-gain residual.');
