/* Fit 128 nonlinear delay hypotheses in parallel. Each sample position in a
   render quantum carries one two-weight neuron, including its own state. */
(function (root) {
  'use strict';
  const D = EchoData;
  const steps = 4096, checks = 1024, eta = .18;
  const checkpoints = [8, 32, 128, 512, 2048, steps];
  const curve = Float32Array.from({length: 65537}, (_,i) => Math.tanh(8*(i/32768-1)));
  const defaults = { lag: 6000, drive: 2.8, echo: 1.65, mix: 1, seed: 83171 };
  function recording(settings, seed, count) {
    // The teacher alone sees the requested gains, effect mix and true lag.
    const { lag, drive, echo, mix } = settings;
    let u = seed >>> 0;
    const dry = Float32Array.from({length:D.maxLag+count}, () => {
      u = (Math.imul(u,1664525)+1013904223)>>>0;
      return u/2147483648-1;
    });
    const wet = Float32Array.from({length:count}, (_,i) => {
      const now=dry[i+D.maxLag], past=dry[i+D.maxLag-lag];
      return mix*Math.tanh(drive*now+echo*past)+(1-mix)*now;
    });
    return {dry,wet};
  }
  function saturate(g,input) {
    const shaper=g.add(g.context.createWaveShaper());
    shaper.curve=curve; shaper.oversample='none';
    g.scale(input,1/8).connect(shaper);
    return shaper;
  }
  function rank(scores) {
    const order = scores.map((_,i)=>i).sort((a,b)=>scores[a]-scores[b]);
    const gap=scores[order[1]]-scores[order[0]];
    return { winner:order[0], gap, found:gap>=.05 ? D.lagAt(order[0]) : null };
  }
  async function train(training, validation) {
    const {Graph,BLOCK,RATE}=AudioLearner;
    const total=steps+checks;
    const ctx=new OfflineAudioContext(4,total*BLOCK,RATE);
    ctx.destination.channelInterpretation='discrete';
    const g=new Graph(ctx);
    function stream(value) {
      const buffer=ctx.createBuffer(1,total*BLOCK,RATE), samples=buffer.getChannelData(0);
      for(let t=0;t<total;t++) {
        const data=t<steps ? training : validation;
        for(let j=0;j<BLOCK;j++) samples[t*BLOCK+j]=value(data,t<steps?t:t-steps,j,t);
      }
      const src=g.add(ctx.createBufferSource());
      src.buffer=buffer; src.start(); return src;
    }
    const x=stream((data,i)=>data.dry[D.maxLag+i]);
    const y=stream((data,i,j)=>data.dry[D.maxLag+i-D.lagAt(j)]);
    const target=stream((data,i)=>data.wet[i]);
    const rate=stream((data,i,j,t)=>t<steps ? eta : 0);
    const memory=g.memory(); memory.channelCount=2;
    const read=g.add(ctx.createChannelSplitter(2)), write=g.add(ctx.createChannelMerger(2));
    write.connect(memory); memory.connect(read);
    const weights=[0,1].map(i=>{
      const w=g.add(ctx.createGain()); read.connect(w,i); return w;
    });
    const p=saturate(g,g.sum(g.multiply(x,weights[0]),g.multiply(y,weights[1])));
    const slope=g.sum(g.constant(1),g.scale(g.multiply(p,p),-1));
    const delta=g.multiply(rate,g.multiply(slope,g.sum(target,g.scale(p,-1))));
    [x,y].forEach((input,i)=>g.sum(weights[i],g.multiply(input,delta)).connect(write,0,i));
    const out=g.add(ctx.createChannelMerger(4));
    [memory,...weights,p].forEach((node,i)=>node.connect(out,0,i));
    out.connect(ctx.destination);
    const start=performance.now();
    const rendered=await ctx.startRendering();
    const renderMs=performance.now()-start;
    g.keepAlive.forEach(node=>node.disconnect());

    // Only now read back the graph, check its updates and rank frozen outputs.
    const [a,b,pred]=[1,2,3].map(ch=>rendered.getChannelData(ch));
    const errors=Array(BLOCK).fill(0);
    let updateMax=0, predictionMax=0, drift=0, energy=0;
    for(let t=0;t<total;t++) {
      const data=t<steps?training:validation, i=t<steps?t:t-steps;
      const now=data.dry[D.maxLag+i], goal=data.wet[i];
      if(t>=steps) energy+=goal**2;
      for(let j=0;j<BLOCK;j++) {
        const k=t*BLOCK+j, past=data.dry[D.maxLag+i-D.lagAt(j)];
        const ref=Math.tanh(a[k]*now+b[k]*past);
        predictionMax=Math.max(predictionMax,Math.abs(ref-pred[k]));
        if(t===0) updateMax=Math.max(updateMax,Math.abs(a[k]),Math.abs(b[k]));
        if(t<steps) {
          const change=eta*(goal-ref)*(1-ref**2);
          updateMax=Math.max(updateMax,Math.abs(a[k+BLOCK]-(a[k]+now*change)),Math.abs(b[k+BLOCK]-(b[k]+past*change)));
        } else {
          errors[j]+=(pred[k]-goal)**2;
          drift=Math.max(drift,Math.abs(a[k]-a[steps*BLOCK+j]),Math.abs(b[k]-b[steps*BLOCK+j]));
        }
      }
    }
    const scores=errors.map(v=>Math.sqrt(v/energy));
    if(!(updateMax<3e-6 && predictionMax<5e-6 && drift===0 && scores.every(Number.isFinite))) {
      throw Error('Audio audit failed. Update error '+updateMax+', prediction error '+predictionMax+', validation drift '+drift+'.');
    }
    const result=rank(scores);
    const history=checkpoints.map(step=>{
      const k=step*BLOCK+result.winner;
      return {step,a:a[k],b:b[k]};
    });
    return { ...result,scores,history,updateMax,predictionMax,drift,renderMs,steps,eta,checks,
      auditedUpdates:2*BLOCK*steps, nodes:g.nodes };
  }
  async function learn(settings) {
    const training=recording(settings,settings.seed,steps);
    const validation=recording(settings,settings.seed+1,checks);
    return train(training,validation);
  }
  root.Studio={defaults,recording,learn,train,rank,checkpoints,saturate};
})(globalThis);
