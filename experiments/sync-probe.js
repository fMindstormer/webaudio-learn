/* Native two-phase state-bank probe. No host update participates in rendering. */
(function () {
  const { Graph, BLOCK, RATE } = AudioLearner;
  function signal(g, pattern, start = 0) {
    const buffer = g.context.createBuffer(1, pattern.length * BLOCK, RATE);
    pattern.forEach((v, i) => buffer.getChannelData(0).fill(v, i * BLOCK, (i + 1) * BLOCK));
    const node = g.add(g.context.createBufferSource());
    node.buffer = buffer; node.loop = true; node.start(start * BLOCK / RATE);
    return node;
  }
  function bank(g, p, bankSize, delay = 0) {
    const memories = [], writers = [], weights = [];
    for (let base = 0; base < p; base += bankSize) {
      const n = Math.min(bankSize, p - base);
      const mem = g.add(g.context.createDelay(BLOCK / RATE));
      mem.delayTime.value = delay * BLOCK / RATE; mem.channelCount = n;
      const writer = g.add(g.context.createChannelMerger(n));
      const reader = g.add(g.context.createChannelSplitter(n));
      writer.connect(mem); mem.connect(reader); memories.push(mem); writers.push(writer);
      for (let i = 0; i < n; i++) {
        const lane = g.add(g.context.createGain()); reader.connect(lane, i, 0); weights.push(lane);
      }
    }
    return { memories, writers, weights };
  }
  function trigger(g, nodes) {
    if (nodes.length === 1) return nodes[0];
    const level = [];
    for (let i = 0; i < nodes.length; i += 32) {
      const group = nodes.slice(i, i + 32), merge = g.add(g.context.createChannelMerger(group.length));
      group.forEach((node, k) => node.connect(merge, 0, k)); level.push(merge);
    }
    return level.length === 1 ? level[0] : trigger(g, level);
  }
  function createState(g, initial, { bankSize = 32, delay = 0, phases = 2 } = {}) {
    const p = initial.length, a = bank(g, p, bankSize, delay), b = bank(g, p, bankSize, delay);
    const compute = signal(g, Array.from({length:phases},(_,i)=>i<phases-1?1:0), 2), copy = signal(g, Array.from({length:phases},(_,i)=>i===phases-1?1:0), 2);
    const holdA = g.sum(g.constant(1), g.scale(copy, -1));
    const holdB = g.sum(g.constant(1), g.scale(compute, -1));
    const connect = (node, dst, i) => node.connect(dst.writers[Math.floor(i / bankSize)], 0, i % bankSize);
    a.weights.forEach((w, i) => connect(g.sum(g.multiply(w, holdA), g.multiply(b.weights[i], copy), g.pulse(initial[i])), a, i));
    return {
      weights: a.weights, warmup: 2, quantaPerStep: phases,
      memories: [...a.memories, ...b.memories],
      connectUpdates(updates) {
        updates.forEach((next, i) => connect(g.sum(g.multiply(b.weights[i], holdB), g.multiply(next, compute)), b, i));
      },
      trigger() { return trigger(g, [...a.memories, ...b.memories]); }
    };
  }
  async function run({ p = 65, bankSize = 32, steps = 100, delay = 0, memoryFirst = true, nonlinear = false, phases = 2, streamed = false, shared = false, packed = false } = {}) {
    const observed = p < 15 ? Array.from({length:p}, (_, i) => i) : [...new Set([0, 1, 2, 15, 16, 30, 31, 32, 33, p-2, p-1])].filter(i => i < p);
    const initial = Array.from({length:p}, (_, i) => Math.fround((i % 17 - 8) / 10));
    const context = new OfflineAudioContext(packed ? 4 : observed.length + 1, (phases * steps + 3) * BLOCK, RATE);
    context.destination.channelInterpretation = 'discrete';
    const g = new Graph(context), state = createState(g, initial, {bankSize, delay,phases}), w = state.weights;
    const streamData = [.3,-.7,.9,-.4];
    const input = signal(g, streamData.flatMap(v=>Array(phases).fill(v)),2);
    const globalTerms = w.map((v,i)=>g.scale(v, (i%3-1)/p));
    if(streamed)globalTerms.push(input);
    const globalSum = g.sum(...globalTerms);
    const globalSquare = g.multiply(globalSum,globalSum);
    const updates = w.map((v, i) => {
      const terms = [g.scale(v, .85), g.scale(w[(i+17)%p], .1), g.scale(w[(i+37)%p], .05)];
      if (nonlinear) terms.push(g.scale(g.multiply(w[(i+11)%p], w[(i+23)%p]), .01));
      if(streamed && !shared) terms.push(g.scale(input, .02*(i%3-1)));
      if(shared) terms.push(g.scale(globalSquare, .02*(i%3-1)));
      return g.sum(...terms);
    });
    state.connectUpdates(updates);
    const out = g.add(context.createChannelMerger(packed ? 4 : observed.length + 1));
    if(packed){
      state.trigger().connect(out,0,0);
      const gates=Array.from({length:Math.ceil(p/3)},(_,j)=>{
        const b=g.context.createBuffer(1,BLOCK,RATE);b.getChannelData(0)[j]=1;
        const n=g.add(g.context.createBufferSource());n.buffer=b;n.loop=true;n.start();return n;
      });
      const groups=[[],[],[]];w.forEach((v,i)=>groups[i%3].push(g.multiply(v,gates[Math.floor(i/3)])));
      groups.forEach((terms,i)=>g.sum(...terms).connect(out,0,i+1));
    }else{
    state.trigger().connect(out, 0, memoryFirst ? 0 : observed.length);
    observed.forEach((j, i) => w[j].connect(out, 0, i + (memoryFirst ? 1 : 0)));
    }
    out.connect(context.destination);
    const began = performance.now(), audio = await context.startRendering(), renderMs = performance.now() - began;
    let ref = initial.slice(), maxError = 0, spread = 0; const samples = [];
    for (let step = 0; step <= steps; step++) {
      const offset = (phases * step + 2) * BLOCK;
      const indices=packed ? Array.from({length:p},(_,i)=>i) : observed;
      const actual = indices.map((j, i) => packed ? audio.getChannelData(i%3+1)[offset+Math.floor(i/3)] : audio.getChannelData(i + (memoryFirst ? 1 : 0))[offset]);
      actual.forEach((v, i) => {
        maxError = Math.max(maxError, Math.abs(v - ref[indices[i]]));
        if(packed)return;
        const channel = audio.getChannelData(i + (memoryFirst ? 1 : 0));
        for (let k = 1; k < BLOCK; k++) spread = Math.max(spread, Math.abs(v - channel[offset + k]));
      });
      if (step < 3) samples.push({step, actual:actual.slice(0, 4), ref:observed.slice(0,4).map(i=>ref[i])});
      const global=ref.reduce((s,v,i)=>s+v*(i%3-1)/p,0)+(streamed?streamData[step%streamData.length]:0);
      ref = ref.map((v, i) => .85*v+.1*ref[(i+17)%p]+.05*ref[(i+37)%p]+(nonlinear ? .01*ref[(i+11)%p]*ref[(i+23)%p] : 0)+(shared?.02*(i%3-1)*global*global:streamed?.02*(i%3-1)*streamData[step%streamData.length]:0));
    }
    g.keepAlive.forEach(node=>node.disconnect());
    return { p, bankSize, steps, delay, memoryFirst, nonlinear, phases,streamed,shared,packed,maxError, spread, passed: Number.isFinite(maxError) && maxError < 1e-5 && spread === 0, renderMs, samples };
  }
  globalThis.AudioStateProbe = { createState, run };
})();
