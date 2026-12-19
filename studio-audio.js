/* Apply the actual captured weights to a held-out signal. The target is an
   independent path and the residual is the signed sample difference. */
(function(root) {
  'use strict';
  const D=EchoData, S=Studio;
  const length=3.5*D.rate;
  function keys() {
    const dry=new Float32Array(length);
    const chords=[[50,57,60,65],[46,53,57,62],[48,55,58,64],[45,52,55,60]];
    chords.forEach((notes,k)=>notes.forEach((midi,j)=>{
      const start=Math.round(D.rate*(k*.75+j*.028)), freq=440*2**((midi-69)/12);
      for(let s=0;s<D.rate*1.05 && start+s<length;s++) {
        const t=s/D.rate, a=2*Math.PI*freq*t;
        dry[start+s]+=.19*(1-Math.exp(-180*t))*Math.exp(-4*t)*Math.min(1,(1.05-t)*30)*
          (Math.sin(a)+.33*Math.sin(2.003*a)*Math.exp(-3*t)+.17*Math.sin(3.99*a)*Math.exp(-7*t));
      }
    }));
    return dry;
  }
  async function decode(file) {
    if(file.size>12*1024*1024) throw Error('Choose an audio clip under 12 MB.');
    const ctx=new OfflineAudioContext(1,1,D.rate);
    const buffer=await ctx.decodeAudioData(await file.arrayBuffer());
    const dry=new Float32Array(length);
    const n=Math.min(3*D.rate,buffer.length);
    let peak=0;
    for(let c=0;c<buffer.numberOfChannels;c++) {
      const samples=buffer.getChannelData(c);
      for(let i=0;i<n;i++) dry[i]+=samples[i]/buffer.numberOfChannels;
    }
    for(let i=0;i<n;i++) {
      dry[i]*=Math.min(1,i/160,(n-i-1)/320);
      peak=Math.max(peak,Math.abs(dry[i]));
    }
    if(!(peak>1e-5)) throw Error('The first three seconds are silent. Try another clip.');
    return dry.map(v=>v*.8/peak);
  }
  async function render(settings,run,dry) {
    const lag=D.lagAt(run.winner);
    const ctx=new OfflineAudioContext(1+run.history.length,length,D.rate);
    ctx.destination.channelInterpretation='discrete';
    const g=new AudioLearner.Graph(ctx);
    // A source can acquire its buffer on assignment. Fill it first, then
    // schedule each tap by sample index to avoid delayTime interpolation.
    const buffer=ctx.createBuffer(1,length,D.rate);
    buffer.copyToChannel(dry,0);
    function tap(samples) {
      const src=g.add(ctx.createBufferSource());
      src.buffer=buffer;
      src.start(samples/D.rate);
      return src;
    }
    const input=tap(0);
    const neuron=(past,a,b)=>S.saturate(g,g.sum(g.scale(input,a),g.scale(past,b)));
    const target=neuron(tap(settings.lag),settings.drive,settings.echo);
    const wet=g.sum(g.scale(target,settings.mix),g.scale(input,1-settings.mix));
    const past=tap(lag);
    const outputs=[wet,...run.history.map(({a,b})=>neuron(past,a,b))];
    const merger=g.add(ctx.createChannelMerger(outputs.length));
    outputs.forEach((node,j)=>node.connect(merger,0,j));
    merger.connect(ctx.destination);
    const rendered=await ctx.startRendering();
    g.keepAlive.forEach(node=>node.disconnect());
    const [goal,...copies]=outputs.map((_,i)=>rendered.getChannelData(i).slice());
    let maxError=0;
    for(let i=0;i<dry.length;i++) {
      const now=dry[i], old=dry[i-lag]??0;
      const teacher=settings.mix*Math.tanh(settings.drive*now+settings.echo*(dry[i-settings.lag]??0))+(1-settings.mix)*now;
      maxError=Math.max(maxError,Math.abs(goal[i]-teacher));
      for(let j=0;j<copies.length;j++) {
        const {a,b}=run.history[j];
        maxError=Math.max(maxError,Math.abs(copies[j][i]-Math.tanh(a*now+b*old)));
      }
    }
    if(!(maxError<1e-5)) throw Error('The audio output failed its sample check. Maximum difference '+maxError);
    return {dry,goal,copies,errors:copies.map(x=>D.relativeError(x,goal)),maxError};
  }
  function difference(goal,copy) {
    // Keep the residual at unity relative to the comparison. Never auto-boost.
    return goal.map((x,i)=>x-copy[i]);
  }
  // Keep the audible clip and its visual checkpoint together. Every replay
  // follows the same final winner, including its earliest training steps.
  function tour(data,residual) {
    const steps=residual ? [8,128,512,4096] : [8,4096];
    const parts=steps.map(step=>{
      const index=S.checkpoints.indexOf(step), copy=data.copies[index];
      return {index,track:residual?3:2,signal:residual?difference(data.goal,copy):copy};
    });
    if(!residual) parts.unshift({track:1,signal:data.goal});
    return parts;
  }
  function listen(clip) {
    return clip.map((v,i)=>v*.45*Math.min(1,i/80,(clip.length-1-i)/320));
  }
  function wav(clips) {
    const frames=4*D.rate*clips.length;
    const buffer=new ArrayBuffer(44+frames*2), view=new DataView(buffer);
    const write=(i,text)=>Array.from(text).forEach((ch,j)=>view.setUint8(i+j,ch.charCodeAt(0)));
    write(0,'RIFF'); view.setUint32(4,buffer.byteLength-8,true); write(8,'WAVEfmt ');
    view.setUint32(16,16,true); view.setUint16(20,1,true); view.setUint16(22,1,true);
    view.setUint32(24,D.rate,true); view.setUint32(28,D.rate*2,true); view.setUint16(32,2,true);
    view.setUint16(34,16,true); write(36,'data'); view.setUint32(40,frames*2,true);
    clips.forEach((clip,k)=>listen(clip).forEach((x,i)=>view.setInt16(44+(k*4*D.rate+i)*2,Math.round(x*32767),true)));
    return buffer;
  }
  root.StudioAudio={keys,decode,render,difference,tour,listen,wav};
})(globalThis);
