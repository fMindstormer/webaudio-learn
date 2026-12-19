(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const E = EchoEngine, D = EchoData;
  const pct = value => (100*value).toFixed(2) + '%';
  const time = lag => Number(D.ms(lag).toFixed(3)) + ' ms';
  const names = ['Dry signal','Target effect','Learned copy','No memory'];
  let clips, base, current, audio, gain, voice, frame, waveUrl, reportUrl;
  let request = 0, busy = true;
  const tracks = names.map((name, i) => {
    const button = document.createElement('button');
    button.className = 'track'; button.disabled = true;
    button.setAttribute('aria-pressed','false');
    button.innerHTML = '<span class="symbol" aria-hidden="true">▶</span><span><strong></strong><small></small></span><canvas aria-hidden="true"></canvas>';
    button.querySelector('strong').textContent = name;
    button.querySelector('small').textContent = ['Original plucks','Echo + distortion','—','—'][i];
    button.onclick = () => play([i]);
    $('tracks').append(button);
    return button;
  });
  function canvas(node) {
    const scale = Math.min(devicePixelRatio || 1,2), w = node.clientWidth, h = node.clientHeight;
    node.width = Math.round(w*scale); node.height = Math.round(h*scale);
    const ctx = node.getContext('2d');
    ctx.scale(scale,scale);
    return { ctx, w, h };
  }
  function waveform(index, position = -1) {
    const { ctx,w,h } = canvas(tracks[index].querySelector('canvas'));
    const signal = clips[index];
    ctx.fillStyle = ['#83958b','#ca803b','#14796d','#82958b'][index];
    for (let x=0; x<w; x+=2) {
      let peak = 0;
      const end = Math.floor((x+2)/w*signal.length);
      for (let i=Math.floor(x/w*signal.length); i<end && i<signal.length; i++) peak=Math.max(peak,Math.abs(signal[i]));
      const height = Math.max(1,peak*h*.87);
      ctx.fillRect(x,(h-height)/2,1.5,height);
    }
    if (position >= 0) { ctx.fillStyle = '#182e28'; ctx.fillRect(position*w,0,2,h); }
  }
  function highlight(index, position) {
    tracks.forEach((track,i) => {
      if (track.getAttribute('aria-pressed')==='true' && i!==index) waveform(i);
      track.setAttribute('aria-pressed',String(i===index));
    });
    if (index>=0) waveform(index,position);
  }
  function stop() {
    request++; cancelAnimationFrame(frame);
    if (voice) { voice.onended=null; voice.stop(); voice.disconnect(); voice=null; }
    highlight(-1); $('stop').disabled=true;
    $('player').textContent='Press any track to hear it.';
  }
  async function play(indices) {
    stop();
    const id = request;
    $('stop').disabled=false;
    try {
      if (!audio) {
        audio = new AudioContext();
        gain = audio.createGain(); gain.gain.value=Number($('volume').value)/100;
        gain.connect(audio.destination);
      }
      await audio.resume();
      if (request!==id || document.hidden) return;
      const seconds = indices.length===1 ? 3.5 : 16;
      const buffer=audio.createBuffer(1,seconds*D.rate,D.rate);
      indices.forEach((i,k) => buffer.copyToChannel(E.listeningCopy(clips[i]),0,4*k*D.rate));
      voice=audio.createBufferSource(); voice.buffer=buffer; voice.connect(gain);
      voice.onended = () => { if (id===request) stop(); };
      const start = audio.currentTime;
      voice.start(start);
      let last;
      function update() {
        if (id!==request) return;
        const t=audio.currentTime-start, index=indices[Math.floor(t/4)];
        highlight(index ?? -1, Math.min(1,(t%4)/3.5));
        if (index!==last && index!==undefined) $('player').textContent='Playing · ' + names[index];
        last=index; frame=requestAnimationFrame(update);
      }
      update();
    } catch(error) {
      if (request===id) { stop(); $('player').textContent='Playback unavailable. Try the WAV link.'; }
    }
  }
  $('volume').oninput=()=>{ if (gain) gain.gain.setTargetAtTime(Number($('volume').value)/100,audio.currentTime,.01); };
  $('stop').onclick=stop;
  $('all').onclick=()=>play([0,1,2,3]);
  window.addEventListener('pagehide',stop);
  document.addEventListener('visibilitychange',()=>{ if (document.hidden) stop(); });

  function chart() {
    const { ctx,w,h }=canvas($('landscape'));
    const { run, result }=current;
    const maximum=Math.max(...run.scores)*1.05;
    const pitch=w/run.scores.length;
    run.scores.forEach((value,i) => {
      const best=D.lagAt(i)===result.found;
      ctx.fillStyle=best?'#086d60':'#b1c8bd';
      const height=value/maximum*(h-25);
      ctx.fillRect(i*pitch,h-height,Math.max(1,pitch*.75),height);
      if (best) {
        ctx.fillStyle='#075f55'; ctx.font='bold 11px system-ui';
        ctx.textAlign=(i+.4)*pitch<28?'left':(i+.4)*pitch>w-28?'right':'center';
        const x=(i+.4)*pitch;
        ctx.fillText(pct(value),x,13);
        ctx.fillRect(x-0.75,18,1.5,h-height-20);
      }
    });
  }
  function showSearch(run,lag,origin) {
    const result=E.decision(run);
    current={run,result};
    $('origin').textContent=origin+' · '+run.auditedUpdates.toLocaleString()+' weight updates checked';
    $('found').textContent=result.found===null?'No clear match':time(result.found);
    const condition = lag===0?'No echo was added.': 'The hidden delay was '+time(lag)+'.';
    $('verdict').textContent=condition+' Lowest two errors: '+pct(result.first)+' and '+pct(result.second)+
      '. '+(result.found===null?'The gap is below five percentage points.':result.found===lag?'The estimate matches.':'The estimate missed the target.');
    $('landscape').setAttribute('aria-label','Validation errors for 128 candidate delays. '+$('found').textContent+'. '+$('verdict').textContent);
    chart();
  }
  function lock(value) {
    busy=value;
    for (const id of ['random','none','offgrid','train']) $(id).disabled=busy;
    $('restore').disabled=busy || !base;
  }
  async function trial(kind) {
    if (busy) return;
    lock(true);
    const lag=kind==='random'? D.lagAt(Math.floor(Math.random()*128)):kind==='none'?0:6017;
    $('search-note').textContent='Training 128 predictors in one native render…';
    try {
      const run=await E.discover(lag,Math.floor(Math.random()*4294967295));
      showSearch(run,lag,'Fresh search');
      $('search-note').textContent='This search ran in '+run.renderMs.toFixed(1)+' ms of native rendering. The clips still use the original experiment.';
    } catch (e) { $('search-note').textContent='Search failed. '+e.message; }
    finally { lock(false); }
  }
  for(const id of ['random','offgrid','none']) $(id).onclick=()=>trial(id);
  function restore() {
    showSearch(base.search,base.config.lag,base.recorded?'Saved Chromium search':'Retrained search');
    $('search-note').textContent='Lower bars mean smaller errors. The short tests leave the four clips above in place.';
  }
  $('restore').onclick=restore;
  window.addEventListener('resize',()=>{ if(current) chart(); if(clips) clips.forEach((_,i)=>waveform(i)); });
  async function display(run,recorded) {
    if (E.decision(run.search).found!==run.models[0].lag) throw Error('The estimated delay and model inputs disagree.');
    const rendered=await E.render(run.config,run.models);
    stop(); clips=rendered.clips;
    const { learnedError,controlError }=rendered.audit;
    base={...run,recorded};
    tracks.forEach((track,i)=>{
      track.disabled=false; waveform(i);
      if(i>1) track.querySelector('small').textContent=pct(i===2?learnedError:controlError)+' error';
    });
    $('all').disabled=false;
    $('source').textContent=(recorded?'Saved Chromium weights':'Freshly trained weights')+' · All '+rendered.audit.samples.toLocaleString()+' samples per output checked in this browser.';
    $('details').textContent='On the melody, relative waveform error was '+pct(learnedError)+' with memory and '+pct(controlError)+' without. Both training audits passed.';
    if(waveUrl) URL.revokeObjectURL(waveUrl);
    waveUrl=URL.createObjectURL(new Blob([E.wave(clips)],{type:'audio/wav'}));
    $('wav').href=waveUrl; $('wav').download='echo-comparison.wav';
    if(!recorded) {
      if(reportUrl) URL.revokeObjectURL(reportUrl);
      reportUrl=URL.createObjectURL(new Blob([JSON.stringify({...run,audit:rendered.audit},null,2)],{type:'application/json'}));
      $('report').href=reportUrl; $('report').download='echo-run.json';
    }
    restore();
  }
  $('train').onclick=async()=>{
    if(busy) return;
    stop(); lock(true);
    const progress=text=>{ $('progress').textContent=text; };
    try {
      const config=E.defaults;
      progress('Searching the original recording for the delay…');
      const search=await E.discover(config.lag,config.searchSeed);
      const {found}=E.decision(search);
      if(found===null) throw Error('No clear delay match.');
      const models=await E.fit(config,found,progress);
      progress('Checking the learned audio sample by sample…');
      await display({format:'audio-learn-echo-v1',config,models,search,userAgent:navigator.userAgent,
        assembledAt:new Date().toISOString(),provenance:AudioLearnBuild},false);
      progress('Both models trained and checked. The listening clips now use this run.');
    } catch(e) { progress('Training did not complete. '+e.message); }
    finally { lock(false); }
  };
  lock(true);
  fetch('results/echo-chromium.json').then(response=>{
    if(!response.ok) throw Error('Missing recording.');
    return response.json();
  }).then(run=>display(run,true)).catch(e=>{
    $('source').textContent='Could not reconstruct the recorded run. '+e.message+' Use Save WAV to hear the saved comparison.';
  }).finally(()=>lock(false));
})();
