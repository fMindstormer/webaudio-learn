(() => {
  'use strict';
  const S=Studio, A=StudioAudio, D=EchoData;
  const $=id=>document.getElementById(id);
  const pct=x=>(x*100).toFixed(2)+'%';
  const ms=lag=>Number(D.ms(lag).toFixed(3))+' ms';
  const number=x=>x.toLocaleString('en-US');
  const buttons=[], names=['Input','Target','Copy','Difference'];
  let current, index=5, input=D.phrase(), source='pluck', settings, result, rendering=false;
  let context, gain, voice, frame, token=0, version=0, decodeVersion=0, editTimer;
  let looping=false, bank=null, active=-1;
  const defaultHint='Press a track to listen. Drag the training step to hear an earlier copy.';
  const set=(id,text)=>{ $(id).textContent=text; };
  const selected=()=>current.copies[index];
  const signals=()=>[current.dry,current.goal,selected(),A.difference(current.goal,selected())];
  const colors=['#a9c5ba','#ffb579','#c6f09f','#8ad6cd'];
  names.forEach((name,i)=>{
    const button=document.createElement('button');
    button.className='track';
    button.style.setProperty('--wave',colors[i]);
    button.innerHTML='<span aria-hidden="true" class="play">▶</span><span><strong></strong><small></small></span><span class="signal"><canvas aria-hidden="true"></canvas><i></i></span>';
    button.querySelector('strong').textContent=name;
    button.querySelector('small').textContent=['Clean audio','Effect','Model output','Target − copy'][i];
    button.setAttribute('aria-pressed','false');
    button.onclick=()=>{
      if (button.getAttribute('aria-pressed')==='true') stop();
      else if (bank) choose(i);
      else play(i);
    };
    buttons.push(button); $('tracks').append(button);
  });
  function surface(canvas) {
    const ratio=Math.min(devicePixelRatio||1,2),w=canvas.clientWidth,h=canvas.clientHeight;
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);
    return {ctx,w,h};
  }
  function draw(signal,i) {
    const {ctx,w,h}=surface(buttons[i].querySelector('canvas'));
    ctx.fillStyle=colors[i];
    for(let x=0;x<w;x+=2) {
      let peak=0;
      const end=Math.min(signal.length, Math.floor((x+2)*signal.length/w));
      for(let j=Math.floor(x*signal.length/w);j<end;j++) peak=Math.max(peak,Math.abs(signal[j]));
      const bar=Math.max(1,Math.min(1,peak)*h*.94);
      ctx.fillRect(x,(h-bar)/2,1.4,bar);
    }
  }
  function stage(i) {
    index=i;
    $('stage').value=i;
    $('stage').setAttribute('aria-valuetext',number(S.checkpoints[i])+' updates');
    set('step',number(S.checkpoints[i]));
    set('error',pct(current.errors[i]));
    buttons[2].querySelector('small').textContent='Step '+number(S.checkpoints[i]);
    draw(selected(),2);
    draw(A.difference(current.goal,selected()),3);
  }
  function chart() {
    const {ctx,w,h}=surface($('landscape'));
    const {scores,found,winner}=result, pitch=w/scores.length;
    const max=Math.max(...scores);
    scores.forEach((score,i)=>{
      const height=Math.max(2,score/max*(h-29)),x=i*pitch;
      ctx.fillStyle=i===winner?'#066457':'#b0c9bc';
      ctx.fillRect(x,h-height,Math.max(1,pitch*.73),height);
    });
    if(found) {
      const x=(winner+.35)*pitch;
      ctx.fillStyle='#075b50';ctx.font='bold 11px system-ui';ctx.textAlign='center';
      ctx.fillText(ms(found),Math.min(w-37,Math.max(37,x)),13);
      ctx.setLineDash([2,3]);ctx.strokeStyle='#086657';ctx.beginPath();
      ctx.moveTo(x,18);ctx.lineTo(x,h-5);ctx.stroke();
    }
    $('landscape').setAttribute('aria-label', $('found').textContent+' '+$('verdict').textContent);
  }
  function paint() {
    draw(current.dry,0);draw(current.goal,1);stage(index);chart();
  }
  function mark(which) {
    buttons.forEach((button,i)=>{
      button.setAttribute('aria-pressed',String(which===i));
      button.querySelector('.play').textContent=i===which?'■':'▶';
    });
  }
  // All channels start on the same sample. A gain crossfade changes only
  // what is audible, preserving the shared loop phase when scrubbing.
  function choose(track) {
    active=track;
    const slot=track<2 ? track : 2+2*index+(track-2);
    const t=context.currentTime;
    bank.forEach(({level},i)=>level.gain.setTargetAtTime(i===slot?1:0,t,.006));
    mark(track);
    set('player','Looping · '+names[track]+(track>1?' at step '+number(S.checkpoints[index]):'')+' · Switch tracks without restarting.');
  }
  function startLoop(track,id) {
    const list=[current.dry,current.goal];
    for(const copy of current.copies)list.push(copy,A.difference(current.goal,copy));
    bank=[];
    for(const clip of list) {
      const src=context.createBufferSource(), level=context.createGain();
      const buffer=context.createBuffer(1,clip.length,D.rate);
      buffer.copyToChannel(A.listen(clip),0);
      src.buffer=buffer;
      level.gain.value=0;src.loop=true;src.connect(level);level.connect(gain);
      bank.push({src,level});
    }
    const start=context.currentTime+.02;
    for(const item of bank)item.src.start(start);
    choose(track);
    function tick(){
      if(token!==id)return;
      buttons[active].querySelector('i').style.left=100*(Math.max(0,context.currentTime-start)%3.5)/3.5+'%';
      frame=requestAnimationFrame(tick);
    }
    tick();
  }
  function stop() {
    token++;cancelAnimationFrame(frame);
    $('compare').hidden=true;
    for(const id of ['tour','residual'])$(id).classList.remove('playing');
    if(bank) {
      const now=context.currentTime;
      for(const {src,level} of bank) {
        level.gain.setTargetAtTime(0,now,.003);
        src.onended=()=>{src.disconnect();level.disconnect();};
        src.stop(now+.024);
      }
      bank=null;active=-1;
    }
    if(voice) { voice.onended=null;voice.stop();voice.disconnect();voice=null; }
    mark(-1);$('stop').disabled=true;
    if(!rendering && current) set('player',looping?'Choose a track to loop. Switch tracks or scrub while it plays.':defaultHint);
  }
  function finishResidual() {
    const error=current.errors.at(-1);
    const message=settings.echo===0 ? 'Without an echo, a close copy tells us nothing about delay.' :
      settings.lag%D.spacing ? 'The true delay falls between two candidates.' :
      settings.mix<1 ? 'The dry signal bypasses the distortion. One neuron misses part of the mix.' :
      error<.01 ? 'Near silence means the copy almost cancels the target.' : 'The remaining sound is the part the copy missed.';
    set('player',pct(error)+' error · '+message);
    if($('mode').value==='soft'||$('mode').value==='mix') {
      set('compare',settings.mix===1?'Try the harder mix →':'Compare the original →');
      $('compare').hidden=false;
    }
  }
  async function play(kind) {
    if(rendering || !current) return;
    stop();
    const id=token;
    $('stop').disabled=false;
    try {
      if(!context) {
        context=new AudioContext();
        gain=context.createGain();gain.gain.value=Number($('volume').value)/100;
        gain.connect(context.destination);
      }
      await context.resume();
      if(id!==token || document.hidden) return;
      const guided=typeof kind==='string', residual=kind==='residual';
      if(looping && !guided) return startLoop(kind,id);
      const parts=guided ? A.tour(current,residual) : [{track:kind,signal:signals()[kind]}];
      const buffer=context.createBuffer(1,(4*parts.length-.5)*D.rate,D.rate);
      parts.forEach(({signal},k)=>buffer.copyToChannel(A.listen(signal),0,k*4*D.rate));
      voice=context.createBufferSource();voice.buffer=buffer;voice.connect(gain);
      voice.onended=()=>{
        if(id!==token)return;
        stop();
        if(guided)stage(S.checkpoints.length-1);
        if(residual)finishResidual();
      };
      if(guided)$(kind).classList.add('playing');
      const start=context.currentTime;
      voice.start(start);
      let previous=-1;
      function tick() {
        if(id!==token) return;
        const t=context.currentTime-start,k=Math.floor(t/4);
        if(!parts[k]) return;
        const {track,index:checkpoint}=parts[k];
        if(k!==previous) {
          if(checkpoint!==undefined) stage(checkpoint);
          mark(track);
          let caption=track===3?'Target minus copy at the same gain. A close match can sound silent.':'Playing · '+names[track];
          if(guided) {
            const progress=(k+1)+' / '+parts.length+'　';
            if(residual) caption=progress+'Difference after '+number(S.checkpoints[index])+' updates · '+
              (current.errors[index]<.01?'Near silence means a close match.':'Same phrase, same volume.');
            else caption=progress+(track===1?'Target effect':'Copy after '+number(S.checkpoints[index])+' updates');
          }
          set('player',caption);
          previous=k;
        }
        buttons[track].querySelector('i').style.left=Math.min(100,(t%4)/3.5*100)+'%';
        frame=requestAnimationFrame(tick);
      }
      tick();
    } catch(e) { if(id===token) {stop();set('player','Playback unavailable. Save the comparison to listen.');} }
  }
  $('loop').onclick=()=>{
    const playing=buttons.findIndex(b=>b.getAttribute('aria-pressed')==='true');
    looping=!looping;
    $('loop').setAttribute('aria-pressed',String(looping));
    stop();
    if(playing>=0)play(playing);
  };
  $('stop').onclick=stop;
  $('tour').onclick=()=>play('tour');
  $('residual').onclick=()=>play('residual');
  $('compare').onclick=async()=>{
    $('mode').value=$('mode').value==='soft'?'mix':'soft';
    if(await run())await play('residual');
  };
  $('volume').oninput=()=>{if(gain)gain.gain.setTargetAtTime(Number($('volume').value)/100,context.currentTime,.01);};
  $('stage').oninput=()=>{
    if(!bank)stop();
    stage(Number($('stage').value));
    if(bank)choose(active);
  };
  window.addEventListener('pagehide',stop);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  window.addEventListener('resize',()=>{if(current && !rendering)paint();});

  function config() {
    const mode=$('mode').value;
    const lag=D.lagAt(Number($('lag').value)-1);
    return {...S.defaults,lag:mode==='off'?lag+(lag===D.maxLag?-17:17):lag,
      drive:Number($('drive').value),echo:mode==='none'?0:Number($('echo').value),
      mix:mode==='mix'?.68:1};
  }
  function labels() {
    const next=config();
    $('echo').disabled=$('lag').disabled=!next.echo;
    set('lag-val',next.echo?ms(next.lag):'Off');
    set('drive-val',next.drive.toFixed(2));set('echo-val',next.echo.toFixed(2));
  }
  function lock(busy) {
    rendering=busy;
    for(const el of [...buttons,$('tour'),$('residual'),$('stage'),$('json'),$('save')])el.disabled=busy||!current;
    $('listen').setAttribute('aria-busy',String(busy));
  }
  function explain() {
    set('residual',current.errors.at(-1)<.01?'▶　Hear the error disappear':'▶　Hear what remains');
    const {found,history,gap,renderMs,scores,winner}=result;
    set('found',found?'Found a '+ms(found)+' delay':'No clear delay match');
    const truth=!settings.echo?'There is no echo to find.':settings.mix<1?'Adding dry signal makes the target harder to copy.':
      settings.lag%D.spacing?'The target falls between the available delays.':found===settings.lag?'The delay matches the target.':'The estimate missed the target.';
    set('verdict',truth+' '+(found?'The winning model scored '+pct(scores[winner])+' error on new noise.':
      'The best two scores differ by '+(gap*100).toFixed(3)+' percentage points. Listen to the best attempt above.'));
    const last=history.at(-1);
    set('coefficients','Final gains for the '+ms(D.lagAt(winner))+' tap · input '+last.a.toFixed(3)+' / echo '+last.b.toFixed(3)+'.');
    set('status','Trained here in '+renderMs.toFixed(1)+' ms of native rendering · '+number(result.auditedUpdates)+' weight updates checked.');
    $('fallback').hidden=true;
  }
  async function run(retrain=true) {
    clearTimeout(editTimer);
    const id=++version;
    stop();lock(true);labels();
    set('player','Checking the audio in this browser…');
    set('status',retrain?'Training 128 neurons…':'Applying the learned weights to a new input…');
    const next=config(), playbackToken=token;
    try {
      const model=retrain||!result ? await S.learn(next) : result;
      if(id!==version)return;
      const data=await A.render(next,model,input);
      if(id!==version)return;
      settings=next;result=model;current=data;index=5;
      current.completedAt=new Date().toISOString();
      const stillRequested=token===playbackToken && !document.hidden;
      paint();explain();lock(false);stop();
      return stillRequested;
    } catch(e) {
      if(id!==version)return;
      result=current=null;lock(false);
      set('player','Change an effect setting to retry.');set('status',e.message);
      $('fallback').hidden=false;
      for(const field of ['error','found','verdict','coefficients'])set(field,'—');
      document.querySelectorAll('canvas').forEach(canvas=>canvas.width=canvas.width);
    }
  }
  function edit() {
    version++;stop();lock(true);labels();
    set('player','Updating the effect…');
    clearTimeout(editTimer);
    editTimer=setTimeout(()=>run(),220);
  }
  for(const id of ['lag','drive','echo']) { $(id).oninput=edit; $(id).onchange=()=>run(); }
  $('mode').onchange=()=>run();
  $('shuffle').onclick=()=>{
    $('mode').value='soft';
    $('lag').value=1+Math.floor(Math.random()*128);
    $('drive').value=1.5+.05*Math.floor(Math.random()*43);
    $('echo').value=1.2+.05*Math.floor(Math.random()*25);
    run();
  };
  $('reset').onclick=()=>{
    $('mode').value='soft'; $('lag').value=48;$('drive').value=2.8;$('echo').value=1.65;
    run();
  };
  function changeInput(kind,dry) {
    source=kind; input=dry;
    document.querySelectorAll('[data-clip]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.clip===kind)));
    $('local').setAttribute('aria-pressed',String(kind==='local'));
    $('file-note').hidden=kind!=='local';
    run(!settings||JSON.stringify(config())!==JSON.stringify(settings));
  }
  document.querySelectorAll('[data-clip]').forEach(b=>b.onclick=()=>{
    decodeVersion++;
    changeInput(b.dataset.clip,b.dataset.clip==='pluck'?D.phrase():A.keys());
  });
  $('local').onclick=()=>{stop();$('file').click();};
  $('file').onchange=async()=>{
    const file=$('file').files[0]; if(!file)return;
    $('file').value='';const id=++decodeVersion;
    $('file-note').hidden=false;set('file-note','Decoding locally…');
    try {
      const dry=await A.decode(file);
      if(id!==decodeVersion)return;
      set('file-note',file.name+' · First 3 seconds, converted to mono in this tab.');
      changeInput('local',dry);
    } catch(e) {
      if(id===decodeVersion)set('file-note',e.message+' The previous input is still selected.');
    }
  };
  function save(name,blob) {
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),15000);
  }
  $('save').onclick=()=>save('echo-step-'+S.checkpoints[index]+'.wav',new Blob([A.wav(signals())],{type:'audio/wav'}));
  $('json').onclick=()=>save('live-echo.json',new Blob([JSON.stringify({
    format:'audio-learn-studio-v1',provenance:AudioLearnBuild,completedAt:current.completedAt,userAgent:navigator.userAgent,settings,result,source,
    selectedStep:S.checkpoints[index],errors:current.errors,maxSampleError:current.maxError
  },null,2)],{type:'application/json'}));
  run();
})();
