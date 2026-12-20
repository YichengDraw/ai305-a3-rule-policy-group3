// Use the same replay controls as Studio. Keep only display transforms in memory.
// No JPEG encoding, pixel readback, or physics replay on the control path.
function studioMedia(getView,getLast){
  const id=s=>document.getElementById(s);
  const rec=id('recBtn'), link=id('dlLink'), replay=id('reviewBtn');
  const canRecord=!!(window.MediaRecorder&&HTMLCanvasElement.prototype.captureStream);
  let colors,historyBytes=0,player,stream,objectURL,waiting=false,armed=false;
  const maxBytes=matchMedia('(pointer: coarse)').matches?24<<20:64<<20;
  const canvas=document.createElement('canvas');
  canvas.id='webReplay';
  canvas.style.cssText='width:100%;max-height:62vh;aspect-ratio:4/3;object-fit:contain;cursor:pointer;margin:12px 0;border-radius:10px';
  const paint=canvas.getContext('2d',{alpha:false});
  reviewImage.after(canvas);
  reviewImage.style.display='none';
  canvas.onclick=()=>playReview.click();
  showReviewFrame=i=>{
    const f=reviewFrames[i];if(!f)return;
    reviewIndex=i;scrub.value=i;
    id('reviewCaption').textContent=f.caption;
    id('reviewTime').textContent='Step '+f.step+' / '+reviewFrames.at(-1).step+' · '+f.time.toFixed(2)+' s · '+f.phase;
    project(f);
  };
  function history(x,phase){
    if(!x.step||!x.position)return;
    const pose={step:x.step,running:false,advanced:false};
    let size=0;
    for(const k of ['position','rotation','eyes','orient']){
      pose[k]=Float32Array.from(x[k]);size+=pose[k].byteLength;
    }
    if(reviewFrames.at(-1)?.step===x.step)historyBytes-=reviewFrames.pop().size;
    const split=x.counts.length>1?'Boxes '+x.counts.join(' + '):'Columns '+x.cols.join(' + ');
    const f={pose,colors,size,step:x.step,time:x.step*.05,phase,
      status:x.finished?(x.hold>=5?'success':'failed'):'paused',caption:split+' · Stable '+x.hold+'/5'};
    reviewFrames.push(f);historyBytes+=size;
    while(historyBytes>maxBytes&&reviewFrames.length>1)historyBytes-=reviewFrames.shift().size;
  }
  function project(f){
    const view=getView();if(!view)return;
    if(view.reviewColors!==f.colors){view.updateCookies(f.colors);view.reviewColors=f.colors}
    view.update(f.pose,false,null,1,true);
    const src=view.renderer.domElement;
    if(canvas.width!==src.width||canvas.height!==src.height){canvas.width=src.width;canvas.height=src.height}
    paint.drawImage(src,0,0);
  }
  review.addEventListener('close',()=>{
    const v=getView(),frame=getLast();
    if(v&&frame&&colors){v.updateCookies(colors);v.reviewColors=null;v.update(frame,false)}
  });
  function controls(status){
    replay.disabled=!(reviewFrames.length&&['success','timeout','paused'].includes(status));
    replay.title='Replay at simulation speed · '+reviewFrames.length+' steps';
    if(status==='success'){id('victoryActions').prepend(replay);replay.classList.add('primary')}
    else if(replay.parentElement===id('victoryActions')){rec.before(replay);replay.classList.remove('primary')}
    rec.disabled=!canRecord||waiting||['timeout','success'].includes(status);
    rec.classList.toggle('danger',!!player);
    rec.innerHTML='<svg class="i"><use href="#i-'+(player?'stop':'rec')+'"/></svg>'+(player?'Stop':armed?'Cancel recording':'Record');
    rec.title=canRecord?'Record the live view at wall-clock speed':'Video recording is unavailable in this browser';
  }
  function begin(){
    const view=getView();
    if(!view||!canRecord||player||waiting)return;
    armed=false;
    try{
      const mimeType=['video/mp4;codecs=avc1.42E01E','video/mp4','video/webm;codecs=vp8','video/webm'].find(t=>MediaRecorder.isTypeSupported(t));
      const chunks=[];
      stream=view.renderer.domElement.captureStream(30);
      const r=new MediaRecorder(stream,mimeType?{mimeType,videoBitsPerSecond:3500000}:undefined);
      r.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
      r.onstop=()=>{
        stream?.getTracks().forEach(t=>t.stop());stream=null;player=null;waiting=false;appState.recording=false;
        if(chunks.length){
          const type=chunks[0].type||r.mimeType;
          const ext=type.includes('mp4')?'mp4':'webm';
          if(objectURL)URL.revokeObjectURL(objectURL);
          link.href=objectURL=URL.createObjectURL(new Blob(chunks,{type}));
          link.download='Studio-live.'+ext;link.textContent='↓ '+ext.toUpperCase();link.style.display='inline-flex';
        }else showToast('No video frames captured.');
        controls(appState.status);
      };
      r.onerror=()=>showToast('Recording interrupted. Replay is available when paused.');
      r.start(1000);player=r;appState.recording=true;link.style.display='none';controls(appState.status);
    }catch(e){stream?.getTracks().forEach(t=>t.stop());showToast('Recording unavailable · '+e.message)}
  }
  function stop(){
    if(player&&player.state!=='inactive'){waiting=true;player.stop()}
  }
  rec.onclick=()=>{
    if(player)stop();
    else if(getView()&&getLast())begin();
    else{armed=!armed;if(armed)showToast('Recording will begin with the first step')}
    controls(appState.status);
  };
  return {project,controls,
    material(c){colors=c},
    update(x,status,phase){
      history(x,phase);
      if(x.step&&armed)begin();
      if(x.finished)stop();
      if(player&&!waiting){
        if(status==='paused'&&player.state==='recording')player.pause();
        else if(status==='running'&&player.state==='paused')player.resume();
      }
      if(status!=='running')controls(status);
    },
    pause(){if(player?.state==='recording')player.pause();controls('paused')},
    clear(){
      stop();armed=false;if(review.open)review.close();
      haltReview();reviewFrames.length=0;historyBytes=0;colors=null;
    }
  };
}
