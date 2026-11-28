'use strict';
const $ = id => document.getElementById(id);
const money = value => '₹' + Number(value).toFixed(2);
const num = value => Number(value).toFixed(4);
const titles = ['The question', 'Choose a rule', 'Measure error', 'Choose direction', 'Train & replay'];
const colors = {blue:'#245cd8', orange:'#d06a25', green:'#168260', dark:'#243950', pale:'#b7c9e8'};
const chartConfig = {responsive:true, displayModeBar:false};
const chartFont = {family:'Segoe UI, Arial, sans-serif', size:12, color:'#4b617b'};
let config, states=[], position=0, stage=0, mode='two', busy=false;
let playing=false, timer=null, focusTrip=4, nudge=null, surfaceCache=null, stopReason=null;

function loss(base, rate) {
  return config.trips.reduce((sum,[distance,fare]) => sum+(base+distance*rate-fare)**2,0)/config.trips.length;
}
function current(){return states[position];}
function reference(){return config.reference[mode];}
function distance(){return Number($('query-distance').value);}
function learningRate(){
  const rate=Number($('learning-rate').value);
  if(!Number.isFinite(rate)||rate<=0||rate>1) throw new Error('Choose a learning rate greater than 0 and at most 1.');
  return rate;
}
function notice(message){$('error').textContent=message; $('error').hidden=!message;}
function table(headers,rows){return `<div class="table-wrap"><table><thead><tr>${headers.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;}
function controls(){
  document.querySelectorAll('[data-work]').forEach(button=>button.disabled=busy);
  $('play').disabled=busy&&!playing;
  $('mode').disabled=busy;
  $('base').disabled=$('base-slider').disabled=busy||$('mode').value==='one';
  $('rate').disabled=$('rate-slider').disabled=busy;
  $('learning-rate').disabled=busy;
  $('history').disabled=busy||states.length<2;
  $('back-step').disabled=busy||position===0;
  $('play').textContent=playing?'Pause':'Auto-play';
  $('run-status').textContent=busy?'CALCULATING':playing?'PLAYING':stopReason?'PAUSED':position?'REPLAYABLE':'READY';
}
function pause(){playing=false;clearTimeout(timer);timer=null;controls();}
async function simulate(payload){
  const response=await fetch('/api/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data=await response.json();
  if(!response.ok)throw new Error(data.error||'Calculation failed.');
  return data;
}
async function reset(){
  if(busy)return;
  pause();notice('');
  try{
    const selectedMode=$('mode').value;
    const base=selectedMode==='one'?0:Number($('base').value), rate=Number($('rate').value), eta=learningRate();
    if($('rate').value===''||($('base').value===''&&selectedMode==='two')||!Number.isFinite(base)||!Number.isFinite(rate))throw new Error('Enter both starting guesses.');
    if(base < -100 || base >150 || rate < -50 || rate >100)throw new Error('For initial exploration, use base fare −100 to 150 and rate −50 to 100.');
    busy=true;controls();
    const result=await simulate({base,rate,mode:selectedMode,learning_rate:eta,steps:0});
    mode=selectedMode;states=result.states;position=0;nudge=null;stopReason=null;surfaceCache=null;
    $('base').value=base;$('base-slider').value=base;
    $('rate-slider').value=rate;
    $('draft-note').textContent='Guesses applied. Changing a slider starts a fresh run when you release it.';
    render();
  }catch(error){notice(error.message);}
  finally{busy=false;controls();}
}
async function advance(count=1){
  if(busy)return;
  notice('');nudge=null;
  const destination=position+count;
  if(destination<states.length){position=destination;render();return;}
  const needed=destination-(states.length-1);
  if(states.length+needed>10001){pause();notice('This run holds up to 10,000 updates. Reset to start a new experiment.');return;}
  try{
    const eta=learningRate();busy=true;controls();
    const last=states[states.length-1];
    const result=await simulate({base:last.base,rate:last.rate,mode,learning_rate:eta,steps:needed});
    states.push(...result.states.slice(1));position=states.length-1;
    stopReason=result.stopped;
    if(stopReason){pause();notice(stopReason);}
    render();
  }catch(error){pause();notice(error.message);}
  finally{busy=false;controls();}
}
async function playTick(){
  if(!playing)return;
  await advance(1);
  if(playing)timer=setTimeout(playTick,Number($('speed').value));
}
function setStage(next){
  pause();stage=Math.max(0,Math.min(4,next));nudge=null;render();
}

function render(){
  if(!states.length)return;
  const point=current(),q=distance();
  $('steps').innerHTML=titles.map((title,i)=>`<button class="${stage===i?'active':''}" aria-current="${stage===i?'step':'false'}" data-stage="${i}">${i+1}. ${title}</button>`).join('');
  document.querySelectorAll('[data-stage]').forEach(button=>button.onclick=()=>setStage(Number(button.dataset.stage)));
  $('equation').innerHTML=mode==='two'
    ?`<div class="formula">fare = <span class="base-color">${money(point.base)}</span> + distance × <span class="rate-color">${money(point.rate)}/km</span></div>`
    :`<div class="formula">fare = distance × <span class="rate-color">${money(point.rate)}/km</span> <span class="small">(base fixed at ₹0)</span></div>`;
  $('step-value').textContent=position;
  $('loss-value').textContent=point.loss>1e6?point.loss.toExponential(3):point.loss.toFixed(4);
  $('query-label').textContent=`Fare for ${q} km`;
  $('query-value').textContent=money(point.base+q*point.rate);
  $('history').max=states.length-1;$('history').value=position;
  $('history-label').textContent=`${position} / ${states.length-1}`;
  $('lesson-position').textContent=`Lesson ${stage+1} of 5`;
  $('previous-lesson').disabled=stage===0;
  $('next-lesson').hidden=stage===4;
  $('training').hidden=stage!==4;
  $('training-controls').hidden=stage!==4;
  renderLesson();renderDetail();renderFare();renderCost();
  if(stage===4){renderUpdate();renderHistory();}
  controls();
}

function renderLesson(){
  const content=[
    ['What are we trying to predict?', 'A distance goes in; a fare comes out.', 'The eight recorded trips are our examples. The question “What should 6.5 km cost?” is a new input. We fit one rule to the recorded trips, then use that rule to answer the new question.'],
    ['Why not just guess ₹50 for 2 km?', 'That is one point. Many lines can pass through it.', 'A <strong>base fare</strong> is the part of the predicted bill that does not depend on distance. A <strong>price per km</strong> controls how much the predicted bill rises per kilometre. These are two settings of a rule—not two output fares.'],
    ['How wrong is this whole line?', 'Compare the rule with every recorded fare.', 'For each trip: predicted fare minus actual fare gives an error. Square each error, then average all eight. That one number is the loss for your current rule. Different settings of the rule give different loss values.'],
    ['Which way should each setting move?', 'Ask about one parameter at a time; update them together.', mode==='two'?'To measure the effect of the base fare, hold the per-km rate fixed. To measure the effect of the rate, hold the base fare fixed. Autograd calculates these two derivatives at the same current pair. A training update then changes both parameters.':'This model has only one adjustable parameter: the price per km. The base is fixed at zero. There is only one loss derivative needed for training.'],
    ['Watch one training update happen.', 'The data stay fixed. The line and its loss change.', 'Choose “Next update” to see the arithmetic once. Use auto-play to watch successive changes, or add a batch and replay every recorded step with the slider. The orange point on the loss graph tracks the current rule.']
  ][stage];
  $('lesson').innerHTML=`<p class="eyebrow">LESSON ${stage+1} · ${content[0]}</p><h2>${content[1]}</h2><p>${content[2]}</p>`;
}

function renderDetail(){
  const p=current(),ref=reference(),q=distance();
  if(stage===0){
    $('detail').innerHTML=`<h2>Known examples and adjustable guesses are different things.</h2><div class="two-col"><div><h3>What we know</h3>${table(['Distance: input','Fare paid: known answer'],config.trips.map(([x,y])=>[`${x} km`,money(y)]))}<p class="small">Invented teaching data. None of the eight trips is 6.5 km.</p></div><div><h3>What we are guessing</h3><p>The rule has a base fare and a price per km. In the one-parameter mode, the base is fixed at zero. These settings let the same rule make predictions for 1 km, 2 km, 6.5 km, or any other distance.</p><div class="math">Current rule at ${q} km:<br>${money(p.base)} + ${q} × ${money(p.rate)}<br>= ${money(p.base+q*p.rate)}</div><p class="note"><b>Two axes does not mean two trainable parameters.</b> Distance and fare are the axes of the data graph. Base fare and price per km are settings that choose a line on that graph.</p></div></div>`;
  }else if(stage===1){
    $('detail').innerHTML=`<h2>Three different rules that all predict ₹50 at 2 km</h2><p>Click each example. The purple point stays at (2 km, ₹50), but the rest of the line changes. These examples use the two-parameter rule.</p><div class="three-col">${[[0,25],[30,10],[40,5]].map(([b,r])=>`<div class="option-card"><b>${money(b)} + distance × ${money(r)}</b><p>At 2 km: ${money(b+2*r)}</p><p>At 6.5 km: ${money(b+6.5*r)}</p><button class="preset" data-base="${b}" data-rate="${r}" data-work>Try ${money(b)} base + ${money(r)}/km</button></div>`).join('')}</div><div class="two-col"><div><h3 class="base-color">Base fare moves the line up or down</h3><p>It is the rule’s predicted fare at 0 km. Here it represents a distance-independent charge. It is <b>not</b> the total fare for 2 km, and “base” does not mean “initial guess.”</p></div><div><h3 class="rate-color">Price per km changes the line’s slope</h3><p>Holding the base fare fixed, this setting controls how much the predicted fare changes when distance increases by 1 km.</p></div></div><p class="note">You can choose a one-parameter model. Select <b>“Price per km only”</b> on the left. That fixes the base to zero and forces the line through (0, 0). It is a different, more restricted rule.</p>`;
    document.querySelectorAll('.preset').forEach(button=>button.onclick=()=>{
      $('mode').value='two';$('base').value=button.dataset.base;$('rate').value=button.dataset.rate;reset();
    });
  }else if(stage===2){
    const [x,y]=config.trips[focusTrip],pred=p.predictions[focusTrip],error=pred-y;
    $('detail').innerHTML=`<h2>One line produces eight errors.</h2><label for="inspect-trip">Inspect one recorded trip</label><select id="inspect-trip">${config.trips.map(([d,f],i)=>`<option value="${i}" ${i===focusTrip?'selected':''}>${d} km · actual fare ${money(f)}</option>`).join('')}</select><div class="math">Predicted fare = ${num(p.base)} + ${x} × ${num(p.rate)} = ${num(pred)}<br>Error = ${num(pred)} − ${num(y)} = ${num(error)}<br>Squared error = (${num(error)})² = ${num(error*error)}</div>${table(['Distance','Actual fare','Predicted fare','Error','Squared error'],config.trips.map(([d,f],i)=>[`${d} km`,money(f),money(p.predictions[i]),num(p.predictions[i]-f),num((p.predictions[i]-f)**2)]))}<div class="math">Loss = sum of these eight squared errors ÷ 8<br>= ${num(p.loss*8)} ÷ 8 = ${num(p.loss)}</div><p class="note">${mode==='two'?'One point on the 3D loss surface = one (base fare, price per km) pair and its loss. The entire 2D prediction line corresponds to that one point.':'With the base fixed at zero, each price-per-km guess has one loss. The loss graph is now a 2D curve, like your original g(w) example.'}</p>`;
    $('inspect-trip').onchange=event=>{focusTrip=Number(event.target.value);renderDetail();renderFare();};
  }else if(stage===3){
    $('detail').innerHTML=`<h2>Look at a slice of the loss graph.</h2><p>These curves vary one parameter while holding the other at its current value. Their slope at the orange point is the corresponding partial derivative.</p><div class="two-col">${mode==='two'?`<div><h3 class="base-color">Vary base fare only</h3><p class="small">Hold price per km at ${money(p.rate)}.</p><div id="base-slice" class="slice-plot"></div><p>Derivative: <b>${num(p.base_gradient)}</b></p><div class="nudge-row"><button data-nudge="base,-1">Try base −₹1</button><button data-nudge="base,1">Try base +₹1</button></div></div>`:''}<div><h3 class="rate-color">Vary price per km only</h3><p class="small">Hold base fare at ${money(p.base)}.</p><div id="rate-slice" class="slice-plot"></div><p>Derivative: <b>${num(p.rate_gradient)}</b></p><div class="nudge-row"><button data-nudge="rate,-1">Try rate −₹1/km</button><button data-nudge="rate,1">Try rate +₹1/km</button></div></div></div><div id="nudge-result" class="note">Try a small change above. The dashed line and purple point will show a hypothetical change; your training state stays fixed.</div><button id="clear-nudge">Clear hypothetical change</button><p class="small">A derivative measures an infinitesimal change. The ±1 buttons show an actual finite change, so their loss difference need not equal the derivative. With a small enough learning rate, moving opposite the gradient lowers loss locally.</p>`;
    document.querySelectorAll('[data-nudge]').forEach(button=>button.onclick=()=>{
      const [key,amount]=button.dataset.nudge.split(',');
      nudge={base:p.base,rate:p.rate,key,amount:Number(amount)};nudge[key]+=Number(amount);
      renderNudge();renderFare();renderCost();
    });
    $('clear-nudge').onclick=()=>{nudge=null;renderNudge();renderFare();renderCost();};
    renderSlices();renderNudge();
  }else{
    $('detail').innerHTML=`<h2>What is changing during training?</h2><p>${mode==='two'?'<b>Two parameter values</b> change: base fare and price per km. The input distances and recorded fares do not change.':'<b>Only price per km</b> changes. The base remains exactly zero; the data remain fixed.'}</p><div class="math">${mode==='two'?'new base = old base − learning rate × base derivative<br>':''}new rate = old rate − learning rate × rate derivative</div><details><summary>Compare the best possible fits of the two rules</summary>${table(['Rule','Best base','Best rate','Lowest loss'],['one','two'].map(m=>[m==='one'?'Price per km only':'Base fare + price per km',money(config.reference[m].base),money(config.reference[m].rate),num(config.reference[m].loss)]))}<p class="small">These are least-squares references calculated from the same data for comparison. Training does not use these values. The one-parameter rule cannot shift the line upward, so it fits these particular records less well.</p></details>`;
  }
}

function renderNudge(){
  if(!$('nudge-result'))return;
  if(!nudge){$('nudge-result').textContent='Try a small change above. Your training state stays fixed.';return;}
  const before=current().loss,after=loss(nudge.base,nudge.rate);
  $('nudge-result').innerHTML=`Hypothetical ${nudge.key==='base'?'base fare':'rate'} change: <b>${nudge.amount>0?'+':''}${nudge.amount}</b>. Other parameter held fixed.<br>Loss: ${num(before)} → <b>${num(after)}</b> (${after<before?'decreased':'increased'}). This is a preview, not a training update.`;
}

function renderFare(){
  const p=current(),q=distance(),right=Math.max(9,q+0.5),data=[];
  const pathX=[0,right];
  if(stage===1){
    [[0,25],[30,10],[40,5]].forEach(([b,r])=>data.push({x:pathX,y:pathX.map(x=>b+r*x),type:'scatter',mode:'lines',line:{color:'#d5dced',width:1.5,dash:'dot'},showlegend:false,hoverinfo:'skip'}));
  }
  if(stage>=2){
    config.trips.forEach(([x,y],i)=>data.push({x:[x,x],y:[y,p.predictions[i]],type:'scatter',mode:'lines',line:{color:i===focusTrip?colors.orange:'#dcb9a2',width:i===focusTrip?3:1.4},showlegend:false,hoverinfo:'skip'}));
  }
  if(position>0){const previous=states[position-1];data.push({x:pathX,y:pathX.map(x=>previous.base+x*previous.rate),type:'scatter',mode:'lines',name:'Previous line',line:{color:'#aebbd0',width:2,dash:'dash'}});}
  data.push({x:pathX,y:pathX.map(x=>p.base+p.rate*x),type:'scatter',mode:'lines',name:'Current rule',line:{color:colors.blue,width:3},hovertemplate:'%{x:.2f} km<br>Predicted ₹%{y:.2f}<extra>Current rule</extra>'});
  data.push({x:config.trips.map(t=>t[0]),y:config.trips.map(t=>t[1]),type:'scatter',mode:'markers',name:'Recorded trips',marker:{color:colors.dark,size:8},hovertemplate:'%{x} km<br>Actual fare ₹%{y}<extra>Recorded trip</extra>'});
  data.push({x:[q],y:[p.base+q*p.rate],type:'scatter',mode:'markers',name:`Prediction at ${q} km`,marker:{color:colors.orange,size:11,symbol:'diamond'},hovertemplate:'%{x} km<br>Predicted ₹%{y:.2f}<extra>New question</extra>'});
  if(stage===1)data.push({x:[2],y:[50],type:'scatter',mode:'markers',name:'The single ₹50 guess',marker:{color:'#8752b4',size:13,symbol:'star'},hovertemplate:'2 km, ₹50<br>One point, many possible lines<extra></extra>'});
  if(nudge)data.push({x:pathX,y:pathX.map(x=>nudge.base+nudge.rate*x),type:'scatter',mode:'lines',name:'Hypothetical change',line:{color:'#8752b4',width:3,dash:'dash'}});
  const yValues=[0,140,...data.flatMap(trace=>trace.y)];
  const low=Math.min(...yValues),high=Math.max(...yValues),padding=(high-low)*.08;
  Plotly.react('fare-plot',data,{font:chartFont,margin:{l:58,r:14,t:16,b:85},paper_bgcolor:'#fff',plot_bgcolor:'#f8faff',xaxis:{title:{text:'Distance travelled (km)'},range:[0,right],gridcolor:'#e5ecf5',zeroline:false},yaxis:{title:{text:'Fare (₹)'},range:[low-padding,high+padding],gridcolor:'#e5ecf5',zerolinecolor:'#c8d5e7'},legend:{orientation:'h',x:0,y:-.25,font:{size:10}},uirevision:`fare-${stage}`,shapes:[{type:'line',x0:q,x1:q,y0:0,y1:1,yref:'paper',line:{color:'#e6b794',width:1,dash:'dot'}}]},chartConfig);
  $('fare-caption').textContent=stage===1?'The purple point is an illustrative guess, not a recorded training trip.':q>8||q<1?'This query lies outside the recorded 1–8 km range: the line is extrapolating.':stage>=2?'Vertical error bars connect each recorded fare to its prediction.':'The fare graph remains 2D, even when we adjust two settings of the line.';
}

function surfaceData(){
  const p=current(),ref=reference();
  const visible=states.slice(0,position+1);
  const bs=visible.map(v=>v.base),rs=visible.map(v=>v.rate);
  if(nudge){bs.push(nudge.base);rs.push(nudge.rate);}
  const bMin=Math.min(-10,...bs,ref.base)-5,bMax=Math.max(65,...bs,ref.base)+5;
  const rMin=Math.min(0,...rs,ref.rate)-2,rMax=Math.max(22,...rs,ref.rate)+2;
  const key=[bMin,bMax,rMin,rMax].join(',');
  if(surfaceCache?.key===key)return surfaceCache;
  const bases=Array.from({length:37},(_,i)=>bMin+(bMax-bMin)*i/36);
  const rates=Array.from({length:37},(_,i)=>rMin+(rMax-rMin)*i/36);
  const z=rates.map(r=>bases.map(b=>loss(b,r)));
  surfaceCache={key,bases,rates,z};return surfaceCache;
}

function renderCost(){
  const reveal=stage>=2;
  $('cost-placeholder').hidden=reveal;$('cost-plot').hidden=!reveal;
  $('cost-tools').hidden=!reveal||mode==='one';
  $('cost-title').textContent=mode==='two'?'The loss surface':'The loss curve';
  $('cost-badge').textContent=mode==='two'?'3D':'2D';
  $('cost-description').textContent=mode==='two'?'Base fare + price per km choose a rule. Height shows that rule’s loss.':'Base is fixed at ₹0. One adjustable rate produces a 2D loss curve.';
  $('cost-caption').textContent=reveal?(mode==='two'?'Orange = current rule · green = best fit · drag to rotate the 3D view.':'Orange = current rate · green = best possible rate with base fixed at zero.'):'The loss graph has parameter axes, not a distance axis.';
  if(!reveal)return;
  const p=current(),ref=reference(),path=states.slice(0,position+1);
  if(mode==='one'){
    const rates=path.map(s=>s.rate);if(nudge)rates.push(nudge.rate);
    const low=Math.min(0,...rates,ref.rate)-3,high=Math.max(30,...rates,ref.rate)+3;
    const grid=Array.from({length:101},(_,i)=>low+(high-low)*i/100);
    const data=[{x:grid,y:grid.map(r=>loss(0,r)),type:'scatter',mode:'lines',name:'Loss at each rate',line:{color:colors.blue,width:3}},
      {x:path.map(s=>s.rate),y:path.map(s=>s.loss),type:'scatter',mode:'lines',name:'Training path',line:{color:colors.orange,width:2}},
      {x:[p.rate],y:[p.loss],type:'scatter',mode:'markers',name:'Current rate',marker:{size:11,color:colors.orange}},
      {x:[ref.rate],y:[ref.loss],type:'scatter',mode:'markers',name:'Best fit',marker:{size:9,color:colors.green,symbol:'diamond'}}];
    if(nudge)data.push({x:[nudge.rate],y:[loss(nudge.base,nudge.rate)],type:'scatter',mode:'markers',name:'Hypothetical',marker:{color:'#8752b4',size:10}});
    Plotly.react('cost-plot',data,{font:chartFont,margin:{l:60,r:15,t:15,b:75},xaxis:{title:{text:'Price per km (₹/km)'}},yaxis:{title:{text:'Mean squared error'}},legend:{orientation:'h',y:-.24,font:{size:10}},uirevision:'one'},chartConfig);
    return;
  }
  const surface=surfaceData(),is3d=$('cost-view').value==='surface';
  if(is3d){
    const data=[{type:'surface',x:surface.bases,y:surface.rates,z:surface.z,colorscale:[[0,'#9bc7de'],[.4,'#6b93c3'],[1,'#d5e1ed']],opacity:.78,showscale:false,hovertemplate:'Base ₹%{x:.2f}<br>Rate ₹%{y:.2f}/km<br>Loss %{z:.2f}<extra>Possible rule</extra>'},
      {type:'scatter3d',mode:'lines',x:path.map(s=>s.base),y:path.map(s=>s.rate),z:path.map(s=>s.loss),name:'Training path',line:{color:colors.orange,width:6}},
      {type:'scatter3d',mode:'markers',x:[p.base],y:[p.rate],z:[p.loss],name:'Current rule',marker:{color:colors.orange,size:5},hovertemplate:'Base ₹%{x:.4f}<br>Rate ₹%{y:.4f}/km<br>Loss %{z:.4f}<extra>Current rule</extra>'},
      {type:'scatter3d',mode:'markers',x:[ref.base],y:[ref.rate],z:[ref.loss],name:'Best fit',marker:{color:colors.green,size:4,symbol:'diamond'}}];
    if(nudge)data.push({type:'scatter3d',mode:'markers',x:[nudge.base],y:[nudge.rate],z:[loss(nudge.base,nudge.rate)],name:'Hypothetical',marker:{color:'#8752b4',size:5}});
    Plotly.react('cost-plot',data,{font:chartFont,margin:{l:0,r:0,t:5,b:20},scene:{xaxis:{title:{text:'Base fare (₹)'}},yaxis:{title:{text:'Price / km (₹)'}},zaxis:{title:{text:'Loss (MSE)'},rangemode:'tozero'},camera:{eye:{x:1.65,y:1.65,z:1.1}},aspectratio:{x:1,y:1,z:.65}},legend:{orientation:'h',y:-.04,font:{size:10}},uirevision:'surface'},chartConfig).catch(()=>{
      $('cost-view').value='contour';notice('3D rendering is unavailable in this browser. Showing the equivalent top-down loss contours.');renderCost();
    });
  }else{
    const data=[{type:'contour',x:surface.bases,y:surface.rates,z:surface.z,colorscale:'Blues',reversescale:true,showscale:false,ncontours:25,hovertemplate:'Base ₹%{x:.2f}<br>Rate ₹%{y:.2f}/km<br>Loss %{z:.2f}<extra></extra>'},
      {type:'scatter',mode:'lines',x:path.map(s=>s.base),y:path.map(s=>s.rate),line:{color:colors.orange,width:3},name:'Training path'},
      {type:'scatter',mode:'markers',x:[p.base],y:[p.rate],marker:{color:colors.orange,size:11},name:'Current rule'},
      {type:'scatter',mode:'markers',x:[ref.base],y:[ref.rate],marker:{color:colors.green,size:10,symbol:'diamond'},name:'Best fit'}];
    if(nudge)data.push({type:'scatter',mode:'markers',x:[nudge.base],y:[nudge.rate],name:'Hypothetical',marker:{color:'#8752b4',size:10}});
    Plotly.react('cost-plot',data,{font:chartFont,margin:{l:60,r:15,t:10,b:75},xaxis:{title:{text:'Base fare (₹)'}},yaxis:{title:{text:'Price per km (₹/km)'}},legend:{orientation:'h',y:-.23,font:{size:10}},uirevision:'contour'},chartConfig);
  }
}

function renderSlices(){
  const p=current();
  for(const key of mode==='two'?['base','rate']:['rate']){
    const center=p[key],span=key==='base'?25:8;
    const x=Array.from({length:81},(_,i)=>center-span+2*span*i/80);
    const y=x.map(v=>key==='base'?loss(v,p.rate):loss(p.base,v));
    Plotly.react(key+'-slice',[{x,y,type:'scatter',mode:'lines',line:{color:key==='base'?colors.blue:colors.orange,width:2},showlegend:false},{x:[center],y:[p.loss],type:'scatter',mode:'markers',marker:{size:10,color:colors.orange},showlegend:false}],{font:chartFont,margin:{l:55,r:10,t:10,b:45},xaxis:{title:{text:key==='base'?'Base fare (₹)':'Price per km (₹/km)'}},yaxis:{title:{text:'Loss'}}},chartConfig);
  }
}

function renderUpdate(){
  const after=current();
  if(position===0){$('update-detail').innerHTML=`<div class="note">No update yet. Click “Next update” to calculate derivatives at this pair of guesses and apply the update rule.</div>`;return;}
  const before=states[position-1],eta=after.learning_rate_used;
  $('update-detail').innerHTML=`<h3>Update ${position}: from step ${position-1} to step ${position}</h3><div class="math">${mode==='two'?`Base: ${num(before.base)} − ${eta} × (${num(before.base_gradient)}) = <b>${num(after.base)}</b><br>`:'Base: fixed at 0; no base update.<br>'}Rate: ${num(before.rate)} − ${eta} × (${num(before.rate_gradient)}) = <b>${num(after.rate)}</b><br>Loss: ${num(before.loss)} → <b>${num(after.loss)}</b></div><p class="${after.loss<=before.loss?'good':'warning'}">${after.loss<=before.loss?'Loss decreased or stayed equal.':'Loss increased. The learning rate can be too large; a gradient step is not guaranteed to help at every size.'}</p><p class="small">The derivatives used for this update were evaluated before changing the parameters. The prediction line and loss point now show the updated rule. A partial derivative holds the other parameter fixed only while measuring sensitivity.</p>`;
}

function renderHistory(){
  const p=current();
  Plotly.react('history-plot',[{x:states.map((_,i)=>i),y:states.map(s=>s.loss),type:'scatter',mode:'lines',line:{color:colors.blue,width:2},name:'Recorded loss'},{x:[position],y:[p.loss],type:'scatter',mode:'markers',marker:{color:colors.orange,size:10},name:'Selected step'}],{font:chartFont,margin:{l:65,r:15,t:15,b:50},xaxis:{title:{text:'Training updates'},rangemode:'tozero'},yaxis:{title:{text:'Loss (MSE)'},rangemode:'tozero'},showlegend:false,uirevision:'history'},chartConfig);
}

$('apply').onclick=reset;
$('mode').onchange=()=>{if($('mode').value==='one')$('base').value=0;reset();};
for(const key of ['base','rate']){
  $(key+'-slider').oninput=event=>$(key).value=event.target.value;
  $(key+'-slider').onchange=reset;
  $(key).oninput=()=>{$('draft-note').textContent='Click “Apply guesses & reset” to use these edited values.';};
  $(key).onkeydown=event=>{if(event.key==='Enter')reset();};
}
$('query-distance').onchange=()=>{
  const q=distance();if(!Number.isFinite(q)||q<0||q>30||$('query-distance').value===''){
    notice('Choose a query distance from 0 to 30 km.');$('query-distance').value=6.5;
  }else notice('');render();
};
$('learning-rate').onchange=()=>{pause();try{learningRate();notice('');}catch(error){notice(error.message);}};
$('previous-lesson').onclick=()=>setStage(stage-1);
$('next-lesson').onclick=()=>setStage(stage+1);
$('next-step').onclick=()=>{pause();advance(1);};
$('back-step').onclick=()=>{pause();position=Math.max(0,position-1);nudge=null;render();};
$('ten').onclick=()=>{pause();advance(10);};
$('hundred').onclick=()=>{pause();advance(100);};
$('thousand').onclick=()=>{pause();advance(1000);};
$('play').onclick=()=>{if(playing){pause();return;}playing=true;controls();playTick();};
$('history').oninput=event=>{pause();position=Number(event.target.value);nudge=null;render();};
$('cost-view').onchange=renderCost;
$('reset-camera').onclick=()=>{
  if(mode==='two'&&$('cost-view').value==='surface')Plotly.relayout('cost-plot',{'scene.camera':{eye:{x:1.65,y:1.65,z:1.1}}});
  else Plotly.relayout('cost-plot',{'xaxis.autorange':true,'yaxis.autorange':true});
};
$('export').onclick=()=>{
  const blob=new Blob([JSON.stringify({mode,trips:config.trips,query_distance:distance(),selected_step:position,states},null,2)],{type:'application/json'});
  const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='fare-training-run.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};

(async()=>{
  try{
    if(typeof Plotly==='undefined')throw new Error('The local chart library could not load. Reload this page.');
    const response=await fetch('/api/config');if(!response.ok)throw new Error('Could not load the trip records.');
    config=await response.json();await reset();
  }catch(error){notice(error.message);}
})();
