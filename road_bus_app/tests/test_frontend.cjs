/* Minimal DOM contract tests, not a visual browser/screenshot test. No dependencies. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'../index.html'),'utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
class Element{
 constructor(tag='div'){this.tag=tag;this.children=[];this.attrs={};this.dataset={};this.checked=true;this.className='';this._text='';this.clientWidth=700;this.clientHeight=430;this.events={};this.style={};this.value='';this.hidden=false;this.classList={toggle:()=>{}};}
 set textContent(v){this._text=String(v);this.children=[];}
 get textContent(){return this._text+this.children.map(x=>x.textContent).join('');}
 append(...elements){this.children.push(...elements);}
 replaceChildren(...elements){this._text='';this.children=[...elements];}
 setAttribute(k,v){this.attrs[k]=String(v);}
 getAttribute(k){return this.attrs[k];}
 removeAttribute(k){delete this.attrs[k];}
 addEventListener(k,f){this.events[k]=f;}
 querySelectorAll(tag){return this.children.flatMap(e=>[...(e.tag===tag?[e]:[]),...e.querySelectorAll(tag)]);}
 focus(){}
}
function harness(protocol='file:'){
 const els=new Map(),intervals=[],timers=new Map(),docEvents={};let seq=0,now=1000,requests=0;
 const document={getElementById:id=>{if(!els.has(id))els.set(id,new Element());return els.get(id);},createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t),addEventListener:(k,f)=>{docEvents[k]=f;},activeElement:null,body:new Element('body')};
 const c={console,document,window:{addEventListener:()=>{}},location:{protocol},performance:{now:()=>now},AbortController,
 setTimeout:(f,n)=>{timers.set(++seq,{f,n});return seq;},clearTimeout:id=>timers.delete(id),setInterval:f=>{intervals.push(f);return intervals.length;},
 fetch:(_,opts)=>{requests++;return new Promise((resolve,reject)=>{opts.signal.addEventListener('abort',()=>reject(new Error('aborted')));});}};
 vm.createContext(c);vm.runInContext(script,c);return {c,els,intervals,timers,docEvents,run:s=>vm.runInContext(s,c),setNow:n=>now=n,requests:()=>requests};
}
let passed=0;function test(name,f){f();passed++;console.log('ok '+name);}
const h=harness();const get=id=>h.els.get(id);
test('offline default has no bus or ETA',()=>{assert.equal(h.run('data.bus'),null);assert.equal(h.run('data.eta'),null);assert.equal(h.run('demo'),false);});
test('nine stops and explicit temporary names',()=>{assert.equal(get('stops').querySelectorAll('button').length,9);assert.match(get('stops').textContent,/임시 이름/);});
test('offline no invented road or route geometry',()=>{assert.equal(get('map').querySelectorAll('polyline').length,0);assert.match(get('mapCaption').textContent,/개략도|보정 전/);});
test('manual demo click explicitly shows sample',()=>{get('demo').onclick();assert.equal(h.run('demo'),true);assert.match(get('banner').textContent,/실제 CARLA 연결이 아닙니다/);assert.match(get('stops').textContent,/예시/);assert.match(get('fresh').textContent,/실시간 아님/);});
test('route checkbox hides path',()=>{get('routeToggle').checked=false;get('routeToggle').onchange();assert.equal(get('map').querySelectorAll('polyline').length,0);get('routeToggle').checked=true;get('routeToggle').onchange();assert.equal(get('map').querySelectorAll('polyline').length,1);});
test('stop selection updates detail',()=>{get('stops').querySelectorAll('button')[2].onclick();assert.match(get('detail').textContent,/3번 정류장/);});
test('stop display names are text, not markup',()=>{h.run("data.stops[0].display_name='<img src=x onerror=alert(1)>';render()");assert.match(get('stops').textContent,/<img src=x/);assert.equal(get('stops').querySelectorAll('img').length,0);});
test('return to live clears sample immediately',()=>{get('demo').onclick();assert.equal(h.run('demo'),false);assert.equal(h.run('data.bus'),null);assert.equal(h.run('data.eta'),null);assert.match(get('banner').textContent,/HTML 単独|HTML 단독/);});
test('client watchdog hides bus and ETA on stale transport',()=>{h.run("data=sample();data.status='connected';data.stale_after_seconds=3;received=1000;demo=false;render()");h.setNow(5000);h.intervals[0]();assert.equal(h.run('data.status'),'stale');assert.equal(h.run('data.bus'),null);assert.equal(h.run('data.eta'),null);assert.equal(get('map').querySelectorAll('path').length,0);});
test('ETA format handles learned_stable, current, reference, and ranges',()=>{assert.equal(h.run("etaLabel({low_seconds:30,high_seconds:60})"),'0.5–1분 예상');assert.match(h.run("etaLabel({distance_m:120,seconds:45,speed_basis:'learned_stable',speed_kmh_used:21.5})"),/학습 예측 \(21.5 km\/h\)/);assert.match(h.run("etaLabel({distance_m:120,seconds:45,speed_basis:'current',speed_kmh_used:18.0})"),/현재 18 km\/h/);});
test('FSD v15 HUD renders 2026 strict Korean RTOR states, 1.55s/3.05s bars, PED TL separation, and compliance badges',()=>{
 h.run("demo=false;controlEnabled=true;liveState={ok:true,weather:{preset:'MidRainyNight',is_night:true,lights_on:true,precipitation:60,wetness:80,precipitation_deposits:60,fog_density:60,sun_altitude_angle:-90},npcs:{vehicles:4,walkers:6},events:{active:[],recent:[],custom_scenarios:0},telemetry:{speed_kmh:12.4,d_lat_m:0.22,steer_rad:0.05,steer_deg:2.9,accel_mps2:-0.5,jerk_mps3:-1.2,stop_state:'DRIVE',wp_cmd:'R',wp_b:0.18,ctl_fps:19.8,wall_fps:19.5,tl:{color:'red',distance_m:14.2,confidence:0.93,lost:0,active:true},ped_tl:{color:'green',lost:0,active:true},rtor:{state:'HOLD_CROSS_VEH',pause_s:2.7,pause_target_s:3.05,stop_dock_prio:false,cross_n:1,cross_dist_m:11.4,strict_2026:true},side_vision:{pax_n:0,left_n:1,veto:true,veto_reason:'left_veh',cross_veh:true},perception:{vis_risk:0.42,aux_seg_on:true},law_compliance:{veh_tl_rule:'RTOR_HOLD',rtor_rule:'HOLD_CROSS_VEH',rtor_2026_strict:true,rtor_full_stop_ok:true,ped_yield:false,side_safety:'CROSS_TRAFFIC',speed_ok:true,lane_ok:true},bus_stop:{front_dist_m:22.1,right_dist_m:18.5}}};renderLiveHud()");
 assert.equal(get('hudRtorPill').textContent,'HOLD CROSS VEH');
 assert.match(get('hudRtorText').textContent,/1대 · 11\.4m/);
 assert.equal(get('hudPedTlVal').textContent,'GREEN');
 assert.equal(get('lawSideBadge').textContent,'CROSS_TRAFFIC');
 assert.equal(get('lawTlBadge').textContent,'RTOR_HOLD');
 assert.match(get('hudStopDet').textContent,/우측광각 18\.5m/);
 assert.match(get('hudPercSub').textContent,/Aux ON/);
 // 2026 strict PAUSE_PED_RED (1.55s full stop bar)
 h.run("liveState.telemetry.ped_tl={color:'red',lost:0,active:true};liveState.telemetry.rtor={state:'PAUSE_PED_RED',pause_s:0.90,pause_target_s:1.55,strict_2026:true};liveState.telemetry.law_compliance.veh_tl_rule='RTOR_FULL_STOP';renderLiveHud()");
 assert.equal(get('hudRtorPill').textContent,'PAUSE 1.55s');
 assert.match(get('hudRtorLawBadge').textContent,/2026 일시정지 의무/);
 assert.equal(get('hudRtorTimer').textContent,'0.90s / 1.55s');
 assert.equal(get('hudRtorBar').style.width,'58%');
 assert.equal(get('lawTlBadge').textContent,'RTOR_FULL_STOP');
 // 2026 strict GO_AFTER_PAUSE (1.55s completed)
 h.run("liveState.telemetry.rtor={state:'GO_AFTER_PAUSE',pause_s:1.55,pause_target_s:1.55,strict_2026:true};liveState.telemetry.law_compliance.veh_tl_rule='RTOR_PROCEED';renderLiveHud()");
 assert.equal(get('hudRtorPill').textContent,'GO AFTER PAUSE');
 assert.equal(get('hudRtorTimer').textContent,'1.55s 완료');
 assert.equal(get('hudRtorBar').style.width,'100%');
 // 2026 strict PAUSE_3S (3.05s full stop bar)
 h.run("liveState.telemetry.rtor={state:'PAUSE_3S',pause_s:1.52,pause_target_s:3.05,strict_2026:true};renderLiveHud()");
 assert.equal(get('hudRtorPill').textContent,'PAUSE 3.05s');
 assert.equal(get('hudRtorTimer').textContent,'1.52s / 3.05s');
 assert.equal(get('hudRtorBar').style.width,'50%');
 // 2026 strict GO_AFTER_3S (3.05s completed)
 h.run("liveState.telemetry.rtor={state:'GO_AFTER_3S',pause_s:3.05,pause_target_s:3.05,strict_2026:true};renderLiveHud()");
 assert.equal(get('hudRtorPill').textContent,'GO AFTER 3S');
 assert.equal(get('hudRtorTimer').textContent,'3.05s 완료');
 assert.equal(get('hudRtorBar').style.width,'100%');
});
test('3-camera vision UI shows graceful offline fallback and live state without broken image',()=>{
 h.run("demo=false;visionEnabled=true;visionOnline=false;renderVisionUI()");
 assert.equal(get('visionImg').hidden,true);
 assert.equal(get('visionFallback').hidden,false);
 assert.equal(get('visionConnBadge').textContent,'오프라인 대기');
 h.run("visionOnline=true;renderVisionUI()");
 assert.equal(get('visionImg').hidden,false);
 assert.equal(get('visionFallback').hidden,true);
 const initialSrc=get('visionImg').getAttribute('src');
 assert.match(initialSrc,/^\/api\/vision\/stream\.mjpg\?t=/);
 // Size toggles & expanded lightbox modal NEVER reload or drop the MJPEG src!
 get('visionSizeLarge').onclick({});
 assert.match(get('visionStage').className,/size-large/);
 assert.equal(get('visionImg').getAttribute('src'),initialSrc);
 get('visionExpandBtn').onclick({});
 assert.match(get('visionStage').className,/expanded/);
 assert.equal(get('visionBackdrop').hidden,false);
 assert.equal(get('visionImg').getAttribute('src'),initialSrc);
 // ESC closes modal cleanly without dropping stream
 h.docEvents.keydown({key:'Escape'});
 assert.equal(h.run('visionExpanded'),false);
 assert.equal(get('visionBackdrop').hidden,true);
 assert.equal(get('visionImg').getAttribute('src'),initialSrc);
 // Double-click on visionImg re-expands modal cleanly
 get('visionImg').events.dblclick();
 assert.equal(h.run('visionExpanded'),true);
 get('visionModalClose').onclick();
 assert.equal(h.run('visionExpanded'),false);
});
test('Scenario Studio visual builder creates valid JSON-DSL payloads and Dry-Run preview card',()=>{
 const byId=id=>h.c.document.getElementById(id);
 byId('scTitle').value='RTOR 교차차량 테스트';
 byId('scAction').value='veh_cross_traffic';
 byId('scLocMode').value='ego_ahead';
 byId('scOffset').value='24';
 byId('scSpeed').value='6.5';
 byId('scTrigger').value='immediate';
 const built=JSON.parse(h.run('JSON.stringify(buildScenarioPayloadFromForm())'));
 assert.equal(built.action.type,'veh_cross_traffic');
 assert.equal(built.location.mode,'ego_ahead');
 assert.equal(built.location.offset_m,24);
 assert.equal(built.action.params.speed_mps,6.5);
 h.run('controlEnabled=false');
 byId('btnScPlan').onclick();
 assert.equal(byId('scenDryRunCard').hidden,false);
 assert.match(byId('scenDryRunBody').textContent,/veh_cross_traffic/);
});
const live=harness('http:');
test('one in-flight poll; watchdog never starts duplicate fetch',()=>{assert.equal(live.requests(),1);live.intervals[0]();live.intervals[0]();assert.equal(live.requests(),1);});
test('mode switch aborts previous fetch and isolates demo',()=>{live.els.get('demo').onclick();assert.equal(live.run('demo'),true);assert.equal(live.run('active'),null);assert.equal(live.run('data.status'),'demo');});
console.log(`Passed ${passed} frontend contract tests (not a visual browser test).`);
