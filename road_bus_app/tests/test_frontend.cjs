/* Minimal DOM contract tests, not a visual browser/screenshot test. No dependencies. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'../index.html'),'utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
class Element{
 constructor(tag='div'){this.tag=tag;this.children=[];this.attrs={};this.dataset={};this.checked=true;this.className='';this._text='';this.clientWidth=700;this.clientHeight=430;this.events={};this.classList={toggle:()=>{}};}
 set textContent(v){this._text=String(v);this.children=[];}
 get textContent(){return this._text+this.children.map(x=>x.textContent).join('');}
 append(...elements){this.children.push(...elements);}
 replaceChildren(...elements){this._text='';this.children=[...elements];}
 setAttribute(k,v){this.attrs[k]=String(v);}
 addEventListener(k,f){this.events[k]=f;}
 querySelectorAll(tag){return this.children.flatMap(e=>[...(e.tag===tag?[e]:[]),...e.querySelectorAll(tag)]);}
 focus(){}
}
function harness(protocol='file:'){
 const els=new Map(),intervals=[],timers=new Map();let seq=0,now=1000,requests=0;
 const document={getElementById:id=>{if(!els.has(id))els.set(id,new Element());return els.get(id);},createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t),activeElement:null,body:new Element('body')};
 const c={console,document,window:{addEventListener:()=>{}},location:{protocol},performance:{now:()=>now},AbortController,
 setTimeout:(f,n)=>{timers.set(++seq,{f,n});return seq;},clearTimeout:id=>timers.delete(id),setInterval:f=>{intervals.push(f);return intervals.length;},
 fetch:(_,opts)=>{requests++;return new Promise((resolve,reject)=>{opts.signal.addEventListener('abort',()=>reject(new Error('aborted')));});}};
 vm.createContext(c);vm.runInContext(script,c);return {c,els,intervals,timers,run:s=>vm.runInContext(s,c),setNow:n=>now=n,requests:()=>requests};
}
let passed=0;function test(name,f){f();passed++;console.log('ok '+name);}
const h=harness();const get=id=>h.els.get(id);
test('offline default has no bus or ETA',()=>{assert.equal(h.run('data.bus'),null);assert.equal(h.run('data.eta'),null);assert.equal(h.run('demo'),false);});
test('four stops and explicit temporary names',()=>{assert.equal(get('stops').querySelectorAll('button').length,4);assert.match(get('stops').textContent,/임시 이름/);});
test('offline no invented road or route geometry',()=>{assert.equal(get('map').querySelectorAll('polyline').length,0);assert.match(get('mapCaption').textContent,/개략도/);});
test('manual demo click explicitly shows sample',()=>{get('demo').onclick();assert.equal(h.run('demo'),true);assert.match(get('banner').textContent,/실제 CARLA 연결이 아닙니다/);assert.match(get('stops').textContent,/예시/);assert.match(get('fresh').textContent,/실시간 아님/);});
test('route checkbox hides path',()=>{get('routeToggle').checked=false;get('routeToggle').onchange();assert.equal(get('map').querySelectorAll('polyline').length,0);get('routeToggle').checked=true;get('routeToggle').onchange();assert.equal(get('map').querySelectorAll('polyline').length,1);});
test('stop selection updates detail',()=>{get('stops').querySelectorAll('button')[2].onclick();assert.match(get('detail').textContent,/3번 정류장/);});
test('stop display names are text, not markup',()=>{h.run("data.stops[0].display_name='<img src=x onerror=alert(1)>';render()");assert.match(get('stops').textContent,/<img src=x/);assert.equal(get('stops').querySelectorAll('img').length,0);});
test('return to live clears sample immediately',()=>{get('demo').onclick();assert.equal(h.run('demo'),false);assert.equal(h.run('data.bus'),null);assert.equal(h.run('data.eta'),null);assert.match(get('banner').textContent,/HTML 単独|HTML 단독/);});
test('client watchdog hides bus and ETA on stale transport',()=>{h.run("data=sample();data.status='connected';data.stale_after_seconds=3;received=1000;demo=false;render()");h.setNow(5000);h.intervals[0]();assert.equal(h.run('data.status'),'stale');assert.equal(h.run('data.bus'),null);assert.equal(h.run('data.eta'),null);assert.equal(get('map').querySelectorAll('path').length,0);});
test('ETA format avoids second precision',()=>{assert.equal(h.run("etaLabel({low_seconds:30,high_seconds:60})"),'0.5–1분 예상');});
const live=harness('http:');
test('one in-flight poll; watchdog never starts duplicate fetch',()=>{assert.equal(live.requests(),1);live.intervals[0]();live.intervals[0]();assert.equal(live.requests(),1);});
test('mode switch aborts previous fetch and isolates demo',()=>{live.els.get('demo').onclick();assert.equal(live.run('demo'),true);assert.equal(live.run('active'),null);assert.equal(live.run('data.status'),'demo');});
console.log(`Passed ${passed} frontend contract tests (not a visual browser test).`);
