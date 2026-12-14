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
// Synthetic math fixtures below are NOT Town10 georeferencing.
let passed=0;function test(name,f){f();passed++;console.log('ok '+name);}
const h=harness(),run=s=>h.run(s),get=id=>h.els.get(id);
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-7,`${a} != ${b}`);
run("var WTEST=[[0,0],[100,0],[100,100],[0,100]], MTEST=[2,.3,150,-.1,3,100], PTEST=WTEST.map(p=>transformPoint(MTEST,p));");
test('official image embedded as data URI; no guessed offline markers',()=>{const image=get('map').querySelectorAll('image')[0];assert.ok(image.attrs.href.startsWith('data:image/webp;base64,'));assert.equal(get('map').querySelectorAll('circle').length,0);assert.match(get('mapCaption').textContent,/보정 전/);});
test('four point affine fit',()=>{run('var FTEST=fitCalibration(WTEST,PTEST)');for(let i=0;i<6;i++)close(run(`FTEST.matrix[${i}]`),run(`MTEST[${i}]`));close(run('FTEST.max'),0);});
test('forward world to image position',()=>{close(run('transformPoint(FTEST.matrix,[50,20])[0]'),256);close(run('transformPoint(FTEST.matrix,[50,20])[1]'),155);});
test('reflection is allowed',()=>{run('var RF=fitCalibration(WTEST,WTEST.map(p=>transformPoint([2,0,100,0,-2,400],p)))');close(run('transformHeading(RF.matrix,90)'),-90);});
test('rotation transforms heading',()=>{close(run('transformHeading([0,-2,500,2,0,100],0)'),90);});
test('sheared heading uses transformed vector',()=>{const expected=Math.atan2(2.9,2.3)*180/Math.PI;close(run('transformHeading(MTEST,45)'),expected);});
test('NaN and infinite coordinates rejected',()=>{assert.throws(()=>run('fitCalibration([[NaN,0],...WTEST.slice(1)],PTEST)'));assert.throws(()=>run('fitCalibration(WTEST,[[Infinity,1],...PTEST.slice(1)])'));});
test('out of bounds image clicks rejected',()=>{assert.throws(()=>run('fitCalibration(WTEST,[[1281,10],...PTEST.slice(1)])'));assert.equal(run('inImage([-1,0])'),false);});
test('repeated pixel points rejected',()=>assert.throws(()=>run('fitCalibration(WTEST,[PTEST[0],PTEST[0],PTEST[2],PTEST[3]])')));
test('repeated world points rejected',()=>assert.throws(()=>run('fitCalibration([WTEST[0],WTEST[0],WTEST[2],WTEST[3]],PTEST)')));
test('collinear world points rejected',()=>assert.throws(()=>run('fitCalibration([[0,0],[100,0],[200,0],[300,0]],PTEST)')));
test('collinear image points rejected',()=>assert.throws(()=>run('fitCalibration(WTEST,[[100,100],[300,100],[500,100],[700,100]])')));
test('excessive anisotropy rejected',()=>assert.throws(()=>run('fitCalibration(WTEST,WTEST.map(p=>transformPoint([10,0,100,0,.2,100],p)))')));
test('large inconsistent fourth point rejected by residual',()=>assert.throws(()=>run('fitCalibration(WTEST,[[100,100],[300,100],[300,300],[260,300]])'),/잔차/));
test('small click noise yields reported nonzero residual',()=>{run('var NP=PTEST.map(p=>p.slice());NP[3][0]+=4;var NF=fitCalibration(WTEST,NP)');assert.ok(run('NF.max')>0);assert.ok(run('NF.max')<32);});
test('non-four-point calibration rejected',()=>assert.throws(()=>run('fitCalibration(WTEST.slice(1),PTEST.slice(1))')));
test('letterbox click converted without stretching',()=>{close(run('screenToImage([500,250],{left:0,top:0,width:1000,height:500},[0,0,1280,1280])[0]'),640);close(run('screenToImage([500,250],{left:0,top:0,width:1000,height:500},[0,0,1280,1280])[1]'),640);assert.equal(run('screenToImage([100,250],{left:0,top:0,width:1000,height:500},[0,0,1280,1280])'),null);});
test('zoomed view click conversion',()=>close(run('screenToImage([250,250],{left:0,top:0,width:500,height:500},[320,320,640,640])[0]'),640));
test('invalid viewport safely rejected',()=>assert.equal(run('screenToImage([0,0],{left:0,top:0,width:0,height:500},[0,0,1280,1280])'),null));
test('route outside image is withheld rather than clamped',()=>{assert.equal(run('aerialRoute([[0,0],[10000,0]],MTEST)'),null);assert.equal(run('aerialRoute(WTEST,MTEST).length'),4);});
run("var KEY=calibrationKey(data);var UI_POINTS=data.stops.slice(0,4).map(s=>transformPoint([3,0,500,0,-3,700],s.position));var SAVED=JSON.stringify({version:1,key:KEY,points:UI_POINTS,confirmed:true,matrix:[99,99,99,99,99,99]});");
test('saved points are re-fit; stored coefficients not trusted',()=>{assert.ok(run('restoredCalibration(SAVED,KEY,data.stops)'));close(run('restoredCalibration(SAVED,KEY,data.stops).matrix[0]'),3);});
test('saved map mismatch invalidates calibration',()=>{run("var OTHER=calibrationKey({...data,map_name:'Town10HD'})");assert.notEqual(run('KEY'),run('OTHER'));assert.equal(run('restoredCalibration(SAVED,OTHER,data.stops)'),null);});
test('saved stop coordinate mismatch invalidates calibration',()=>{run('var CHANGED={...data,stops:data.stops.map(s=>({...s,position:s.position.slice()}))};CHANGED.stops[0].position[0]+=1;');assert.equal(run('restoredCalibration(SAVED,calibrationKey(CHANGED),CHANGED.stops)'),null);});
test('image identity mismatch invalidates saved calibration',()=>assert.equal(run('restoredCalibration(SAVED,KEY+"different-image",data.stops)'),null));
test('invalid/unconfirmed saved data rejected',()=>{assert.equal(run('restoredCalibration("invalid",KEY,data.stops)'),null);assert.equal(run('restoredCalibration(JSON.stringify({version:1,key:KEY,points:UI_POINTS,confirmed:false}),KEY,data.stops)'),null);});
test('wrong map has no calibration key',()=>assert.equal(run("calibrationKey({...data,map_name:'Town01'})"),null));
test('start disabled until image actually loads',()=>{assert.equal(get('calStart').disabled,true);get('map').querySelectorAll('image')[0].events.load();assert.equal(get('calStart').disabled,false);});
test('click four points then explicitly apply; no ETA or route approval changed',()=>{get('calStart').onclick();const map=get('map');map.getAttribute=k=>map.attrs[k];map.getBoundingClientRect=()=>({left:0,top:0,width:1280,height:1280});const pts=JSON.parse(run('JSON.stringify(UI_POINTS)'));pts.forEach(p=>map.events.click({clientX:p[0],clientY:p[1]}));assert.equal(get('calApply').disabled,false);assert.ok(run('calibration===null||calibration.preset===true'),'clicks alone must not replace the active (preset) calibration');assert.equal(run('data.eta'),null);get('calApply').onclick();assert.ok(run('calibration'));assert.equal(run('data.route.confirmed'),false);assert.equal(run('data.eta'),null);assert.equal(get('map').querySelectorAll('circle').length,9);});
test('browser storage saves points and re-fits them on reload',()=>{const memory=new Map();h.c.localStorage={getItem:k=>memory.get(k)||null,setItem:(k,v)=>memory.set(k,v),removeItem:k=>memory.delete(k)};get('calStart').onclick();JSON.parse(run('JSON.stringify(UI_POINTS)')).forEach(p=>get('map').events.click({clientX:p[0],clientY:p[1]}));get('calApply').onclick();assert.equal(memory.size,1);run('calibration=null;activeCalKey=null;syncCalibration()');assert.ok(run('calibration'));close(run('calibration.matrix[0]'),3);});
test('runtime map change clears overlays and matching map restores saved fit',()=>{run("data.map_name='Town10HD';drawMap()");assert.ok(run('calibration===null||calibration.preset===true'),'saved fit for another map must not carry over');assert.ok(run('!calibration||Math.abs(calibration.matrix[0]-3)>.1'));run('delete data.map_name;drawMap()');assert.ok(run('calibration'));});
test('map calibration leaves candidate route dashed and ETA approval unchanged',()=>{run('data.route.points=[[0,0],[10,0]];drawMap()');const routeEl=get('map').querySelectorAll('polyline')[0]||get('map').querySelectorAll('path')[0];assert.ok(routeEl);assert.match(routeEl.attrs.class,/candidate/);assert.equal(run('data.route.confirmed'),false);assert.equal(run('data.eta'),null);run('data.route.points=[];drawMap()');});
test('bus outside photo is hidden',()=>{run("data.status='connected';data.bus={x:10000,y:0,heading:0,speed_kmh:10};drawMap()");assert.equal(get('map').querySelectorAll('path').filter(e=>!e.attrs.class).length,0);assert.match(get('mapCaption').textContent,/범위 밖/);});
test('stale bus is never placed on aerial',()=>{run("data.status='stale';data.bus={x:0,y:0,heading:0,speed_kmh:10};drawMap()");assert.equal(get('map').querySelectorAll('path').filter(e=>!e.attrs.class).length,0);});
test('reset removes overlays',()=>{get('calReset').onclick();assert.equal(run('calibration'),null);assert.equal(get('map').querySelectorAll('circle').length,0);});
test('image failure hides image and overlays with explicit warning',()=>{const img=get('map').querySelectorAll('image')[0];img.events.error();assert.equal(run('imageState'),'error');assert.equal(get('map').querySelectorAll('circle').length,0);assert.match(get('mapCaption').textContent,/로드 실패/);});
test('explicit schematic fallback still works after image error',()=>{get('mapMode').onclick();assert.equal(run('mapMode'),'schematic');assert.equal(get('map').querySelectorAll('image').length,0);assert.match(get('mapMeta').textContent,/도식/);});
test('demo always stays schematic; no fake positions on Town10 photo',()=>{get('demo').onclick();assert.equal(run('data.status'),'demo');assert.equal(get('map').querySelectorAll('image').length,0);assert.match(get('mapCaption').textContent,/예시/);assert.equal(get('mapMode').disabled,true);});
test('preset calibration is the xodr-registered fit, not flipped',()=>{run('var PK=calibrationKey({...data,map_name:"Town10HD_Opt",stops:defaults});var PC=presetCalibration(PK,defaults)');assert.ok(run('PC.max')<3);assert.ok(run('PC.matrix[4]')>0,'CARLA +Y must point down the image');});
test('Town10 falls back to embedded xodr route when bridge has none',()=>{assert.equal(run("routeFor({status:'offline',stops:defaults,route:{points:[],source:'none'}}).source"),'xodr_lane_centerline_reference');assert.equal(run("routeFor({status:'offline',stops:defaults,route:{points:[]}}).points.length"),run('TOWN10_ROUTE.length'));assert.equal(run("routeFor({status:'offline',stops:defaults,route:{points:[]}}).confirmed"),false);});
test('real bridge route wins; wrong map or moved stops get no fallback',()=>{run("var BR={points:TOWN10_ROUTE.slice(0,30),source:'carla_global_route_planner_candidate',confirmed:false}");assert.equal(run("routeFor({status:'connected',stops:defaults,route:BR})===BR"),true);assert.equal(run("routeFor({status:'connected',map_name:'Town01',stops:defaults,route:{points:[]}}).points.length"),0);assert.equal(run("routeFor({status:'connected',stops:defaults.map((s,i)=>i?s:{...s,position:[0,0]}),route:{points:[]}}).points.length"),0);});
test('straight stop-to-stop mock lines are replaced by the road route',()=>{const n=run("routeFor({status:'connected',stops:defaults,route:{points:defaults.map(s=>s.position),source:'mock_example'}}).points.length");assert.ok(n>500);});
test('aerial route drawn through preset lands inside image',()=>{run('var PCX=presetCalibration(calibrationKey({...data,map_name:"Town10HD_Opt",stops:defaults}),defaults)');assert.equal(run('aerialRoute(TOWN10_ROUTE,PCX.matrix).length'),run('TOWN10_ROUTE.length'));});
test('schematic default view is the whole Town10 xodr extent, not route bounds',()=>{run("demo=false;data=disconnected('x');mapMode='schematic';zoom=1;drawMap()");const v=get('map').attrs.viewBox.split(' ').map(Number),e=JSON.parse(run('JSON.stringify(TOWN10_EXTENT)'));assert.ok(v[0]<=e[0]&&v[1]<=e[1]&&v[0]+v[2]>=e[2]&&v[1]+v[3]>=e[3]);assert.ok(v[2]<e[2]-e[0]+20&&v[3]<e[3]-e[1]+20);assert.equal(get('map').querySelectorAll('path').filter(e=>e.attrs.class==='road-area').length,1);});
test('reference route is displayed along road centre; ETA geometry stays lane-accurate',()=>{const d="({status:'connected',stops:defaults,route:{points:TOWN10_ROUTE,source:'configured_polyline',confirmed:false}})";assert.equal(run(`displayRoute(${d}).points===TOWN10_CENTER_ROUTE`),true);assert.equal(run(`routeFor(${d}).points===TOWN10_ROUTE`),true);});
test('non-reference bridge route is drawn as sent (not replaced by centre line)',()=>{assert.equal(run("displayRoute({status:'connected',stops:defaults,route:{points:TOWN10_ROUTE.slice(0,40),source:'carla_global_route_planner_candidate'}}).centered"),undefined);});
test('stop markers snap onto the lane-accurate route within 10 m only',()=>{run("var DR=displayRoute({status:'offline',stops:defaults,route:{points:[]}})");for(let i=0;i<9;i++){const q=JSON.parse(run(`JSON.stringify(snapToRoute(defaults[${i}].position,DR,10))`)),o=JSON.parse(run(`JSON.stringify(defaults[${i}].position)`));const d=Math.hypot(q[0]-o[0],q[1]-o[1]);assert.ok(d>=0&&d<2.5,String(d));}assert.deepEqual(JSON.parse(run('JSON.stringify(snapToRoute([0,-200],DR,10))')),[0,-200]);});
console.log(`Passed ${passed} aerial-map tests (not a visual browser test).`);
