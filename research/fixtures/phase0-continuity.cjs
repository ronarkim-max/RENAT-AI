'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const version={schema:1,renderer:'triangle-int-v1'};
const manifest={id:'ri-phase0-fixture',source:'synthetic:triangle-int-v1',rights:'synthetic; no imported material',version:1,trainingEligible:false};
const initial=()=>({version:{...version},manifest:{...manifest},events:[],state:{gain:0,offset:0}});
const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const exact=(x,keys)=>!!x&&typeof x==='object'&&!Array.isArray(x)&&eq(Object.keys(x).sort(),keys.split(',').sort());
function apply(w,p,a){
 if(!['A','B'].includes(p)||!exact(a,'id,target,value')||typeof a.id!=='string'||!/^op-[0-9]{1,4}$/.test(a.id))throw Error('schema');
 const limits=a.target==='gain'?[0,8]:a.target==='offset'?[-4,4]:null;
 if(!limits||!Number.isInteger(a.value)||a.value<limits[0]||a.value>limits[1])throw Error('bounds');
 const old=w.events.find(e=>e.action.id===a.id);
 if(old){if(!eq(old.action,a))throw Error('collision');return w;}
 if(w.events.length>=64)throw Error('limit');
 return {...w,events:[...w.events,{seq:w.events.length+1,producer:p,action:{...a}}],state:{...w.state,[a.target]:a.value}};
}
function route(w,p,a){
 if(p==='A'&&exact(a,'id,target,value'))return apply(w,p,{id:a.id,target:a.target,value:a.value});
 if(p==='B'&&Array.isArray(a)&&a.length===3)return apply(w,p,{id:a[2],target:a[0],value:a[1]});
 throw Error('adapter');
}
function restore(s){
 if(typeof s!=='string'||s.length>16384)throw Error('size');
 const c=JSON.parse(s);let w=initial();
 if(!exact(c,'version,manifest,events,state')||!eq(c.version,w.version)||!eq(c.manifest,w.manifest)||!Array.isArray(c.events)||c.events.length>64)throw Error('metadata');
 c.events.forEach((e,i)=>{if(!exact(e,'seq,producer,action')||e.seq!==i+1)throw Error('sequence');
 const next=apply(w,e.producer,e.action);if(next===w)throw Error('duplicate');w=next;});
 if(!eq(c.state,w.state))throw Error('state');return w;
}
const render=w=>Array.from({length:12},(_,i)=>w.state.gain*(3-Math.abs(3-i%6))+w.state.offset);
const tests=[];const check=(n,fn)=>{fn();tests.push(n)};
const src=initial(),original=JSON.stringify(src);
const a={id:'op-1',target:'gain',value:5}, b=['offset',-2,'op-2'];
const checkpoint=route(src,'A',a);
const diskPath=process.argv[2];
if(diskPath)fs.writeFileSync(diskPath,JSON.stringify(checkpoint),{flag:'wx'});
const restored=restore(diskPath?fs.readFileSync(diskPath,'utf8'):JSON.stringify(checkpoint));
const result=route(restored,'B',b);
const alt=route(route(src,'B',['gain',5,'op-1']),'A',{id:'op-2',target:'offset',value:-2});
const change=f=>{const c=JSON.parse(JSON.stringify(result));f(c);return restore(JSON.stringify(c));};
check('cross-adapter waveform and state',()=>{assert.deepEqual(result.state,alt.state);assert.deepEqual(render(result),render(alt));assert.deepEqual(render(result),[-2,3,8,13,8,3,-2,3,8,13,8,3]);});
check('serialized replay',()=>assert.deepEqual(restore(JSON.stringify(result)),result));
check('original immutable',()=>{assert.equal(JSON.stringify(src),original);assert.equal(checkpoint.state.offset,0);});
check('idempotent repeat',()=>assert.equal(route(result,'B',['gain',5,'op-1']),result));
check('ID collision',()=>assert.throws(()=>route(result,'B',['gain',6,'op-1']),/collision/));
check('invalid target',()=>assert.throws(()=>route(result,'B',['bogus',1,'op-3']),/bounds/));
check('out of range',()=>assert.throws(()=>route(result,'B',['gain',9,'op-3']),/bounds/));
check('adapter schema drift',()=>assert.throws(()=>route(result,'A',{...a,extra:true}),/adapter/));
check('invalid state',()=>assert.throws(()=>change(c=>c.state.gain++),/state/));
check('version mismatch',()=>assert.throws(()=>change(c=>c.version.renderer='other'),/metadata/));
check('rights and purpose mismatch',()=>assert.throws(()=>change(c=>c.manifest.trainingEligible=true),/metadata/));
check('sequence mismatch',()=>assert.throws(()=>change(c=>c.events[0].seq=2),/sequence/));
let full=initial();for(let i=1;i<=64;i++)full=route(full,'A',{id:'op-'+i,target:'gain',value:5});
check('max history can replay',()=>assert.deepEqual(restore(JSON.stringify(full)),full));
check('event capacity fixed',()=>assert.throws(()=>route(full,'B',['gain',5,'op-65']),/limit/));
check('oversized checkpoint before parse',()=>assert.throws(()=>restore(' '.repeat(16385)),/size/));
console.log(JSON.stringify({passed:tests.length,tests,output:render(result),diskBackedCheckpoint:!!diskPath,modelCalls:0,manifest}));
