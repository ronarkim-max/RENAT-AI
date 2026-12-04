import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
const root = fs.realpathSync(path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'));
const roles = new Map([
  ['knowledge/second-brain.md',['second_brain','observation']],
  ['knowledge/llm-wiki.md',['llm_wiki','evidence_linked_summary']],
  ['knowledge/ai-dreaming.md',['ai_dreaming','unverified_review_candidate']],
  ['knowledge/third-brain.md',['third_brain','unverified_hypothesis']]
]);
const MAX = 4096;
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
function file(rel) {
  const resolved = fs.realpathSync(path.join(root,rel));
  if(path.relative(root,resolved).split(path.sep).join('/') !== rel) throw new Error('unexpected path');
  if(!fs.statSync(resolved).isFile()) throw new Error('not a regular file');
  const fd = fs.openSync(resolved,'r');
  try {
    const buf = Buffer.alloc(MAX+1);
    let n = 0;
    while(n < buf.length) {
      const got=fs.readSync(fd,buf,n,buf.length-n,n);
      if(!got) break;
      n+=got;
    }
    return buf.subarray(0,n);
  } finally { fs.closeSync(fd); }
}
function pack(read, pins) {
  if(!pins || Object.keys(pins).length !== roles.size || [...roles.keys()].some(k => !Object.hasOwn(pins,k))) throw new Error('bad manifest');
  return {schema:'renat-ai.knowledge.v0',source_mode:'local_read_only',model_calls:0,allows_actions:false,training_eligible:false,
    parts:[...roles].map(([source,[layer,status]])=>{
      const bytes=read(source);
      if(!Buffer.isBuffer(bytes)||!bytes.length||bytes.length>MAX) throw new Error('source size');
      const digest=sha(bytes);
      if(digest!==pins[source]) throw new Error('source changed: '+source);
      return {source,sha256:digest,layer,status,trust:'data_only',training_eligible:false,content:new TextDecoder('utf-8',{fatal:true}).decode(bytes)};
    })};
}
const manifest = JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(file('knowledge/manifest.json')));
const data = pack(file,manifest);
if(process.argv.length === 2) console.log(JSON.stringify(data));
else if(process.argv.length === 3 && process.argv[2] === '--verify') {
  const b=Buffer.from('example text only');
  const pins=Object.fromEntries([...roles.keys()].map(k=>[k,sha(b)]));
  const fixtures=()=>Buffer.from(b);
  const checks=[
    ()=>assert.equal(data.parts.length,4),
    ()=>assert.deepEqual(data,pack(file,manifest)),
    ()=>assert.equal(data.model_calls,0),
    ()=>assert.ok(!data.allows_actions && !data.training_eligible),
    ()=>assert.ok(data.parts.every(p=>p.trust==='data_only' && !p.training_eligible)),
    ()=>assert.deepEqual(data.parts.slice(2).map(x=>x.status),['unverified_review_candidate','unverified_hypothesis']),
    ()=>assert.equal(pack(fixtures,pins).parts[0].content,b.toString()),
    ()=>assert.throws(()=>pack(()=>Buffer.from('modified'),pins),/source changed/),
    ()=>assert.throws(()=>pack(()=>{throw Error('missing')},pins),/missing/),
    ()=>assert.throws(()=>pack(()=>Buffer.alloc(MAX+1),pins),/source size/),
    ()=>assert.throws(()=>pack(fixtures,{...pins,'../unsafe.md':sha(b)}),/bad manifest/)
  ];
  for(const c of checks)c();
  console.log(JSON.stringify({checks_passed:checks.length,notes:data.parts.length,model_calls:0}));
} else throw new Error('use no parameters or --verify');
