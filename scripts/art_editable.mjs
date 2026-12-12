// Round-trip a standalone Act alternative through an empty, disposable Table work.
import assert from 'node:assert/strict'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { apply, camera, scores } from './art_take.mjs'
import { table, hash, save } from './response_table.mjs'
const { Session } = await table('src/host/session.ts')
const { referenceView } = await table('src/host/reference-view.ts')
const [name,trial,root] = process.argv.slice(2)
assert.ok(scores.includes(name))
const src = readFileSync(new URL('../research/genesis/pc-av-2026-12-12/works/'+name+'.act',
  import.meta.url),'utf8')
const evidence = JSON.parse(readFileSync(resolve(trial,'take.json'),'utf8'))
assert.equal(evidence.source,hash(src))
const body = readFileSync(resolve(trial,'readback.act'),'utf8')
const header = src.split(/\r?\n/).slice(0,2)
assert.ok(header[0].startsWith('title ') && header[1].startsWith('clock '))
const file = [...header,body.trimEnd(),''].join('\n')
mkdirSync(root)
process.env.RENAT_TABLE_LIBRARY = resolve(root,'library')
const path=resolve(root,'clean')
const session=Session.create(path,name+'-copy')
try {
  const {head}=await apply(session,session.store.current.head,file,'copy')
  const view=await referenceView(session,'show',head)
  const {left,right}=view.stereo()
  assert.equal(hash(left),evidence.digests.left)
  assert.equal(hash(right),evidence.digests.right)
  const r=await session.render()
  assert.equal(hash(r.nodes.lead.outputs.out),evidence.digests.lead)
  for (const [t,key] of evidence.frames.keys) assert.equal(hash((await view.frame(t,camera)).rgba),key)
  const result={arm:evidence.arm,sha256:hash(file),title:session.store.current.content.title,
    seconds:view.stamp.duration,channels:2,rate:view.stamp.audioRate,frame_checks:evidence.frames.keys.length,
    matched:['lead','left','right'],origin:head.hash}
  save(resolve(root,'editable.json'),result)
  writeFileSync(resolve(root,'piece.act'),file,{flag:'wx'})
  console.log(name,evidence.arm,result.sha256.slice(0,10),result.seconds,result.frame_checks)
} finally {session.close()}
