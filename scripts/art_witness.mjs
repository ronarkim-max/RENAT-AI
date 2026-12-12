// Verify interstitial timestamps independently of the high resolution stream.
// The original coarse observation already covers even frames.
import assert from 'node:assert/strict'
import { closeSync, openSync, readFileSync, writeSync } from 'node:fs'
import { resolve } from 'node:path'
import { createHash } from 'node:crypto'
import { camera, fresh, touchesBorder } from './art_take.mjs'
import { hash, save, table } from './response_table.mjs'

const { referenceView } = await table('src/host/reference-view.ts')
const [name, root, request, original] = process.argv.slice(2)
const start = performance.now()
const read = path => JSON.parse(readFileSync(path, 'utf8'))
const req = read(request)
const meta = read(resolve(original, 'take.json'))
const {session, head, score} = await fresh(name, resolve(root))
try {
  assert.equal(meta.source, hash(score))
  assert.equal(meta.arm, 'A')
  assert.deepEqual(meta.token, head)
  assert.equal(head.hash, req.hash)
  assert.equal(head.revision, req.revision)
  const view = await referenceView(session, 'show', head)
  assert.deepEqual(view.stamp, meta.stamp)
  assert.deepEqual(meta.frames.camera, camera)
  const times = req.times
  assert.equal(times.length, 64)
  assert.ok(times.every((t,i) => Number.isFinite(t) && t>=0 && t<view.stamp.duration &&
    t*16 % 16 === i % 16 && (!i || (i%16===0?t>times[i-1]:t===times[i-1]+1/16))))
  const fd = openSync(resolve(root, 'odd.rgba'), 'wx'), digest = createHash('sha256')
  const elapsed = performance.now()
  const edges=[]
  try {
    for (let i=1; i<times.length; i+=2) {
      const frame = await view.frame(times[i],camera)
      if (touchesBorder(frame)) edges.push(times[i])
      assert.ok(frame.rgba.some(x=>x!==0))
      digest.update(frame.rgba)
      assert.equal(writeSync(fd,frame.rgba),frame.rgba.byteLength)
    }
  } finally { closeSync(fd) }
  const record = {stamp:view.stamp, camera, times:times.filter((_,i)=>i%2===1),
    edges, frames:32, hash:digest.digest('hex'), render_s:(performance.now()-elapsed)/1000,
    wall_s:(performance.now()-start)/1000, node_rss_kib:process.resourceUsage().maxRSS}
  save(resolve(root, 'odd.json'),record)
  console.log(name,record.render_s,record.wall_s)
} finally { session.close() }
