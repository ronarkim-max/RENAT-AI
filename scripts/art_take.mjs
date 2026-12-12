// Offline development studies. Accept only the three bundled scores, never an existing work.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { closeSync, mkdirSync, openSync, readFileSync, writeFileSync, writeSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { table, origin, hash, save } from './response_table.mjs'

const { Session } = await table('src/host/session.ts')
const { lowerAct, renderAct } = await table('src/core/act.ts')
const { measure } = await table('src/core/loudness.ts')
const { referenceView } = await table('src/host/reference-view.ts')
export const scores = ['i-copper', 'ii-breath', 'iii-passage']
export const camera = {width:160,height:100,yaw:0.6,pitch:0.36}
const fps = 8
const elapsed = start => +((performance.now()-start)/1000).toFixed(5)
const read = path => JSON.parse(readFileSync(path,'utf8'))
const write = (path, data) => writeFileSync(path,data,{flag:'wx'})

function action(token, name, ops) {
  return { commandId:name, origin, expectedRevision:token.revision, expectedHash:token.hash, label:name, ops }
}

export async function apply(session, token, text, name) {
  const { content,head } = session.store.current
  assert.equal(head.revision,token.revision)
  assert.equal(head.hash,token.hash)
  const lowered = lowerAct(content,session.store.registry,text)
  assert.ok(lowered.ok,JSON.stringify(lowered.errors))
  const broken = await session.badShapes(lowered.ops)
  assert.deepEqual(broken,[])
  const done = session.commit(action(token,name,lowered.ops))
  assert.ok(done.ok,JSON.stringify(done).slice(0,600))
  assert.equal(done.head.revision,token.revision+1)
  return { head:done.head, ops:lowered.ops }
}

export async function fresh(name, root) {
  assert.ok(scores.includes(name))
  const score = readFileSync(new URL('../research/genesis/pc-av-2026-12-12/works/'+name+'.act',
    import.meta.url),'utf8')
  mkdirSync(root)
  process.env.RENAT_TABLE_LIBRARY = resolve(root,'library')
  const path = resolve(root,'work')
  const session = Session.create(path,name)
  try {
    const {head} = await apply(session,session.store.current.head,score,'design')
    return {session,path,score,head}
  } catch (e) { session.close(); throw e }
}

async function sound(session,head) {
  const view = await referenceView(session,'show',head)
  const {left,right,stamp} = view.stereo()
  const {nodes} = await session.render()
  const lead = nodes.lead.outputs.out
  assert.ok(lead instanceof Float64Array && lead.length === stamp.samples && lead.every(Number.isFinite))
  const digests = { lead:hash(lead),left:hash(left),right:hash(right) }
  assert.notEqual(digests.left,digests.right)
  return {view,left,right,digests,stamp}
}

function saveSamples(root,{left,right}) {
  const mix = new Float32Array(2*left.length)
  for (let i=0;i<left.length;i++) {
    mix[2*i] = left[i]
    mix[2*i+1] = right[i]
  }
  write(resolve(root,'audio.f32le'),mix)
  return hash(mix)
}

export function touchesBorder({width:w,height:h,rgba}) {
  const on = (x,y)=>rgba[4*(y*w+x)+3] !== 0
  for(let x=0;x<w;x++) if (on(x,0)||on(x,h-1)) return true
  for(let y=0;y<h;y++) if (on(0,y)||on(w-1,y)) return true
  return false
}

async function pictures(path,view,times,options) {
  const fd = openSync(path,'wx'), digest = createHash('sha256')
  const start = performance.now()
  const edges = [], blank = [], keys = []
  try {
    for (const t of times) {
      const frame = await view.frame(t,options)
      const rgba = frame.rgba
      if (touchesBorder(frame)) edges.push(t)
      if (!rgba.some(x=>x!==0)) blank.push(t)
      digest.update(rgba)
      assert.equal(writeSync(fd,rgba),rgba.byteLength)
      if (keys.length === 0 || t === times.at(-1)) keys.push([t,hash(rgba)])
    }
  } finally { closeSync(fd) }
  return {camera:options,frames:times.length,edges,blank,hash:digest.digest('hex'),keys,seconds:elapsed(start)}
}

export async function detail(view, root, times) {
  assert.ok(times.length>0 && times.length<=72)
  assert.ok(times.every((t,i)=>Number.isFinite(t)&&t>=0&&t<view.stamp.duration&&(!i||t>times[i-1])))
  const r = await pictures(resolve(root,'detail.rgba'),view,times,{...camera,width:384,height:240})
  save(resolve(root,'detail.json'),{stamp:view.stamp,times,...r})
  return r
}

function guard(base,after,ops) {
  const editable = new Set(['marks.values','l.g3','r.g3','breath.time_s','breath.fall_s','spk.gain'])
  assert.deepEqual(after.clock,base.clock)
  for (const [id,n] of Object.entries(base.nodes)) {
    const a = structuredClone(after.nodes[id])
    for(const p of Object.keys(a.params)) if (editable.has(id+'.'+p)) {
      assert.ok(!n.protected.includes(p))
      if (p in n.params) a.params[p] = n.params[p]
      else delete a.params[p]
    }
    assert.deepEqual(a,n)
  }
  for (const e of Object.values(base.edges)) {
    if (e.from.node === 'breath' && (e.to.node === 'ink'||e.to.node === 'show')) continue
    assert.deepEqual(after.edges[e.id],e)
  }
  for (const op of ops) {
    if (op.op==='setParam') assert.ok(editable.has(op.node+'.'+op.param))
    else assert.ok(['pinModule','addNode','connect','disconnect'].includes(op.op),op.op)
  }
}

// The critic can provide numbers only. Lower each typed edit through the same
// Act path as the score. No arbitrary generated code or file paths.
export function patchText(plan, cut=false) {
  const num = (x,lo,hi) => {
    assert.ok(Number.isFinite(x) && x>=lo && x<=hi)
    return String(+x.toFixed(6))
  }
  assert.ok(['B','C','D','E'].includes(plan.arm))
  if (plan.arm === 'B') {
    return ['l.g3 = '+num(plan.left,0.15,1.2), 'r.g3 = '+num(plan.right,0.15,1.2),
      'spk.gain = '+num(plan.gain,0.12,1.25)].join('\n')
  }
  assert.equal(plan.levels.length,24)
  const changes = ['marks.values = "'+plan.levels.map(x=>num(x,0,0.85)).join(' ')+'"',
    'breath.time_s = '+num(plan.rise,0.08,0.65),'breath.fall_s = '+num(plan.fall,0.09,0.8)]
  if (plan.arm === 'D') {
    // Release the recent pressure when a stroke recedes. The visual control
    // heard here is the view's resolved signal, including direct edits.
    changes.push(
      'del breath.out -> show.s1', 'del breath.out -> ink.in',
      'listen = to_control(mode=rms)', 'lead -> listen',
      'hot = slew(time_s=0.022, fall_s=0.046)',
      'residue = slew(time_s=0.068,fall_s='+num(plan.memory,0.2,1.6)+')',
      'listen -> hot, residue',
      'release = math(op=sub)', 'residue -> release.a', 'hot -> release.b',
      'trace = map_range(in_min=0,in_max='+num(plan.extent,0.002,0.6)+',out_min=0,out_max='+num(plan.depth,0.04,0.37)+',curve=0.78)',
      'release -> trace', 'pressure = mix()', 'breath -> pressure.in1',
      'pressure -> show.s1', 'show.s1_now -> ink'
    )
    if (!cut) changes.push('trace -> pressure.in2')
  }
  return changes.join('\n')
}

export async function take(name,root,plan,cut=false) {
  const wall = performance.now(), cpu = process.cpuUsage()
  const fixture = await fresh(name,root)
  let {session,head} = fixture
  const token = head
  try {
    const arm = plan ? (cut?'cut':plan.arm) : 'A'
    const base = session.store.current.content
    const meta = {arm,origin,source:hash(fixture.score),token,setup_s:elapsed(wall),fps}
    if (plan) {
      assert.equal(plan.base.hash,token.hash)
      assert.equal(plan.base.revision,token.revision)
      assert.ok(!cut || arm==='cut' && plan.arm==='D')
      const edit = patchText(plan,cut)
      const update = await apply(session,token,edit,'alternative')
      guard(base,session.store.current.content,update.ops)
      write(resolve(root,'change.act'),edit+'\n')
      meta.ops = update.ops
      head = update.head
    }
    const state = session.store.current.content
    write(resolve(root,'readback.act'),renderAct(state,session.store.registry)+'\n')
    const start = performance.now()
    const result = await sound(session,head)
    meta.render_s = elapsed(start)
    if(plan) assert.equal(result.digests.lead,plan.lead)
    const level = performance.now()
    const quality = measure(result.left,result.right,result.stamp.audioRate)
    assert.ok(quality.integrated_lufs!==null && quality.true_peak_dbtp!==null)
    const acoustic = {quality,measure_s:elapsed(level),pcm:saveSamples(root,result),
      stamp:result.stamp,digests:result.digests,nodes:Object.keys(state.nodes).length}
    const times = Array.from({length:result.stamp.duration*fps},(_,i)=>i/fps)
    const frames = await pictures(resolve(root,'coarse.rgba'),result.view,times,camera)
    assert.deepEqual(session.store.current.head,head)
    const verify = performance.now()
    if(plan) {
      const rejected = session.commit(action(token,'old',meta.ops))
      assert.ok(!rejected.ok && rejected.code==='conflict-pending' && rejected.reason?.code==='stale')
      assert.equal(session.store.current.head.hash,head.hash)
      assert.ok(session.undo(origin).ok)
      assert.equal(session.store.current.head.hash,token.hash)
      assert.deepEqual(session.store.current.content,base)
      const original = await sound(session,session.store.current.head)
      assert.deepEqual(original.digests,plan.original)
      assert.ok(session.redo(origin).ok)
      assert.equal(session.store.current.head.hash,head.hash)
      assert.deepEqual(session.store.current.content,state)
      assert.deepEqual((await sound(session,session.store.current.head)).digests,result.digests)
      meta.undo = meta.redo = meta.stale = true
    }
    session.close()
    session = Session.open(fixture.path)
    assert.equal(session.store.current.head.hash,head.hash)
    assert.deepEqual(session.store.current.content,state)
    const replay = await sound(session,session.store.current.head)
    assert.deepEqual(replay.digests,result.digests)
    for (const [t,expected] of frames.keys) {
      assert.equal(hash((await replay.view.frame(t,camera)).rgba),expected)
    }
    const usage = process.cpuUsage(cpu)
    const record = {...meta,...acoustic,frames,reopen:true,verify_s:elapsed(verify),wall_s:elapsed(wall),
      cpu_s:(usage.user+usage.system)/1e6,maxRSSKiB:process.resourceUsage().maxRSS}
    save(resolve(root,'take.json'),record)
    console.log(JSON.stringify({name,arm,base:token.hash.slice(0,8),lufs:quality.integrated_lufs,
      peak:quality.true_peak_dbtp,edges:frames.edges.length,blank:frames.blank.length,
      seconds:record.wall_s,rss:record.maxRSSKiB}))
  } finally { session.close() }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [name,root,proposal,flag] = process.argv.slice(2)
  await take(name,resolve(root),proposal ? read(proposal) : null,flag==='cut')
}
