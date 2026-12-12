// Read-only response measurements on fresh, disposable repository trials.
// Never accepts an existing work, a user-specified trial path or a service URL.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

export const origin = 'ai:dev-external(codex)'
const dir = process.env.RENAT_TABLE_DIR
if (!dir) throw new Error('RENAT_TABLE_DIR must point to a local Table checkout')
export const table = file => import(pathToFileURL(resolve(dir, file)).href)
const { Session } = await table('src/host/session.ts')
export const hash = data => createHash('sha256').update(data).digest('hex')
export const save = (path, obj) => writeFileSync(path, JSON.stringify(obj, null, 2)+'\n', { flag: 'wx' })

// Ranges are bounded before observation. Learners see only normalized coordinates.
const a = (name, low, high, log=false) => ({ ...Object.fromEntries(
  name.split('.').map((x,i)=>[i?'param':'node',x])), low, high, log })
const make = (family, x, y, out='spk.out_left') => {
  const [node, port] = out.split('.')
  return { family, x, y, output: {node,port} }
}
export const trials = {
  'act-groove': make('beat', a('bLp.freq',180,2800,true), a('bLp.q',.5,3)),
  'pulse-piece': make('beat', a('mix.g2',.1,1.5), a('soft.drive',.4,3)),
  'tempo-piece': make('beat', a('hNoise.amp',.04,.45), a('bOsc.amp',.05,.5)),
  'hit-colour': make('beat', a('clk.freq',.6,4.5), a('env.decay_s',.04,.55,true)),
  'sidechain': make('duck', a('gain.out_max',.05,1), a('sm.time_s',.03,.55,true),'duck.out'),
  'fm-feedback': make('feedback', a('fb.b',.005,.29), a('osc.freq',90,770,true)),
  'fly-by': make('space', a('at.y',1.2,12,true), a('at.absorb',0,.9)),
  'pluck-piece': make('string', a('plp.freq',600,5300,true), a('pg.b',.84,.995)),
  'sculpture': make('form', a('form.radius',.45,1.6), a('form.turns',.5,5.5),'form.mesh'),
  'visual-arc': make('form', a('form.tube',.035,.25), a('form.height',.4,3),'form.mesh'),
  'falling-drum': make('impact', a('show.bounce',.1,.95), a('show.damping',.03,3,true))
}
export const pool = [0,.2,.4,.6,.8,1]
const testX = [.09,.37,.59,.91], testY = [.14,.31,.64,.83]

export function value(axis, t) {
  assert.ok(Number.isFinite(t) && t >= 0 && t <= 1)
  return t === 1 ? axis.high : axis.log ? axis.low*(axis.high/axis.low)**t : axis.low+(axis.high-axis.low)*t
}

export function fresh(root, name) {
  assert.ok(Object.hasOwn(trials, name))
  mkdirSync(root)
  const target = resolve(root, 'fixture')
  const script = resolve(dir,'scripts/trials',name+'.ts')
  const env = {...process.env, RENAT_TABLE_LIBRARY: resolve(root, 'library')}
  const log = execFileSync(process.execPath, ['--max-old-space-size=384',script,target],
    {cwd:root, env, timeout:180000, maxBuffer:2**20, windowsHide:true, shell:false})
  writeFileSync(resolve(root,'fixture.log'),log,{flag:'wx'})
  process.env.RENAT_TABLE_LIBRARY = env.RENAT_TABLE_LIBRARY
  const session = Session.open(target)
  const { head,content } = session.store.current
  return { session, target, token: { revision:head.revision, hash:head.hash },
    base: { script:hash(readFileSync(script)), graph:hash(JSON.stringify(content)),
      duration:content.clock.duration_s, nodes:Object.keys(content.nodes).length,
      store:session.store.constructor.name } }
}

export function unchanged(session, token, spec) {
  const {head,content} = session.store.current
  if (head.hash !== token.hash || head.revision !== token.revision) throw new Error('stale observation')
  for (const axis of [spec.x,spec.y]) {
    const n = content.nodes[axis.node]
    if (!n || n.protected.includes(axis.param)) throw new Error('missing or protected control')
  }
}

export function physical(c) {
  if (c.error) throw new Error(c.error)
  if (c.mesh) return [c.mesh.size[0],c.mesh.size[2],c.mesh.area]
  if (!c.features) throw new Error('missing signal')
  return [Math.max(-100,c.features.rms_db ?? -100),c.features.peak,Math.log1p(c.features.crossings_hz)]
}

export async function observe(session, token, spec, x, y) {
  unchanged(session,token,spec)
  const start = performance.now()
  const grid = await session.sweep({
    node:spec.x.node, param:spec.x.param, values:x.map(t=>value(spec.x,t)),
    node2:spec.y.node, param2:spec.y.param, values2:y.map(t=>value(spec.y,t)),
    output:spec.output
  }, origin)
  const ms = performance.now()-start
  unchanged(session,token,spec)
  if (!grid.ok) throw new Error(grid.code+' '+grid.message)
  const sw = grid.sweep
  assert.equal(sw.base_hash,token.hash)
  assert.equal(sw.base_revision,token.revision)
  assert.equal(sw.candidates.length,x.length*y.length)
  const data = sw.candidates.map((c,i)=>{
    const uv = [x[Math.floor(i/y.length)],y[i%y.length]]
    assert.equal(c.value, value(spec.x,uv[0]))
    assert.equal(c.value2,value(spec.y,uv[1]))
    const measured = physical(c)
    assert.ok(measured.every(Number.isFinite))
    return { uv, measured }
  })
  return {ms, data}
}

async function run(root,name) {
  const spec = trials[name]
  const {session,token,target,base} = fresh(root,name)
  try {
    const before = hash(readFileSync(resolve(target,'journal.jsonl')))
    const support = await observe(session,token,spec,pool,pool)
    save(resolve(root,'pool.json'),{name,spec,token,base,...support})
    const check = await observe(session,token,spec,testX,testY)
    assert.equal(hash(readFileSync(resolve(target,'journal.jsonl'))),before)
    assert.equal(hash(JSON.stringify(session.store.current.content)),base.graph)
    save(resolve(root,'check.json'),{name,graph:base.graph,revision:token,...check,
      journal:before, maxRSSKiB:process.resourceUsage().maxRSS})
    console.log(JSON.stringify({name, graph:base.graph.slice(0,8), n:support.data.length+check.data.length,
      ms:Math.round(support.ms+check.ms), maxRSSKiB:process.resourceUsage().maxRSS}))
  } finally { session.close() }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [root, name] = process.argv.slice(2)
  await run(resolve(root),name)
}
