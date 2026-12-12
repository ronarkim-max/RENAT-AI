// Actual Table intervention restricted to a newly generated repository trial.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { fresh, hash, observe, origin, save, table, trials, unchanged, value } from './response_table.mjs'

const { Session } = await table('src/host/session.ts')
const { lowerAct } = await table('src/core/act.ts')
const contexts = [null,[1.25,.19,220.73],[1.75,.22,222.18],[2.67,.10,221.51],[3.5,.08,223.24]]
for (let i=1;i<=12;i++) contexts.push([1.07+.211*i,.075+.013*((5*i)%12),220.41+.251*((7*i)%12)])
const spec = trials.sidechain
const db = x => 20*Math.log10(x)

function level(v) {
  let sq=0, peak=0
  for (const x of v) {
    assert.ok(Number.isFinite(x))
    sq += x*x
    peak = Math.max(peak,Math.abs(x))
  }
  return [db(Math.sqrt(sq/v.length)),peak]
}

function cost(measured,target) {
  const rms = measured[0]-target[0], peak = db(measured[1]/target[1])
  return { rms, peak, cost:Math.max(Math.abs(rms)/.5,Math.abs(peak)/.75) }
}

async function render(session) {
  const { nodes } = await session.render()
  for (const [key,n] of Object.entries(nodes)) {
    assert.ok(['ok','cached'].includes(n.status),key+' '+n.error)
  }
  const samples = {kick:nodes.kick.outputs.out, pad:nodes.duck.outputs.out, mix:nodes.spk.outputs.out_left}
  assert.deepEqual(samples.mix, nodes.spk.outputs.out_right)
  const digests = {}
  for (const [key,v] of Object.entries(samples)) {
    assert.ok(v instanceof Float64Array && v.length===192000)
    digests[key] = hash(v)
  }
  return {samples, digests, pad:level(samples.pad), mix:level(samples.mix)}
}

function command(token, commandId, ops) {
  return {commandId,expectedRevision:token.revision,expectedHash:token.hash,origin,label:commandId,ops}
}

function patch(session, token, label, ops) {
  unchanged(session,token,spec)
  const result = session.commit(command(token,label,ops))
  assert.ok(result.ok,JSON.stringify(result))
  assert.equal(result.head.revision,token.revision+1)
  return result.head
}

async function run(root,weights,index,arm) {
  assert.ok(['original','learned','simple'].includes(arm))
  assert.ok(Number.isInteger(index) && index>=0 && index<contexts.length)
  const fixture = fresh(root,'sidechain')
  const context = contexts[index]
  let session = fixture.session
  try {
    let token = fixture.token
    if (context) {
      const params = [['clk','freq'],['kenv','decay_s'],['p2','freq']]
      token = patch(session,token,'context',params.map(([node,param],i)=>({
        op:'setParam',node,param,value:context[i]})))
    }
    const base = structuredClone(session.store.current.content)
    const before = await render(session)
    const target = [before.pad[0]-2,before.pad[1]*10**(-1.2/20)]
    const first = await observe(session,token,spec,[0,1],[0,1])
    const more = await observe(session,token,spec,[.2,.8],[.2,.8])
    const input = {observations:first.data.concat(more.data),target}
    const start = performance.now()
    const candidates = JSON.parse(execFileSync(process.env.RENAT_PYTHON,
      ['-m','scripts.response_inverse',weights,arm],{cwd:fileURLToPath(new URL('../',import.meta.url)),
      encoding:'utf8',input:JSON.stringify(input),windowsHide:true,shell:false,timeout:30000}))
    const inferMs = performance.now()-start
    const firsts = Object.values(candidates)
    const grid = await observe(session,token,spec,firsts.map(c=>c.uv[0]),firsts.map(c=>c.uv[1]))
    for (const [i,c] of firsts.entries()) {
      const match = grid.data[i*firsts.length+i]
      assert.deepEqual(match.uv,c.uv)
      c.actual = cost(match.measured,target)
    }
    const checked = grid.data.map(r=>({...r,...cost(r.measured,target)}))
    const initial = checked.reduce((a,b)=>b.cost < a.cost ? b : a)
    let choice = initial
    let recovery = null
    if (arm !== 'original' && initial.cost>1) {
      const known = input.observations.map(r=>({...r,...cost(r.measured,target)}))
      choice = known.reduce((a,b)=>b.cost < a.cost ? b : a, initial)
      if(choice.cost>1) {
        const t0 = performance.now()
        const correction = JSON.parse(execFileSync(process.env.RENAT_PYTHON,
          ['-m','scripts.response_refine'],{cwd:fileURLToPath(new URL('../',import.meta.url)),
            encoding:'utf8',input:JSON.stringify({observations:[...known,...checked],target}),
            windowsHide:true,shell:false,timeout:30000}))
        const infer_ms = performance.now()-t0
        const newGrid = await observe(session,token,spec,correction.grid[0],correction.grid[1])
        const data = newGrid.data.map(r=>({...r,...cost(r.measured,target)}))
        recovery = {correction,data,infer_ms,observation_ms:newGrid.ms}
        choice = data.reduce((a,b)=>b.cost < a.cost ? b : a,choice)
      }
    }
    const result = {context,index,arm,initial,recovery,origin,token,base:fixture.base,original:before.pad,
      target,candidates,checked,choice,seen:input.observations,
      observation_ms:first.ms+more.ms,confirmation_ms:grid.ms,infer_ms:inferMs,
      before:before.digests,pre_peak:before.mix[1],applied_in_trial:false}
    const emit=(name,obj)=>writeFileSync(resolve(root,name),obj,{flag:'wx'})
    for(const [k,v] of Object.entries(before.samples)) emit('before-'+k+'.f64le',v)
    if (choice.cost > 1) {
      unchanged(session,token,spec)
      assert.deepEqual(session.store.current.content,base)
      save(resolve(root,'edit.json'),result)
      return result
    }
    const axes = [spec.x,spec.y]
    const changes = axes.map((a,i)=>({op:'setParam',node:a.node,param:a.param,value:value(a,choice.uv[i])}))
    const text = changes.map(c=>c.node+'.'+c.param+' = '+c.value).join('\n')
    const act = lowerAct(base,session.store.registry,text)
    assert.ok(act.ok,JSON.stringify(act.errors))
    assert.deepEqual(act.ops,changes)
    const expected = structuredClone(base)
    for (const c of changes) expected.nodes[c.node].params[c.param] = c.value
    const end = patch(session,token,'alternative',act.ops)
    assert.deepEqual(session.store.current.content,expected)
    const after = await render(session)
    assert.equal(after.digests.kick,before.digests.kick)
    assert.notEqual(after.digests.pad,before.digests.pad)
    assert.ok(after.mix[1]<1)
    const achieved = cost(after.pad,target)
    assert.ok(achieved.cost<=1 && Math.abs(achieved.cost-choice.cost)<1e-8)
    // Replay the old intent using the stale token. Test only inside this fixture.
    const rejected = session.commit(command(token,'old-response',changes))
    assert.ok(!rejected.ok && rejected.code==='conflict-pending' &&
      rejected.reason?.code==='stale' && rejected.pending,JSON.stringify(rejected))
    assert.equal(session.store.current.head.hash,end.hash)
    assert.ok(session.undo(origin).ok)
    assert.equal(session.store.current.head.hash,token.hash)
    assert.deepEqual((await render(session)).digests,before.digests)
    assert.ok(session.redo(origin).ok)
    assert.equal(session.store.current.head.hash,end.hash)
    assert.deepEqual((await render(session)).digests,after.digests)
    session.close()
    session = Session.open(fixture.target)
    assert.equal(session.store.current.head.hash,end.hash)
    assert.deepEqual(session.store.current.content,expected)
    assert.deepEqual((await render(session)).digests,after.digests)
    for(const [k,v] of Object.entries(after.samples)) emit('after-'+k+'.f64le',v)
    emit('proposal.act',text+'\n')
    Object.assign(result,{after:after.digests,achieved,actual:after.pad,post_peak:after.mix[1],
      edits:changes,end,undo:true,redo:true,reopen:true,stale:rejected.reason.code,pending:rejected.code,applied_in_trial:true})
    save(resolve(root,'edit.json'),result)
    return result
  } finally { session.close() }
}

const [root,weights,index,arm="original"] = process.argv.slice(2)
const r = await run(resolve(root),resolve(weights),Number(index),arm)
console.log(JSON.stringify({index,arm, start:r.initial.cost, extra:!!r.recovery, choice:r.choice.cost, ok:r.applied_in_trial,stale:r.stale}))
