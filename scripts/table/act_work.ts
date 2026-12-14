/**
 * Build a Table work from Act text (Table's own notation, lowered and committed by Table; Faust programs allowed as
 * `faust(code="...")` nodes) and optionally render it. One revision; any Act error -> nothing applies (printed).
 *   RENAT_TABLE_DIR=<table with Act+Faust> node scripts/table/act_work.ts <new_work_dir> <work.act> [out.wav]
 */
import { readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
const T = process.env.RENAT_TABLE_DIR!
const imp = (p: string) => import(pathToFileURL(resolve(join(T, p))).href)
const { Session } = await imp('src/host/session.ts')
const act = await imp('src/core/act.ts')
const [dir, actPath, wav] = process.argv.slice(2)
const s = Session.create(dir, 'act_work', 'Act work')
const text = readFileSync(actPath, 'utf8')
const low = act.lowerAct(s.store.current.content, s.store.registry, text)
if (!low.ok) { console.log(JSON.stringify({ ok: false, stage: 'act', errors: low.errors })); process.exit(0) }
const ops: any[] = []
// pin every module the ops use (a fresh work has no pins)
const reg = s.store.registry
const pinned = new Set<string>()
for (const o of low.ops) {
  const h = o.node?.module
  if (h && !pinned.has(h)) { pinned.add(h); try { ops.push({ op: 'pinModule', pin: reg.pinOf(h) }) } catch { /* already pinned */ } }
}
ops.push(...low.ops)
const head = s.store.current.head
const r = s.commit({ commandId: 'act-work', expectedRevision: head.revision, expectedHash: head.hash, origin: 'ai:renat-genesis', label: 'act work', ops })
if (!r.ok) { console.log(JSON.stringify({ ok: false, stage: 'commit', result: r })); process.exit(0) }
let out: any = { ok: true, nodes: Object.keys(s.store.current.content.nodes).length }
if (wav) {
  const e = await s.exportWav({ bits: 16 })
  if (e.ok) { writeFileSync(wav, e.bytes); out.seconds = e.seconds; out.clipped = e.clipped } else out = { ok: false, stage: 'render', message: e.message }
}
console.log(JSON.stringify(out))
process.exit(0)
