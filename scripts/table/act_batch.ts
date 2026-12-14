/**
 * Build-and-render many Act works in ONE process (Table's Act lowering + Faust nodes + export). For program search.
 *   RENAT_TABLE_DIR=<table with Act+Faust> node scripts/table/act_batch.ts <batch.json: [{"act": text, "out": wav}]>
 * Prints one JSON line per item: {out, ok, stage?, errors?}.
 */
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { tmpdir } from 'node:os'
import { pathToFileURL } from 'node:url'
const T = process.env.RENAT_TABLE_DIR!
const imp = (p: string) => import(pathToFileURL(resolve(join(T, p))).href)
const { Session } = await imp('src/host/session.ts')
const act = await imp('src/core/act.ts')
const batch = JSON.parse(readFileSync(process.argv[2], 'utf8'))
for (const item of batch) {
  const tmp = mkdtempSync(join(tmpdir(), 'ab-'))
  try {
    const s = Session.create(join(tmp, 'w'), 'act_batch', 'Act batch')
    const doLower = () => act.lowerAct(s.store.current.content, s.store.registry, item.act)
    // Table V2-IMPL-25: compile Faust programs first (shared fmath module), then lower again; older Tables lower once
    const low = act.lowerActReady ? await act.lowerActReady(doLower) : doLower()
    if (!low.ok) { console.log(JSON.stringify({ out: item.out, ok: false, stage: 'act', errors: low.errors.slice(0, 3) })); continue }
    const reg = s.store.registry
    const ops: any[] = []
    const pinned = new Set<string>()
    for (const o of low.ops) { const h = o.node?.module; if (h && !pinned.has(h)) { pinned.add(h); try { ops.push({ op: 'pinModule', pin: reg.pinOf(h) }) } catch { /* pinned */ } } }
    ops.push(...low.ops)
    const head = s.store.current.head
    const r = s.commit({ commandId: 'act-batch', expectedRevision: head.revision, expectedHash: head.hash, origin: 'ai:renat-genesis', label: 'act batch', ops })
    if (!r.ok) { console.log(JSON.stringify({ out: item.out, ok: false, stage: 'commit', code: r.code ?? null, message: String(r.message ?? '').slice(0, 200) })); continue }
    const e = await s.exportWav({ bits: 16 })
    if (e.ok) { writeFileSync(item.out, e.bytes); console.log(JSON.stringify({ out: item.out, ok: true, clipped: e.clipped })) }
    else console.log(JSON.stringify({ out: item.out, ok: false, stage: 'render', message: String(e.message).slice(0, 200) }))
    s.close?.()
  } catch (err: any) {
    console.log(JSON.stringify({ out: item.out, ok: false, stage: 'error', message: String(err?.message ?? err).slice(0, 200) }))
  } finally {
    rmSync(tmp, { recursive: true, force: true })
  }
}
process.exit(0)
