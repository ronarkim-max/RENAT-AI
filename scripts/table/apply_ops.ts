/**
 * Apply each proposed op list to a fresh copy of a base work with the Table's own Session.commit (the Table judges),
 * and read back the parameters the checks need. Usage:
 *   RENAT_TABLE_DIR=... node scripts/table/apply_ops.ts <base_work_dir> <gen.json> <out.json>
 */
import { cpSync, mkdtempSync, readFileSync, writeFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
const { Session } = await import(join(process.env.RENAT_TABLE_DIR!, 'src/host/session.ts'))
const [base, genPath, outPath] = process.argv.slice(2)
const gen = JSON.parse(readFileSync(genPath, 'utf8'))
const out: any[] = []
for (const r of gen.rows) {
  if (!r.ops) { out.push({ id: r.id, accepted: false, code: 'no-ops', params: {}, wires: [] }); continue }
  const dir = mkdtempSync(join(tmpdir(), 'obs-'))
  cpSync(base, dir, { recursive: true })
  const s = Session.open(dir)
  const h = s.view().head
  const res = s.commit({ commandId: r.id, expectedRevision: h.revision, expectedHash: h.hash, origin: 'ai:renat-genesis', label: r.id, ops: r.ops })
  const params: Record<string, unknown> = {}
  for (const [id, n] of Object.entries<any>(s.view().content.nodes)) for (const [k, v] of Object.entries(n.params ?? {})) params[`${id}.${k}`] = v
  const wires = Object.values<any>(s.view().content.edges).map(e => `${e.from.node}.${e.from.port}>${e.to.node}.${e.to.port}`)
  out.push({ id: r.id, accepted: !!res.ok, code: res.ok ? null : res.code, message: res.ok ? null : String(res.message ?? '').slice(0, 200), params, wires })
  s.close?.(); rmSync(dir, { recursive: true, force: true })
}
writeFileSync(outPath, JSON.stringify(out))
console.log(JSON.stringify({ n: out.length, accepted: out.filter(x => x.accepted).length }))
