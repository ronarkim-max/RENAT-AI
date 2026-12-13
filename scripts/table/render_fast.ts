/**
 * Render (fast: no second loudness pass) a Table work with its own engine (no duplicate engine): optionally apply typed ops first (Table judges them),
 * then write the speaker output as 16-bit WAV and print loudness + the revision. Usage:
 *   RENAT_TABLE_DIR=... node scripts/table/render_wav.ts <work_dir> <out.wav> [ops.json]
 */
import { readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
const { Session } = await import(pathToFileURL(resolve(join(process.env.RENAT_TABLE_DIR!, 'src/host/session.ts'))).href)
const [dir, out, opsPath] = process.argv.slice(2)
const s = Session.open(dir)
let commit: any = null
if (opsPath) {
  const ops = JSON.parse(readFileSync(opsPath, 'utf8'))
  const h = s.view().head
  commit = s.commit({ commandId: `art-${Date.now()}`, expectedRevision: h.revision, expectedHash: h.hash, origin: 'ai:renat-genesis', label: 'art loop edit', ops })
}
const w = await s.exportWav({ bits: 16 })
if (!w.ok) { console.log(JSON.stringify({ ok: false, message: w.message, commit })); process.exit(1) }
writeFileSync(out, w.bytes)
const l = null  // render_fast: loudness pass skipped (features are measured from the wav)
console.log(JSON.stringify({ ok: true, commit: commit && { ok: commit.ok, code: commit.code ?? null, message: commit.message ?? null }, head: s.view().head, seconds: w.seconds, clipped: w.clipped, loudness: l }))
s.close?.()
