/**
 * Render many variants of one Table work in ONE process (no per-render Node start-up), each on a fresh private copy:
 * apply typed ops (Table judges them), export the speaker output as 16-bit WAV. Same engine and the same audio as
 * render_fast.ts / render_wav.ts. Prints one JSON line per variant.
 *   RENAT_TABLE_DIR=... node scripts/table/render_batch.ts <work_dir> <batch.json: [{"out": wav, "ops": [...]}, ...]>
 */
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { tmpdir } from 'node:os'
import { pathToFileURL } from 'node:url'
const { Session } = await import(pathToFileURL(resolve(join(process.env.RENAT_TABLE_DIR!, 'src/host/session.ts'))).href)
const [dir, batchPath] = process.argv.slice(2)
const batch = JSON.parse(readFileSync(batchPath, 'utf8'))
for (const item of batch) {
  const tmp = mkdtempSync(join(tmpdir(), 'rb-'))
  const w = join(tmp, 'w')
  try {
    cpSync(dir, w, { recursive: true })
    const s = Session.open(w)
    let commit: any = null
    if (item.ops && item.ops.length) {
      const h = s.view().head
      commit = s.commit({ commandId: `rb-${Date.now()}`, expectedRevision: h.revision, expectedHash: h.hash, origin: 'ai:renat-genesis', label: 'batch variant', ops: item.ops })
    }
    const r = await s.exportWav({ bits: 16 })
    if (r.ok) writeFileSync(item.out, r.bytes)
    console.log(JSON.stringify({ out: item.out, ok: !!r.ok, commit: commit && { ok: commit.ok, code: commit.code ?? null }, message: r.ok ? null : r.message }))
    s.close?.()
  } catch (e: any) {
    console.log(JSON.stringify({ out: item.out, ok: false, message: String(e?.message ?? e).slice(0, 300) }))
  } finally {
    rmSync(tmp, { recursive: true, force: true })
  }
}
process.exit(0)
