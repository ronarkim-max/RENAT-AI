/**
 * Dense supervision for the RENAT world model: ONE Table render returns every node's output signal; print each
 * node's features (Table's own signalFeatures: rms dB, crossings, pitch, mean) for the base work and for variants.
 * Same engine as export/render (no duplicate engine; Session's own render path).
 *   RENAT_TABLE_DIR=... node scripts/table/render_nodes.ts <work_dir> <batch.json: [{"id": ..., "ops": [...]}, ...]>
 */
import { readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
const T = process.env.RENAT_TABLE_DIR!
const { Session } = await import(pathToFileURL(resolve(join(T, 'src/host/session.ts'))).href)
const { signalFeatures } = await import(pathToFileURL(resolve(join(T, 'src/core/features.ts'))).href)
const { applyOps } = await import(pathToFileURL(resolve(join(T, 'src/core/document.ts'))).href).catch(async () => await import(pathToFileURL(resolve(join(T, 'src/core/diff.ts'))).href))
const [dir, batchPath] = process.argv.slice(2)
const batch = JSON.parse(readFileSync(batchPath, 'utf8'))
const s = Session.open(dir)
const engine = (s as any).makeEngine()
const base = s.store.current.content
const d = base.clock.duration_s
for (const item of batch) {
  try {
    const c = item.ops && item.ops.length ? applyOps(base, item.ops, s.store.registry, 'human').next : base
    const r = await engine.render(c, {})
    const nodes: Record<string, any> = {}
    for (const [id, res] of Object.entries<any>(r.nodes)) {
      for (const [port, v] of Object.entries<any>(res.outputs ?? {})) {
        if (!(v instanceof Float64Array)) continue
        const audio = v.length === Math.round(d * (c.clock.audio_hz ?? 48000)) && c.clock.audio_hz !== c.clock.rate_hz
        const f = signalFeatures(v, v.length / d, 0, v.length, audio)
        nodes[`${id}.${port}`] = { rms_db: Number.isFinite(f.rms_db) ? +f.rms_db.toFixed(2) : -120, crossings_hz: +f.crossings_hz.toFixed(2),
          pitch_hz: f.pitch_hz ? +f.pitch_hz.toFixed(1) : null, mean: +f.mean.toFixed(4), peak: +f.peak.toFixed(4) }
      }
    }
    console.log(JSON.stringify({ id: item.id, ok: true, nodes }))
  } catch (e: any) {
    console.log(JSON.stringify({ id: item.id, ok: false, message: String(e?.message ?? e).slice(0, 300) }))
  }
}
process.exit(0)
