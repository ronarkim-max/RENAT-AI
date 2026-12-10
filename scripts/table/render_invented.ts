/**
 * Render an invented law (LCE-01 module exported by genesis.lce_export) through Renat Table V2's own engine:
 * a slow drive moves the law's input; the law's output bends a band-limited saw through a resonant filter and
 * shapes its loudness (Table native DSP). Writes <out>.wav (16-bit stereo, 48 kHz) and <out>.json (node status).
 * Uses Table's library from RENAT_TABLE_DIR in a private scratch work (not the user's workspace).
 *   RENAT_TABLE_DIR=... node scripts/table/render_invented.ts <module_dir> <out_prefix> [drive=sine|ramp|noise]
 */
import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const T = process.env.RENAT_TABLE_DIR
if (!T) throw new Error('RENAT_TABLE_DIR not set')
const { WorkStore } = await import(join(T, 'src/core/store.ts'))
const { Engine } = await import(join(T, 'src/core/engine.ts'))

const [modDir, outPrefix, drive = 'sine'] = process.argv.slice(2)
const dir = mkdtempSync(join(tmpdir(), 'renat-render-'))
const s = WorkStore.create(dir, 'invented_law_render', 'Invented law render')
const law = s.registry.admit(modDir)
const P = (id: string) => s.registry.native(`renat.prim.${id}`)
const osc = P('oscillator'), noise = P('noise'), map = P('map_range'), filter = P('filter'), toAudio = P('to_audio')
const math = P('math'), out = P('audio_out'), shaper = P('shaper'), slew = P('slew')
const pin = (e: any) => ({ op: 'pinModule', pin: s.registry.pinOf(e.manifest.module.hash) })
const node = (id: string, e: any, params = {}, domain?: 'audio') => ({ op: 'addNode', node: { id, module: e.manifest.module.hash, label: id, params, seed: 7, at: { x: 0, y: 0 }, protected: [], ...(domain ? { domain } : {}) } })
const edge = (id: string, a: string, ap: string, b: string, bp: string) => ({ op: 'connect', edge: { id, from: { node: a, port: ap }, to: { node: b, port: bp } } })
const driveNode = drive === 'noise' ? node('drive', noise, { rate: 0.8, amp: 0.5 }) : node('drive', osc, { freq: drive === 'ramp' ? 0.02 : 0.25, amp: 0.5, offset: 0.5, shape: drive === 'ramp' ? 'saw' : 'sine' })
const h = s.current.head
const r = s.commit({
  commandId: 'render', expectedRevision: h.revision, expectedHash: h.hash, origin: 'tool:renat-genesis-render', label: 'render invented law',
  ops: [pin(law), pin(osc), pin(noise), pin(map), pin(filter), pin(toAudio), pin(math), pin(out), pin(shaper), pin(slew),
    { op: 'setClock', rate_hz: 100, duration_s: 12, audio_hz: 48000 },
    driveNode, node('law', law), edge('e1', 'drive', 'out', 'law', 'u'),
    // control: law output -> slewed, normalised colour (filter octaves) and loudness
    node('sm', slew, { time_s: 0.03 }), edge('e2', 'law', 'y', 'sm', 'in'),
    node('col', map, { in_min: -1, in_max: 1, out_min: -1.5, out_max: 3.5, clamp: true }), edge('e3', 'sm', 'out', 'col', 'in'),
    node('lvl', map, { in_min: -1, in_max: 1, out_min: 0.15, out_max: 1, clamp: true }), edge('e4', 'sm', 'out', 'lvl', 'in'),
    node('colA', toAudio), edge('e5', 'col', 'out', 'colA', 'in'),
    node('lvlA', toAudio), edge('e6', 'lvl', 'out', 'lvlA', 'in'),
    // audio: two detuned band-limited saws -> resonant low-pass moved by the law -> VCA -> soft clip -> out
    node('saw1', osc, { freq: 110, shape: 'saw', bandlimit: true, amp: 0.4 }, 'audio'),
    node('saw2', osc, { freq: 110.7, shape: 'saw', bandlimit: true, amp: 0.4 }, 'audio'),
    node('mix', math, { op: 'add' }, 'audio'), edge('a1', 'saw1', 'out', 'mix', 'a'), edge('a2', 'saw2', 'out', 'mix', 'b'),
    node('lp', filter, { type: 'lowpass', freq: 400, q: 4 }, 'audio'), edge('a3', 'mix', 'out', 'lp', 'in'), edge('a4', 'colA', 'out', 'lp', 'cutoff_mod'),
    node('vca', math, { op: 'mul' }, 'audio'), edge('a5', 'lp', 'out', 'vca', 'a'), edge('a6', 'lvlA', 'out', 'vca', 'b'),
    node('soft', shaper, { mode: 'soft', drive: 1.4 }, 'audio'), edge('a7', 'vca', 'out', 'soft', 'in'),
    node('spk', out, { gain: 0.6 }), edge('a8', 'soft', 'out', 'spk', 'left'), edge('a9', 'soft', 'out', 'spk', 'right')],
})
if (!r.ok) throw new Error(JSON.stringify(r))
const eng = new Engine(s.registry)
const res = await eng.render(s.current.content)
if (res.nodes.spk?.status !== 'ok') {
  const bad = Object.fromEntries(Object.entries(res.nodes).filter(([, v]: any) => v.status !== 'ok').map(([k, v]: any) => [k, { status: v.status, error: v.error }]))
  writeFileSync(outPrefix + '.json', JSON.stringify({ ok: false, failed: bad }, null, 1))
  console.log(JSON.stringify({ ok: false, failed: bad }))
  process.exit(3)
}
const L = Float32Array.from(res.nodes.spk.outputs.out_left as ArrayLike<number>)
const R = Float32Array.from(res.nodes.spk.outputs.out_right as ArrayLike<number>)
const n = L.length, sr = 48000
const buf = Buffer.alloc(44 + n * 4)
buf.write('RIFF', 0); buf.writeUInt32LE(36 + n * 4, 4); buf.write('WAVEfmt ', 8); buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20)
buf.writeUInt16LE(2, 22); buf.writeUInt32LE(sr, 24); buf.writeUInt32LE(sr * 4, 28); buf.writeUInt16LE(4, 32); buf.writeUInt16LE(16, 34)
buf.write('data', 36); buf.writeUInt32LE(n * 4, 40)
for (let i = 0; i < n; i++) {
  buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(L[i] * 32767))), 44 + 4 * i)
  buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(R[i] * 32767))), 46 + 4 * i)
}
writeFileSync(outPrefix + '.wav', buf)
const status = Object.fromEntries(Object.entries(res.nodes).map(([k, v]: any) => [k, { status: v.status, runtime: v.runtime, isolation: v.isolation, ms: Math.round(v.ms) }]))
writeFileSync(outPrefix + '.json', JSON.stringify({ module: law.manifest.module.hash, drive, samples: n, ms: Math.round(res.ms), nodes: status }, null, 1))
s.close()
console.log(JSON.stringify({ wav: outPrefix + '.wav', samples: n, ms: Math.round(res.ms), law: status.law }))
process.exit(0)  // python workers are long-lived; this is a one-shot render
