/**
 * WM-2: procedurally generate a diverse, valid Table V2 audio work from native primitives only (no duplicate engine),
 * for training a cross-work world model (graph -> sound). Seeded and deterministic.
 * Topology: 1-3 voices (oscillator or noise source -> 0-3 processors from filter/shaper/delay/VCA), 0-3 modulators
 * (LFO / smooth noise / chance+envelope -> map_range -> to_audio) wired to cutoff_mod, VCA gain or pitch, voice mix,
 * optional spatial placement, soft clip, speakers.
 *   RENAT_TABLE_DIR=... node scripts/table/random_patch.ts <work_dir> <seed> [duration_s=30]
 */
import { join } from 'node:path'

const T = process.env.RENAT_TABLE_DIR
if (!T) throw new Error('RENAT_TABLE_DIR not set')
const { Session } = await import(join(T, 'src/host/session.ts'))
const [dir, seedArg, durArg] = process.argv.slice(2)
const seed = Number(seedArg) >>> 0
const duration = Number(durArg ?? 30)

let st = seed * 2654435761 + 1013904223 >>> 0
const rnd = () => { st ^= st << 13; st >>>= 0; st ^= st >>> 17; st ^= st << 5; st >>>= 0; return st / 4294967296 }
const pick = <X>(a: X[]): X => a[Math.floor(rnd() * a.length)]
const uni = (a: number, b: number) => a + (b - a) * rnd()
const logu = (a: number, b: number) => Math.exp(uni(Math.log(a), Math.log(b)))
const r3 = (x: number) => Math.round(x * 1000) / 1000

const s = Session.create(dir, `rp_${seed}`, `Random patch ${seed}`)
const reg = s.store.registry
const P = (m: string) => reg.native(`renat.prim.${m}`)
const prims = ['oscillator', 'noise', 'map_range', 'filter', 'to_audio', 'math', 'mix', 'audio_out', 'shaper', 'chance', 'envelope', 'delay', 'place', 'slew'].map(P)
const ops: any[] = prims.map((e: any) => ({ op: 'pinModule', pin: reg.pinOf(e.manifest.module.hash) }))
const node = (id: string, m: string, params: any = {}, domain?: 'audio') =>
  ops.push({ op: 'addNode', node: { id, module: P(m).manifest.module.hash, label: id, params, seed: 7, at: { x: 0, y: 0 }, protected: [], state: null, ...(domain ? { domain } : {}) } })
let k = 0
const edge = (a: string, ap: string, b: string, bp: string) => ops.push({ op: 'connect', edge: { id: `e${k++}`, from: { node: a, port: ap }, to: { node: b, port: bp } } })
ops.push({ op: 'setClock', rate_hz: 100, duration_s: duration, audio_hz: 48000 })

// modulators: control-rate signals in [-1, 1] -> map_range -> to_audio, consumed by targets below
const mods: string[] = []
const nMod = Math.floor(rnd() * 4)
for (let i = 0; i < nMod; i++) {
  const id = `m${i}`
  const kind = pick(['lfo', 'noise', 'gate'])
  if (kind === 'lfo') node(id, 'oscillator', { freq: r3(logu(0.02, 6)), amp: 1, shape: pick(['sine', 'triangle', 'saw', 'square']) })
  else if (kind === 'noise') node(id, 'noise', { kind: 'smooth', rate: r3(logu(0.05, 5)), amp: 1 })
  else {
    node(`${id}c`, 'chance', { rate_hz: r3(logu(0.2, 6)), probability: r3(uni(0.4, 1)), min_gap_s: 0.05, length_s: r3(logu(0.02, 0.5)) })
    node(id, 'envelope', { attack_s: r3(logu(0.001, 0.3)), decay_s: r3(logu(0.05, 2)), sustain: r3(uni(0, 0.8)), release_s: r3(logu(0.05, 2)) })
    edge(`${id}c`, 'gate', id, 'gate')
  }
  mods.push(id)
}
const modOut = (id: string) => (id.startsWith('m') ? 'out' : 'out')
const useMod = (lo: number, hi: number): string | null => {
  if (!mods.length || rnd() < 0.4) return null
  const m = pick(mods)
  const id = `mr${k++}`
  node(id, 'map_range', { in_min: -1, in_max: 1, out_min: r3(lo), out_max: r3(hi), clamp: true })
  edge(m, modOut(m), id, 'in')
  node(`${id}a`, 'to_audio')
  edge(id, 'out', `${id}a`, 'in')
  return `${id}a`
}

// voices
const nVoice = 1 + Math.floor(rnd() * 3)
const voiceOuts: string[] = []
for (let v = 0; v < nVoice; v++) {
  let cur = `v${v}src`
  if (rnd() < 0.75) {
    node(cur, 'oscillator', { freq: r3(logu(40, 1200)), amp: r3(uni(0.15, 0.5)), shape: pick(['sine', 'triangle', 'saw', 'square']), bandlimit: true }, 'audio')
    const pm = useMod(-0.5, 0.5)
    if (pm) edge(pm, 'out', cur, 'freq_mod')
  } else {
    node(`${cur}n`, 'noise', { kind: 'white', rate: 20000, amp: r3(uni(0.1, 0.4)) })
    node(cur, 'to_audio'); edge(`${cur}n`, 'out', cur, 'in')
  }
  const nProc = Math.floor(rnd() * 4)
  for (let j = 0; j < nProc; j++) {
    const id = `v${v}p${j}`
    const kind = pick(['filter', 'filter', 'shaper', 'delay', 'vca'])
    if (kind === 'filter') {
      node(id, 'filter', { type: pick(['lowpass', 'highpass', 'bandpass', 'peak', 'notch']), freq: r3(logu(80, 9000)), q: r3(logu(0.4, 10)), gain_db: r3(uni(-12, 12)) }, 'audio')
      edge(cur, 'out', id, 'in')
      const cm = useMod(-1, 3)
      if (cm) edge(cm, 'out', id, 'cutoff_mod')
    } else if (kind === 'shaper') {
      node(id, 'shaper', { mode: pick(['soft', 'hard', 'fold']), drive: r3(logu(0.5, 8)), level: r3(uni(0.3, 1)) }, 'audio')
      edge(cur, 'out', id, 'in')
    } else if (kind === 'delay') {
      node(id, 'delay', { delay_s: r3(logu(0.03, 0.9)), max_delay_s: 2, feedback: r3(uni(0, 0.8)), mix: r3(uni(0.1, 0.7)) }, 'audio')
      edge(cur, 'out', id, 'in')
    } else {
      const g = useMod(0, 1)
      if (!g) continue
      node(id, 'math', { op: 'mul' }, 'audio')
      edge(cur, 'out', id, 'a'); edge(g, 'out', id, 'b')
    }
    cur = id
  }
  voiceOuts.push(cur)
}

// mix -> optional placement -> soft clip -> speakers
const gains: any = {}
voiceOuts.forEach((_, i) => { gains[`g${i + 1}`] = r3(uni(0.4, 1)) })
node('vmix', 'mix', gains, 'audio')
voiceOuts.forEach((o, i) => edge(o, 'out', 'vmix', `in${i + 1}`))
let L = 'vmix', R = 'vmix', lp = 'out', rp = 'out'
if (rnd() < 0.5) {
  node('room', 'place', { x: r3(uni(-3, 3)), y: r3(uni(1, 5)), z: 0, glide_s: 0.2, room_w: r3(uni(4, 20)), room_d: r3(uni(4, 25)), room_h: r3(uni(3, 8)), absorb: r3(uni(0.1, 0.8)), tail: r3(uni(0, 1.5)) }, 'audio')
  edge('vmix', 'out', 'room', 'in')
  const xm = useMod(-4, 4)
  if (xm) edge(xm, 'out', 'room', 'x')
  L = 'room'; R = 'room'; lp = 'left'; rp = 'right'
}
node('sl', 'shaper', { drive: 1.1 }, 'audio'); edge(L, lp, 'sl', 'in')
node('sr', 'shaper', { drive: 1.1 }, 'audio'); edge(R, rp, 'sr', 'in')
node('spk', 'audio_out', { gain: r3(uni(0.4, 0.8)) }); edge('sl', 'out', 'spk', 'left'); edge('sr', 'out', 'spk', 'right')

const h = s.store.current.head
const r = s.commit({ commandId: 'random-patch', expectedRevision: h.revision, expectedHash: h.hash, origin: 'tool:renat-genesis-wm2', label: `random patch ${seed}`, ops })
if (!r.ok) throw new Error(JSON.stringify(r))
console.log(JSON.stringify({ ok: true, seed, voices: nVoice, mods: nMod, nodes: Object.keys(s.store.current.content.nodes).length }))
process.exit(0)
