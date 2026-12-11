/**
 * Compose a 60 s audiovisual piece in a private scratch work, driven by three invented laws (LCE-01 modules exported
 * by genesis.lce_export), using only Renat Table V2's own engine and native primitives (no duplicate engine).
 * The laws are cascaded (a slow drive -> law A -> law B -> law C) so the piece's long form comes from their coupled
 * dynamics: A bends the drone's colour, B its loudness and the bell density, C places the bells in a room and colours
 * the form. `--control` builds the same graph with the three laws replaced by Table's own smooth noise at matched
 * rates (the comparison condition). Writes the work folder; the host is started separately (AGENT_API).
 *   RENAT_TABLE_DIR=... node scripts/table/compose_laws.ts <work_dir> <law_dir0> <law_dir1> <law_dir2> [--control]
 */
import { join } from 'node:path'

const T = process.env.RENAT_TABLE_DIR
if (!T) throw new Error('RENAT_TABLE_DIR not set')
const { Session } = await import(join(T, 'src/host/session.ts'))

const args = process.argv.slice(2)
const control = args.includes('--control')
const [dir, d0, d1, d2] = args.filter(a => a !== '--control')
const s = Session.create(dir, control ? 'law_piece_control' : 'law_piece', control ? 'Law piece (noise control)' : 'Law piece')
const reg = s.store.registry
const P = (m: string) => reg.native(`renat.prim.${m}`)
const laws = control ? [] : [d0, d1, d2].map(d => reg.admit(d))
const prims = ['oscillator', 'noise', 'map_range', 'filter', 'to_audio', 'to_control', 'math', 'mix', 'audio_out', 'shaper', 'slew',
  'chance', 'envelope', 'delay', 'place', 'sweep_tube', 'mesh_view'].map(P)
const ops: any[] = [...prims, ...laws].map((e: any) => ({ op: 'pinModule', pin: reg.pinOf(e.manifest.module.hash) }))
const node = (id: string, e: any, params: any = {}, domain?: 'audio') =>
  ({ op: 'addNode', node: { id, module: e.manifest.module.hash, label: id, params, seed: 7, at: { x: 0, y: 0 }, protected: [], state: null, ...(domain ? { domain } : {}) } })
let k = 0
const edge = (a: string, ap: string, b: string, bp: string) => ({ op: 'connect', edge: { id: `e${k++}`, from: { node: a, port: ap }, to: { node: b, port: bp } } })
ops.push({ op: 'setClock', rate_hz: 100, duration_s: 60, audio_hz: 48000 })

// the three movers: invented laws (cascade) or matched smooth noise (control)
ops.push(node('drive', P('oscillator'), { freq: 1 / 40, amp: 0.5, offset: 0.5, shape: 'sine' }))
if (control) {
  ops.push(node('A', P('noise'), { kind: 'smooth', rate: 1.2, amp: 1 }), node('B', P('noise'), { kind: 'smooth', rate: 0.4, amp: 1 }),
    node('C', P('noise'), { kind: 'smooth', rate: 0.1, amp: 1 }))
} else {
  ops.push(node('A', laws[0]), edge('drive', 'out', 'A', 'u'),
    node('Bin', P('map_range'), { in_min: -1, in_max: 1, out_min: 0, out_max: 1, clamp: true }), edge('A', 'y', 'Bin', 'in'),
    node('B', laws[1]), edge('Bin', 'out', 'B', 'u'),
    node('Cin', P('map_range'), { in_min: -1, in_max: 1, out_min: 0, out_max: 1, clamp: true }), edge('B', 'y', 'Cin', 'in'),
    node('C', laws[2]), edge('Cin', 'out', 'C', 'u'))
}
const port = control ? 'out' : 'y'
// normalised movers (slewed so a jumpy law cannot click the audio)
for (const m of ['A', 'B', 'C'])
  ops.push(node(`${m}s`, P('slew'), { time_s: 0.05 }), edge(m, port, `${m}s`, 'in'))

// drone: three detuned band-limited saws -> resonant low-pass coloured by A -> VCA levelled by B
ops.push(node('d1', P('oscillator'), { freq: 55, shape: 'saw', bandlimit: true, amp: 0.3 }, 'audio'),
  node('d2', P('oscillator'), { freq: 55.3, shape: 'saw', bandlimit: true, amp: 0.3 }, 'audio'),
  node('d3', P('oscillator'), { freq: 82.6, shape: 'saw', bandlimit: true, amp: 0.2 }, 'audio'),
  node('dmix', P('mix'), { g1: 1, g2: 1, g3: 1 }, 'audio'), edge('d1', 'out', 'dmix', 'in1'), edge('d2', 'out', 'dmix', 'in2'), edge('d3', 'out', 'dmix', 'in3'),
  node('col', P('map_range'), { in_min: -1, in_max: 1, out_min: -1, out_max: 3, clamp: true }), edge('As', 'out', 'col', 'in'),
  node('colA', P('to_audio')), edge('col', 'out', 'colA', 'in'),
  node('lp', P('filter'), { type: 'lowpass', freq: 300, q: 3 }, 'audio'), edge('dmix', 'out', 'lp', 'in'), edge('colA', 'out', 'lp', 'cutoff_mod'),
  node('lvl', P('map_range'), { in_min: -1, in_max: 1, out_min: 0.2, out_max: 1, clamp: true }), edge('Bs', 'out', 'lvl', 'in'),
  node('lvlA', P('to_audio')), edge('lvl', 'out', 'lvlA', 'in'),
  node('vca', P('math'), { op: 'mul' }, 'audio'), edge('lp', 'out', 'vca', 'a'), edge('lvlA', 'out', 'vca', 'b'))

// bells: random pentatonic pings, echoed, placed in a small room at a position C moves
ops.push(node('ping', P('chance'), { rate_hz: 0.5, min_gap_s: 0.3, length_s: 0.05, values: '220 261.63 293.66 329.63 392 440 523.25' }),
  node('pitchA', P('to_audio')), edge('ping', 'value', 'pitchA', 'in'),
  node('bell', P('oscillator'), { freq: 0, amp: 0.3 }, 'audio'), edge('pitchA', 'out', 'bell', 'freq_mod'),
  node('benv', P('envelope'), { attack_s: 0.002, decay_s: 2.2, sustain: 0, release_s: 0.6 }), edge('ping', 'gate', 'benv', 'gate'),
  node('benvA', P('to_audio')), edge('benv', 'out', 'benvA', 'in'),
  node('bvca', P('math'), { op: 'mul' }, 'audio'), edge('bell', 'out', 'bvca', 'a'), edge('benvA', 'out', 'bvca', 'b'),
  node('echo', P('delay'), { delay_s: 0.43, max_delay_s: 2, feedback: 0.45, mix: 0.4 }, 'audio'), edge('bvca', 'out', 'echo', 'in'),
  node('px', P('map_range'), { in_min: -1, in_max: 1, out_min: -3, out_max: 3, clamp: true }), edge('Cs', 'out', 'px', 'in'),
  node('pz', P('map_range'), { in_min: -1, in_max: 1, out_min: -1, out_max: 2, clamp: true }), edge('As', 'out', 'pz', 'in'),
  node('pxA', P('to_audio')), edge('px', 'out', 'pxA', 'in'), node('pzA', P('to_audio')), edge('pz', 'out', 'pzA', 'in'),
  node('room', P('place'), { y: 2, glide_s: 0.2, room_w: 8, room_d: 10, room_h: 4, absorb: 0.35, tail: 0.6 }, 'audio'),
  edge('echo', 'out', 'room', 'in'), edge('pxA', 'out', 'room', 'x'), edge('pzA', 'out', 'room', 'z'))

// out: drone (centre) + placed bells -> soft clip -> speakers
ops.push(node('L', P('mix'), { g1: 0.8, g2: 1 }, 'audio'), edge('vca', 'out', 'L', 'in1'), edge('room', 'left', 'L', 'in2'),
  node('R', P('mix'), { g1: 0.8, g2: 1 }, 'audio'), edge('vca', 'out', 'R', 'in1'), edge('room', 'right', 'R', 'in2'),
  node('sl', P('shaper'), { drive: 1.1 }, 'audio'), edge('L', 'out', 'sl', 'in'), node('sr', P('shaper'), { drive: 1.1 }, 'audio'), edge('R', 'out', 'sr', 'in'),
  node('spk', P('audio_out'), { gain: 0.7 }), edge('sl', 'out', 'spk', 'left'), edge('sr', 'out', 'spk', 'right'))

// view: a tube whose size follows the drone level, colour follows C, swelling on each bell, turning with the drive
ops.push(node('dl', P('to_control'), { mode: 'rms' }), edge('vca', 'out', 'dl', 'in'),
  node('size', P('map_range'), { in_min: 0, in_max: 0.3, out_min: 0.7, out_max: 1.4 }), edge('dl', 'out', 'size', 'in'),
  node('hue', P('map_range'), { in_min: -1, in_max: 1, out_min: 0.05, out_max: 0.75, clamp: true }), edge('Cs', 'out', 'hue', 'in'),
  node('form', P('sweep_tube'), { segments: 300, sides: 32, turns: 2 }), node('show', P('mesh_view'), {}),
  edge('form', 'mesh', 'show', 'mesh'), edge('size', 'out', 'show', 'scale'), edge('hue', 'out', 'show', 'hue'),
  edge('benv', 'out', 'show', 'swell'), edge('drive', 'out', 'show', 'turn'))

const h = s.store.current.head
const r = s.commit({ commandId: 'compose', expectedRevision: h.revision, expectedHash: h.hash, origin: 'tool:renat-genesis-compose', label: 'compose law piece', ops })
if (!r.ok) throw new Error(JSON.stringify(r))
console.log(JSON.stringify({ ok: true, dir, control, nodes: Object.keys(s.store.current.content.nodes).length, revision: s.store.current.head.revision }))
process.exit(0)
