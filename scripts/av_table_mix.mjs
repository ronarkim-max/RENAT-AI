// Disposable two-panel Table instrument. Only numeric synthetic curves accepted.
import assert from 'node:assert/strict'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { endianness } from 'node:os'

const { RENAT_TABLE_DIR } = process.env
if (!RENAT_TABLE_DIR || endianness() !== 'LE') throw new Error('set RENAT_TABLE_DIR on a little-endian host')
const moduleUrl = p => pathToFileURL(resolve(RENAT_TABLE_DIR, p)).href
const { Session } = await import(moduleUrl('src/host/session.ts'))
const { lowerAct } = await import(moduleUrl('src/core/act.ts'))
const { rasterize } = await import(moduleUrl('src/core/meshref.ts'))
const { curves } = JSON.parse(readFileSync(0, 'utf8'))
assert.ok(Array.isArray(curves) && curves.length === 2)
const values = (array, lo, hi) => {
  assert.ok(Array.isArray(array) && array.length === 72 && array.every(x => Number.isFinite(x) && x >= lo && x <= hi))
  return '"' + array.map(n => n.toFixed(5)).join(' ') + '"'
}
const origin = 'ai:dev-external(codex)'
const lines = ['title "Two resonances"', 'clock rate=192 duration=3 audio=48000 frame=24',
  'pulse = oscillator(freq=24, amp=0.5, offset=0.5, shape=square)',
  'spk = audio_out(gain=1)', 'sum = mix()', 'sum.out -> spk.left, spk.right']
for (const [i, c] of curves.entries()) {
  assert.ok(Number.isFinite(c.phase) && c.phase >= 0 && c.phase <= 1)
  lines.push(
    'env' + i + ' = steps(values=' + values(c.level, 0, .82) + ')',
    'hz' + i + ' = steps(values=' + values(c.pitch, 110, 980) + ')',
    'pulse.out -> env' + i + '.clock, hz' + i + '.clock',
    'amp' + i + ' = to_audio()', 'pitch' + i + ' = to_audio()',
    'env' + i + '.value -> amp' + i + '.in', 'hz' + i + '.value -> pitch' + i + '.in',
    'tone' + i + ' = oscillator(freq=0, amp=0.36, phase=' + c.phase.toFixed(5) + ', shape=sine)',
    'pitch' + i + '.out -> tone' + i + '.freq_mod',
    'voice' + i + ' = math(op=mul)',
    'tone' + i + '.out -> voice' + i + '.a', 'amp' + i + '.out -> voice' + i + '.b',
    'voice' + i + '.out -> sum.in' + (i+1),
    'coil' + i + ' = sweep_tube(segments=36, sides=6, radius=0.8, tube=0.18, turns=' + (2+i) + ')',
    'view' + i + ' = mesh_view(scale=0.18)',
    'coil' + i + '.mesh -> view' + i + '.mesh', 'env' + i + '.value -> view' + i + '.scale')
}
const score = lines.join('\n')
const write = (name, data) => writeFileSync(name, data, { flag: 'wx' })
const dir = resolve('scene')
mkdirSync(dir)
const session = Session.create(dir, 'resonances')
try {
  const { content, head } = session.store.current
  const r = lowerAct(content, session.store.registry, score)
  assert.ok(r.ok, JSON.stringify(r.errors))
  const result = session.commit({ commandId: 'render', expectedHash: head.hash,
    expectedRevision: head.revision, origin, label: 'generate', ops: r.ops })
  assert.ok(result.ok, JSON.stringify(result))
  const { nodes } = await session.render()
  for (const [key, node] of Object.entries(nodes)) {
    assert.ok(['ok', 'cached'].includes(node.status), key + ': ' + node.error)
  }
  const { out_left: mix, out_right: right } = nodes.spk.outputs
  const stems = [nodes.voice0.outputs.out, nodes.voice1.outputs.out]
  assert.ok(mix instanceof Float64Array && mix.length === 144000)
  assert.ok(mix.every((x, j) => x === right[j] && x === stems[0][j]+stems[1][j] && Math.abs(x) < 1))
  write('mix.f64le', mix)
  const W = 64, H = 48
  for (const [i, stem] of stems.entries()) {
    assert.ok(stem instanceof Float64Array && stem.some(x => Math.abs(x) > .01))
    write('target' + i + '.f64le', stem)
    const { shown, scale_now } = nodes['view'+i].outputs
    const pos = Float32Array.from(shown.vertices.flat())
    const idx = Uint32Array.from(shown.faces.flat())
    assert.ok(pos.length > 0 && idx.length > 0 && scale_now.length === 576)
    const frames = new Uint8Array(W*H*72)
    for (let frame = 0; frame < 72; frame++) {
      const scale = scale_now[frame*8]
      const rgba = rasterize(pos, idx, W, H, { yaw: .6, pitch: .42, tint: [1,1,1], scale, swell: 0 })
      for (let j = 0; j < W*H; j++) frames[frame*W*H+j] = rgba[4*j]
    }
    assert.ok(frames.some(v => v > 80))
    write('panel' + i + '.u8', frames)
  }
  write('score.act', score)
  console.log(JSON.stringify({ origin, head: result.head.hash, nodes: Object.keys(nodes).length,
    store: session.store.constructor.name, width: W, height: H, sr: 48000, fps: 24 }))
} finally {
  session.close()
}
