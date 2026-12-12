// Private, opt-in generated fixture. Never connects to an open Table session.
// The learned model chooses symbols. This adapter writes a new Act step sequence.
import assert from 'node:assert/strict'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { endianness } from 'node:os'

const { RENAT_TABLE_DIR } = process.env
if (!RENAT_TABLE_DIR || endianness() !== 'LE') throw new Error('set RENAT_TABLE_DIR on a little-endian host')
const moduleUrl = p => pathToFileURL(resolve(RENAT_TABLE_DIR, p)).href
const { Session } = await import(moduleUrl('src/host/session.ts'))
const { lowerAct, renderAct } = await import(moduleUrl('src/core/act.ts'))
const { visible, gap, predicted } = JSON.parse(readFileSync(0, 'utf8'))
const symbol = x => Number.isInteger(x) && x >= 0 && x < 4
assert.ok(Number.isInteger(gap) && gap >= 8 && gap <= 112)
assert.ok(Array.isArray(visible) && visible.length === 144 &&
  visible.every((x, i) => i >= gap && i < gap + 24 ? x === -1 : symbol(x)))
assert.ok(Array.isArray(predicted) && predicted.length === 24 && predicted.every(symbol))
const origin = 'ai:dev-external(codex)'
const header = [
  'title "Interval study"',
  'clock rate=192 duration=6 audio=48000 frame=24',
  'spk = audio_out(gain=0.65)',
  'mixer = mix()',
  'pulse = oscillator(freq=48, amp=0.5, offset=0.5, shape=square)',
  'base = oscillator(freq=240, amp=0.11, shape=sine)',
  'base.out -> mixer.in1',
  'mixer.out -> spk.left, spk.right'
]
// Keep every second half-step silent. The causal control-to-audio ramp can
// settle inside the packet without spilling into the next note or the user's
// intact samples. No human overrides, adoption, or direct store writes.
function voice(sequence, k) {
  return '"' + sequence.map(x => x === k ? '1 0' : '0 0').join(' ') + '"'
}
const updated = visible.slice()
updated.splice(gap, predicted.length, ...predicted)
const changes = []
for (const [i, h] of [2, 4, 7, 11].entries()) {
  const id = 'seq' + i
  header.push(
    id + ' = steps(values=' + voice(visible, i) + ')',
    'pulse.out -> ' + id + '.clock',
    'up' + i + ' = to_audio()',
    id + '.value -> up' + i + '.in',
    'tone' + i + ' = oscillator(freq=' + (240*h) + ', amp=0.2, shape=sine)',
    'gate' + i + ' = math(op=mul)',
    'tone' + i + '.out -> gate' + i + '.a',
    'up' + i + '.out -> gate' + i + '.b',
    'gate' + i + '.out -> mixer.in' + (i+2))
  if (predicted.includes(i)) changes.push(id + '.values = ' + voice(updated, i))
}
const beforeText = header.join('\n')
const patch = changes.join('\n')
const dir = resolve('study')
mkdirSync(dir) // A previously existing path is an error. No user work accepted.
let session = Session.create(dir, 'interval_study')

function commit(id, text) {
  const { content, head } = session.store.current
  const r = lowerAct(content, session.store.registry, text)
  assert.ok(r.ok, JSON.stringify(r.errors))
  const c = session.commit({ commandId: id, expectedHash: head.hash,
    expectedRevision: head.revision, origin, label: id, ops: r.ops })
  assert.ok(c.ok, JSON.stringify(c))
  assert.equal(c.head.revision, head.revision+1)
  return c.head
}

async function audio() {
  const rendered = await session.render()
  for (const [id, value] of Object.entries(rendered.nodes)) {
    assert.ok(value.status === 'ok' || value.status === 'cached', id + ' failed: ' + value.error)
  }
  const { out_left: left, out_right: right } = rendered.nodes.spk.outputs
  assert.ok(left instanceof Float64Array && left.length === 6 * 48000)
  assert.ok(left.every((x,i) => x === right[i] && Math.abs(x) < 1))
  assert.ok(left.some(x => Math.abs(x) > .01))
  return left.slice()
}
const write = (name, data) => writeFileSync(name, data, { flag: 'wx' })

try {
  const start = commit('source', beforeText)
  const original = await audio()
  const end = commit('reconstruct', patch)
  const rendered = await audio()
  const from = gap*2000, to = from+48000
  let touched = 0, outside = 0
  for (let i = 0; i < original.length; i++) {
    if (original[i] !== rendered[i]) {
      if (i >= from && i < to) touched++
      else outside++
    }
  }
  const probe = await session.probe('spk', 'out_left', 6)
  assert.ok(probe.ok, JSON.stringify(probe))
  // The graph printer omits title and clock. Carry both into a fresh import.
  const graph = renderAct(session.store.current.content, session.store.registry)
  const score = header.slice(0, 2).concat(graph).join('\n')
  assert.ok(session.undo(origin).ok)
  assert.equal(session.store.current.head.hash, start.hash)
  assert.deepEqual(await audio(), original)
  assert.ok(session.redo(origin).ok)
  assert.equal(session.store.current.head.hash, end.hash)
  assert.deepEqual(await audio(), rendered)
  session.close()
  session = Session.open(dir)
  assert.equal(session.store.current.head.hash, end.hash)
  assert.deepEqual(await audio(), rendered)
  session.close()
  const fresh = resolve('reprint')
  mkdirSync(fresh)
  session = Session.create(fresh, 'interval_reprint')
  commit('reprint', score)
  assert.deepEqual(await audio(), rendered)
  write('before.f64le', original)
  write('after.f64le', rendered)
  write('score.act', score)
  write('change.act', patch)
  console.log(JSON.stringify({ origin, from, to, touched, outside,
    revision: end.revision, edits: patch.split('\n').length,
    undo: true, redo: true, reopened: true, act_reimport: true, probe: probe.line }))
} finally {
  session.close()
}
