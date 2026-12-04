// Runs Renat Table V1's own parser/validator/execution analysis on a project file.
// usage: node --experimental-strip-types tests/table_v1_check.mts <creative-workstation dir> <project.json>
import { readFileSync } from 'node:fs'
const [root, file] = process.argv.slice(2)
const { parseProject } = await import(`${root}/app/src/model/format.ts`)
const { analyzeExecution } = await import(`${root}/app/src/model/execution.ts`)
const r = parseProject(readFileSync(file, 'utf8'))
if (!r.ok) { console.log(JSON.stringify({ ok: false, error: r.error })); process.exit(0) }
const a = analyzeExecution(r.document.composition)
console.log(JSON.stringify({ ok: true, nodes: r.document.composition.nodeOrder.length, edges: r.document.composition.edgeOrder.length,
  analysis_keys: Object.keys(a), blocked: a.blocked ?? a.problems ?? null }))
