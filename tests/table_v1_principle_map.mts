// Reads a Table V1 project with V1's own structural principle map (roles, causal relations, loops, independence).
// usage: node --experimental-strip-types tests/table_v1_principle_map.mts <creative-workstation dir> <project.json>
import { readFileSync } from 'node:fs'
const root = process.argv[2]
const { parseProject } = await import(`${root}/app/src/model/format.ts`)
const pm = await import(`${root}/app/src/loop/principle-map.ts`)
const r = parseProject(readFileSync(process.argv[3], 'utf8'))
const fn = pm.mapOfProject
if (fn) { const m = fn(r.document); console.log(JSON.stringify(m)) }
