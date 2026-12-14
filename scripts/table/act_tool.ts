/**
 * Table's own Act notation (src/core/act.ts) for RENAT: read a work as Act, lower Act lines to typed ops (Table judges
 * them; any error -> nothing applies), print Act's GBNF grammar (constrained decoding) or its module spec.
 * No second document and no duplicate engine: Act is Table's text view of the one World Graph.
 *   RENAT_TABLE_DIR=... node scripts/table/act_tool.ts render <work_dir> [around=a,b] [depth=1]
 *   RENAT_TABLE_DIR=... node scripts/table/act_tool.ts lower  <work_dir> <act.txt>
 *   RENAT_TABLE_DIR=... node scripts/table/act_tool.ts gbnf   <work_dir>
 *   RENAT_TABLE_DIR=... node scripts/table/act_tool.ts spec   <work_dir> [module]
 */
import { readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
const T = process.env.RENAT_TABLE_DIR!
const imp = (p: string) => import(pathToFileURL(resolve(join(T, p))).href)
const { Session } = await imp('src/host/session.ts')
const act = await imp('src/core/act.ts')
const [cmd, dir, a3, a4] = process.argv.slice(2)
const s = Session.open(dir)
const c = s.store.current.content
const reg = s.store.registry
if (cmd === 'render') {
  const around = a3 ? a3.split(',') : undefined
  process.stdout.write(act.renderAct(c, reg, around ? { around, depth: Number(a4 ?? 1) } : {}))
} else if (cmd === 'lower') {
  const r = act.lowerAct(c, reg, readFileSync(a3, 'utf8'))
  console.log(JSON.stringify(r))
} else if (cmd === 'gbnf') {
  process.stdout.write(act.actGbnf(reg))
} else if (cmd === 'spec') {
  process.stdout.write(act.actSpec(reg, a3))
}
process.exit(0)
