// Re-observe selected instants in a new copy of the bundled score.
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
import {fresh, detail} from './art_take.mjs'
import {table} from './response_table.mjs'
const {referenceView} = await table('src/host/reference-view.ts')
const [name,root,request] = process.argv.slice(2)
const input = JSON.parse(readFileSync(request,'utf8'))
const {session,head} = await fresh(name,resolve(root))
try {
  assert.equal(head.hash,input.hash)
  assert.equal(head.revision,input.revision)
  const view=await referenceView(session,'show',head)
  const result=await detail(view,root,input.times)
  console.log(JSON.stringify({name,frames:result.frames,seconds:result.seconds,maxRSSKiB:process.resourceUsage().maxRSS}))
} finally {session.close()}
