import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
const { Session } = await import(pathToFileURL(resolve(join(process.env.RENAT_TABLE_DIR!, 'src/host/session.ts'))).href)
const s = Session.open(process.argv[2])
console.log(JSON.stringify(s.view()))
