import { join } from 'node:path'
const { Session } = await import(join(process.env.RENAT_TABLE_DIR!, 'src/host/session.ts'))
const s = Session.open(process.argv[2])
console.log(JSON.stringify(s.view()))
