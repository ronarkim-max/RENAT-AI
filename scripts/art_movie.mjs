// Stream a verified replay to the existing local FFmpeg. No network or GPU.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pipeline } from 'node:stream/promises'
import { apply,camera,fresh,patchText,touchesBorder } from './art_take.mjs'
import { hash,save,table } from './response_table.mjs'

const {referenceView} = await table('src/host/reference-view.ts')
const [name,folder,root,lufs,proposal] = process.argv.slice(2)
const read = path => JSON.parse(readFileSync(path,'utf8'))
const take = read(resolve(folder,'take.json'))
const target = Number(lufs)
const gain = target-take.quality.integrated_lufs
assert.ok(Number.isFinite(target) && target<=-16 && target>=-36)
assert.ok(take.quality.true_peak_dbtp+gain<=-1.5)
assert.ok(take.reopen && take.frames.blank.length===0)
const start = performance.now()
const {session,head,score} = await fresh(name,resolve(root))
const width=960, height=600, fps=24
try {
  assert.equal(hash(score),take.source)
  assert.deepEqual(head,take.token)
  if (take.arm!=='A') {
    const plan = read(proposal)
    assert.equal(plan.arm,take.arm)
    assert.deepEqual(plan.base,head)
    const patch = patchText(plan)
    const r = await apply(session,head,patch,'alternative')
    assert.deepEqual(r.ops,take.ops)
  }
  const v = await referenceView(session,'show',session.store.current.head)
  assert.deepEqual(v.stamp,take.stamp)
  const track = v.stereo()
  assert.equal(hash(track.left),take.digests.left)
  assert.equal(hash(track.right),take.digests.right)
  const pcm = resolve(folder,'audio.f32le')
  assert.equal(hash(readFileSync(pcm)),take.pcm)
  for (const [t,key] of take.frames.keys) assert.equal(hash((await v.frame(t,camera)).rgba),key)
  const movie = resolve(root,'clip.mp4')
  const size = width+'x'+height
  const proc = spawn('ffmpeg',['-loglevel','error','-n','-nostdin','-threads','1','-filter_threads','1',
    '-f','rawvideo','-pixel_format','rgba','-video_size',size,'-framerate',String(fps),'-i','pipe:0',
    '-f','f32le','-ar',String(track.stamp.audioRate),'-ac','2','-i',pcm,
    '-map','0:v:0','-map','1:a:0','-map_metadata','-1','-c:v','libx264','-preset','veryfast',
    '-threads:v','1','-crf','15','-pix_fmt','yuv420p','-af','volume='+gain.toFixed(5)+'dB',
    '-c:a','aac','-b:a','256k','-threads:a','1','-movflags','+faststart',movie],
    {stdio:['pipe','ignore','inherit'],shell:false,windowsHide:true})
  const done = new Promise((accept,reject)=>{
    proc.once('error',reject)
    proc.once('close',code=>code===0?accept():reject(new Error('encoder exit '+code)))
  })
  const edges=[],blank=[],raw=createHash('sha256'),keyframes=[]
  const count=fps*track.stamp.duration
  async function* frames(){
    for(let i=0;i<count;i++) {
      const frame=await v.frame(i/fps,{...camera,width,height})
      if (touchesBorder(frame)) edges.push(i)
      if (!frame.rgba.some(x=>x!==0)) blank.push(i)
      raw.update(frame.rgba)
      if(i%fps===0)keyframes.push(hash(frame.rgba))
      yield frame.rgba
    }
  }
  await Promise.all([done,pipeline(frames(),proc.stdin)])
  const clip = readFileSync(movie)
  const record={revision:v.stamp.hash,count,fps,width,height,edges,blank,target,gain,raw:raw.digest('hex'),
    keyframes,mp4:hash(clip),bytes:clip.length,elapsed_s:(performance.now()-start)/1000,
    node_rss_kib:process.resourceUsage().maxRSS}
  save(resolve(root,'movie.json'),record)
  console.log(JSON.stringify({name,arm:take.arm,seconds:record.elapsed_s,bytes:record.bytes,blank:blank.length,
    edge_count:edges.length,node_rss_kib:record.node_rss_kib}))
  assert.equal(blank.length,0)
} finally { session.close() }
