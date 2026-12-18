"""A moving relief print. Uses the first uncurated query, four retrieved plates,
and its original non-tonal noise effect. No music, footage or renderer assets."""
from pathlib import Path
import subprocess
import tempfile
import wave
from scripts.grain_library import np,generate,json,sys,friction,print_field,S

W,H = 960,540


def plates(log,oracle=False):
    _,_,laws = generate()
    return [print_field(5000+100*j+S+i,law[S+i],True)
            for j,law in enumerate(laws) for i in [0 if oracle else log[j]["latent"]["picks"][0]]]


def scene(log):
    ink = plates(log)
    rng = np.random.default_rng(43001)
    effect = friction(2400+S,rng.uniform(-1,1,(48,2))[S],True)
    wind = np.sqrt(np.mean(effect.reshape(240,-1)**2,axis=1))
    wind = np.convolve(np.pad(wind,(6,6),mode="edge"),np.hanning(13)/6,"valid")
    wind = np.clip(wind/.09,0,1)
    return ink,effect,wind


def frames(ink,wind):
    rng = np.random.default_rng(53010)
    yy,xx = np.indices((H,W),dtype=np.float32)
    x = xx[0]/W
    paper = rng.normal(0,3,(H,W)).astype(np.float32)
    sky = np.linspace([113,163,162],[252,222,161],340,dtype=np.float32)
    sky = sky[np.minimum(yy.astype(int),339)]
    xs = np.arange(W)
    edge = [np.tile(np.interp(np.linspace(0,127,260),np.arange(128),
                             a[:8].mean(0)),6).astype(np.float32) for a in ink]
    # Engraved ridgelines derive from the actual retrieved matrices.
    palettes = np.array([[116,149,137],[59,111,113],[25,71,85],[12,36,54]],np.float32)
    layers = []
    for j,a in enumerate(ink):
        layers.append(np.tile(a,(5,11)).astype(np.float32))
    for frame in range(240):
        t = frame/24
        drift = t*.06
        gust = wind[frame]
        rgb = sky.copy()
        # Pigment disk and irregular bands of atmospheric paper.
        sun = (xx-684+1.7*t)**2+(yy-134-1.6*t)**2<69**2
        rgb[sun] = [222,74,41]
        for j in range(4):
            ph = 2*np.pi*(x+.016*t*(j+1))
            offset = int(6+t*(3+8*j))
            ridge = (198+69*j+45*np.sin(ph+j*1.7)+26*np.sin(2*ph+.5*j)
                     +10*np.cos(5*ph+1.7*j)+6*np.sin(8*ph+3*j)
                     +(15+10*gust)*edge[j][xs+offset])
            depth = yy-ridge
            # Print only below the horizon of this layer.
            start = max(0,int(ridge.min())-1)
            dep = depth[start:]
            tex = layers[j][:H-start,offset:offset+W]
            line = np.cos(dep*(.42+.09*j)+tex*.72+np.sin(ph*6+t*.7))
            p = np.clip(.14+tex*.10+.18*(line>.89)+.24*np.exp(-np.maximum(dep,0)/13),0,1)
            fill = palettes[j]+p[:,:,None]*np.array([56,60,43],np.float32)
            np.copyto(rgb[start:],fill,where=(dep>=0)[:,:,None])
        # Windblown flecks, deterministic paths through the foreground.
        for j in range(54):
            u = int((j*239+t*(27+j%7*8))%(W+20))-10
            v = int(210+((j*157)%295)+17*np.sin(t*1.3+.1*j)+gust*9)
            if 0<=u<W-9 and 0<=v<H-2:
                rgb[v:v+1,u:u+2+j%5] = [244,197,126]
        yield (rgb+paper[:,:,None]).clip(0,255).astype(np.uint8)


def render(log,dest):
    ink,effect,wind = scene(log)
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp)/"air.wav"
        effect[:2400] *= np.linspace(0,1,2400)
        effect[-9600:] *= np.linspace(1,0,9600)
        with wave.open(str(audio),"wb") as w:
            w.setparams((1,2,48000,0,"NONE","not compressed"))
            w.writeframes((effect.clip(-1,1)*32767).astype("<i2").tobytes())
        cmd = ["ffmpeg","-v","error","-n","-f","rawvideo","-pixel_format","rgb24",
               "-video_size",f"{W}x{H}","-framerate","24","-i","pipe:0","-i",str(audio),
               "-c:v","libx264","-crf","16","-preset","veryfast","-threads","1",
               "-pix_fmt","yuv420p","-c:a","aac","-movflags","+faststart",str(dest)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
            for image in frames(ink,wind):
                p.stdin.write(image.tobytes())
            p.stdin.close()
            if p.wait():
                raise RuntimeError("video encoder failed")


if __name__=="__main__":
    render(json.loads(Path(sys.argv[1]).read_bytes()),Path(sys.argv[2]))
