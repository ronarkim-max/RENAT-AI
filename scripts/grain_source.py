"""Local-only nonmusical noise textures. No waveform export."""
from scripts.binding_clap import np,Path,SHA,REV,hashlib,json,perf_counter,sys


def parameters():
    return np.random.default_rng(28001).uniform(-1,1,(128,2))


def friction(idx,uv,shift):
    rng = np.random.default_rng(28100+idx)
    n = 480000
    white = rng.laplace(size=n) if shift else rng.normal(size=n)
    freq = np.fft.rfftfreq(n,1/48000)
    cutoff = 2000*3**uv[0]
    filt = (1-np.exp(-(freq/130)**2))/np.sqrt(1+(freq/cutoff)**6)
    if shift:
        filt *= 1+.20*np.sin(freq/350)
    y = np.fft.irfft(np.fft.rfft(white)*filt)
    m = 221 if shift else 181
    knots = np.interp(np.arange(n),np.linspace(0,n,m),rng.normal(size=m))
    y *= np.exp((.59+.47*uv[1])*knots.clip(-2,2))
    return (.045*y/np.sqrt(np.mean(y*y))).astype(np.float32)


def explicit(x):
    p = abs(np.fft.rfft(x))**2
    bands = np.geomspace(150,18000,11)
    features = [np.log(p[int(a*10):int(b*10)].mean()+1e-9) for a,b in zip(bands,bands[1:])]
    env = np.sqrt(np.mean(x.reshape(-1,480)**2,1))
    return np.r_[features,np.quantile(env,[.05,.25,.5,.75,.95]),np.std(np.log(env+1e-8))]


def extract(model,dest):
    tic = perf_counter()
    if json.loads((model/"REVISION.json").read_bytes())["commit"]!=REV:
        raise ValueError("revision mismatch")
    with (model/"model.safetensors").open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("checkpoint mismatch")
    import torch
    from transformers import ClapModel,ClapProcessor
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(28000)
    np.random.seed(28000)
    net = ClapModel.from_pretrained(str(model),local_files_only=True,use_safetensors=True).eval()
    proc = ClapProcessor.from_pretrained(str(model),local_files_only=True)
    loaded = perf_counter()-tic
    pooled,projected,hand = [],[],[]
    start = perf_counter()
    with torch.inference_mode():
        for i,uv in enumerate(parameters()):
            x = friction(i,uv,i>=104)
            hand.append(explicit(x))
            inputs = proc(audio=[x],sampling_rate=48000,return_tensors="pt")
            h = net.audio_model(**inputs).pooler_output
            p = torch.nn.functional.normalize(net.audio_projection(h),dim=-1)
            if i==0:
                torch.testing.assert_close(p,net.get_audio_features(**inputs).pooler_output)
            pooled.append(h[0].numpy().copy())
            projected.append(p[0].numpy().copy())
            if i%32==0:
                print(i,flush=True)
    np.savez(dest,pooled=pooled,projected=projected,hand=hand,loaded=loaded,
             seconds=perf_counter()-start)


if __name__=="__main__":
    extract(Path(sys.argv[1]),Path(sys.argv[2]))
