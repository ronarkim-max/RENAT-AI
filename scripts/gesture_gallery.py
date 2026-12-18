"""Silent generative light studies. One inverse update from measured images."""
from pathlib import Path
import json
import sys
import subprocess
from time import perf_counter
from scipy.ndimage import gaussian_filter
from scripts.gesture_latent import np,train,observe,transfer,parse,FPS,N,KEY,NEW

ROOT = Path(__file__).resolve().parents[1]/"research/genesis/operator-2026-12-17"
PALETTE = np.array([[1.65,.57,.21],[.25,1.15,1.44],[1.25,.87,1.55]],np.float32)


def geometry(k,t,count,phase=0.):
    a = 2*np.pi*t/12
    u = np.linspace(0,2*np.pi,count,endpoint=False)[None,:]
    v = np.linspace(-1,1,36)[:,None]
    if k==0:
        theta = u+v*.18+.27*np.sin(3*u-a)
        r = .71+.21*np.cos(5*u+v*2.3+2*a)+.04*v
        x,y,z = r*np.cos(theta),r*np.sin(theta),.32*np.sin(5*u+v*2.3+2*a)
    elif k==1:
        theta = 2*u+.37*v+.2*np.sin(3*u-a)
        r = .66+.28*np.cos(3*u+v*1.6+a)
        x,y,z = r*np.cos(theta),r*np.sin(theta),.32*np.sin(3*u+v*1.6+a)
    else:
        theta = u+.17*v
        r = .68+.16*np.cos(7*u+v*2-a)+.12*np.cos(2*u+2*a)
        x,y,z = r*np.cos(theta),r*np.sin(theta),.28*np.cos(4*u-3*v+a)
    tilt = .46+.36*np.sin(a+.7*k)
    y,z = np.cos(tilt)*y-np.sin(tilt)*z,np.sin(tilt)*y+np.cos(tilt)*z
    b = a*(1 if k!=1 else -1)+k*.85+phase
    xx,yy = x*np.cos(b)-y*np.sin(b),x*np.sin(b)+y*np.cos(b)
    light = (.3+.7*np.cos(2*u+.8*v-a)**4)*np.exp(1.7*z)*(.75+.25*np.cos(13*v))
    return xx/(1-.17*z),yy/(1-.17*z),light


def ink(k,t,command,n,phase=0.):
    x,y,w = geometry(k,t,2*n,phase)
    # Different spatial responses and changing projection. No target data here.
    scale = .224+.213*command**(.68+.32*k)
    px = ((.5+x*scale)*n).ravel()
    py = ((.5+y*scale)*n).ravel()
    ix,iy = np.floor(px).astype(int),np.floor(py).astype(int)
    fx,fy = px-ix,py-iy
    plane = np.zeros(n*n)
    for i,j,g in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)):
        addr = (iy+j).clip(0,n-1)*n+(ix+i).clip(0,n-1)
        plane += np.bincount(addr,weights=g*w.ravel(),minlength=n*n)
    field = plane.reshape(n,n).astype(np.float32)*(n/384)**.65
    sharp = gaussian_filter(field,.55)
    glow = gaussian_filter(field,max(1,n/90))
    return sharp*.97+glow*.29


def radius(image,r2):
    lum = 1-np.exp(-image)
    return float(np.sqrt((lum*r2).sum()/max(1e-9,lum.sum())))


def radii(k,seq,n=112):
    u = (np.arange(n)+.5)/n-.5
    r2 = u[:,None]**2+u[None,:]**2
    return np.array([radius(ink(k,i/FPS,v,n),r2) for i,v in enumerate(seq)])


def rmse(a,b):
    return float(np.mean((a-b)**2)**.5)


def evaluate(root):
    start = perf_counter()
    net = train()
    raw = parse((root/"parsed.txt").read_text(encoding="utf8"))
    split = parse((root/"factored.txt").read_text(encoding="utf8"),True)
    out = dict(initial=raw,factored=split,targets=KEY+NEW,training=perf_counter()-start,
               weights={k:v.tolist() for k,v in net.p.items()},variants={})
    # Fixed spatial design range in normalized screen units.
    for mode,codes in (("initial",raw),("factored",split)):
        rows = []
        for k,code in enumerate(codes[:3]):
            source,pred,math = observe(net,k)
            goal = .155+.141*transfer(source,KEY[k])
            wanted = .155+.141*transfer(pred,code)
            command = transfer(pred,code)
            before = radii(k,command)
            after = np.clip(command+5*(wanted-before),0,1)
            measured = radii(k,after)
            rows.append(dict(code=code,neural=rmse(source,pred),math=rmse(source,math),
                             before=rmse(before,goal),after=rmse(measured,goal),
                             to_interpreted=rmse(measured,wanted),source=source.tolist(),
                             control=after.tolist(),rendered=measured.tolist()))
        out["variants"][mode] = rows
    return out


def render(rows,dest):
    n = 384
    h = 480
    u = (np.arange(n)+.5)/n-.5
    r2 = u[:,None]**2+u[None,:]**2
    base = np.zeros((h,3*n,3),np.float32)+[5,9,16]
    base[38:422] += np.tile(np.exp(-7*r2)[:,:,None]*[4,8,11],(1,3,1))
    base = base.astype(np.float32)
    cmd = ["ffmpeg","-v","error","-n","-f","rawvideo","-pixel_format","rgb24",
           "-video_size","1152x480","-framerate",str(FPS),"-i","pipe:0","-an",
           "-c:v","libx264","-crf","15","-preset","veryfast","-threads","1",
           "-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(N):
            img = base.copy()
            for k,row in enumerate(rows):
                phase = row["phase"][i] if "phase" in row else 0.
                f = ink(k,i/FPS,row["control"][i],n,phase)
                col = PALETTE[k]
                crop = img[38:422,k*n:(k+1)*n]
                crop += 245*(1-np.exp(-f[:,:,None]*col))
                # The small pair of light marks shows the input opening.
                center = k*n+n//2
                dx = round(13+68*row["source"][i])
                img[445:446,center-84:center+85] = [35,49,60]
                img[443:448,center-1:center+1] = [84,94,99]
                for j in (center-dx,center+dx):
                    img[442:449,j-1:j+2] = [239,233,212]
                img[27:29,center-8:center+8] = col*112
            proc.stdin.write(img.clip(0,255).astype(np.uint8).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encode failed")


if __name__=="__main__":
    if len(sys.argv)==1:
        print(json.dumps(evaluate(ROOT),allow_nan=False))
    else:
        render(json.loads(Path(sys.argv[1]).read_bytes())["variants"][sys.argv[2]],Path(sys.argv[3]))
