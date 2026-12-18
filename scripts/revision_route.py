"""Selective fallback. No neural training or candidate expansion at deployment."""
import json
import sys
from scripts.revision import (np,begin,indicators,update,world,OLD,kernel,perf_counter)


def route(bins,cut,selective=True):
    state = begin(bins)
    w,mask,y,_ = state
    alarm = indicators(state)[:,0]>cut
    for j in (6,14):
        update(state,np.full(len(w),j),bins[:,j])
    pred = w@OLD
    if selective:
        if alarm.any():
            pred[alarm] = kernel(mask[alarm],y[alarm])
    else:
        pred = np.where(alarm[:,None],kernel(mask,y),pred)
    return pred,alarm


def run(cut):
    result = {}
    for i,k in enumerate(("base","rotated","dual","box")):
        truth,bins = world(7300+i,512,k)
        times = [[],[]]
        for j in range(16):
            results = {}
            for mode in (j%2,1-j%2):
                start = perf_counter()
                pred,alarm = route(bins,cut,mode)
                times[mode].append(perf_counter()-start)
                results[mode] = pred
            np.testing.assert_allclose(results[0],results[1],atol=1e-12)
        error = np.sqrt(np.mean((pred[:,16:]-truth[:,16:])**2,axis=1))
        result[k] = dict(error=float(error.mean()),trigger=float(alarm.mean()),
                         median=np.median(np.array(times)[:,1:],axis=1).tolist(),
                         errors=error.tolist())
    return result


if __name__=="__main__":
    with open(sys.argv[1]) as src:
        print(json.dumps(run(json.load(src)["limits"][0]),allow_nan=False))
