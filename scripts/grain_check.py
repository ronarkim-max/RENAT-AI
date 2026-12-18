"""Post-hoc ablations. Reuse frozen towers, compare int8 and paired lookup."""
from pathlib import Path
from scripts.grain_relay import np,json,sys,normalize,restore,panels,unit,metric
from scripts.grain_library import generate,select,bank,S


def pack(log):
    packed = []
    for row in log["runs"]:
        if row["source"]!="hand":
            continue
        for model in row["weights"]:
            fields = {}
            for k,w in model.items():
                w = np.array(w)
                scale = float(np.max(abs(w)))/127 or 1.
                fields[k] = dict(scale=scale,q=np.rint(w/scale).astype(np.int8).tolist())
            packed.append(fields)
    return packed


def unpack(packed):
    weights = [{k:(np.array(v["q"])*v["scale"]).tolist() for k,v in w.items()} for w in packed]
    return [restore(dict(weights=weights[i:i+2])) for i in range(0,len(weights),2)]


def representations(pairs,x,y):
    a = np.column_stack([unit(m.forward(x)[1]) for m,_ in pairs])
    b = np.column_stack([unit(m.forward(y)[1]) for _,m in pairs])
    return a,b


def assess(data,log,library):
    models = [restore(m) for m in log["runs"] if m["source"]=="hand"]
    quant = unpack(pack(log))
    x,ys,_ = generate()
    x = normalize(x,data["hand"][:80])
    ref = panels()[:80]
    rows = []
    rng = np.random.default_rng(6123)
    for y,original in zip(ys,library):
        y = normalize(y,ref)
        a,b = representations(models,x,y)
        p,_ = select(bank(a),b[:S])
        assert metric(p,b[S:])==original["latent"]["adaptive"]
        order = rng.permutation(S)
        picked = (unit(p)@unit(b[S:][order]).T).argmax(1)
        np.testing.assert_array_equal(order[picked],original["latent"]["picks"])
        aq,bq = representations(quant,x,y)
        pq,_ = select(bank(aq),bq[:S])
        # Quantize the actual message as well as the stored network.
        ai,bi = [np.rint(v*127).astype(np.int8).astype(float)/127 for v in (aq,bq)]
        pi,_ = select(bank(ai),bi[:S])
        shuffled,_ = select(bank(a),b[:S][order])
        # Swap channels rather than examples: disrupt learned receiver coordinates.
        wrong = np.roll(b[S:].reshape(S,3,6),1,axis=2).reshape(S,-1)
        hits = np.array(original["latent"]["adaptive"]["ranks"])==1
        raw = np.array(original["raw"]["adaptive"]["ranks"])==1
        rows.append(dict(quantized=metric(pq,bq[S:]),message=metric(pi,bi[S:]),
                         shuffled=metric(shuffled,b[S:]),
                         channels=metric(p,wrong),wins=int((hits&~raw).sum()),
                         losses=int((raw&~hits).sum())))
    return rows


if __name__=="__main__":
    root = Path(sys.argv[1])
    with np.load(root/"grain.npz",allow_pickle=False) as data:
        print(json.dumps(assess(data,json.loads((root/"bridge.json").read_bytes()),
                                json.loads((root/"library.json").read_bytes())),allow_nan=False))
