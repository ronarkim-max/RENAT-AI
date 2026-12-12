"""Development only. Run with one BLAS thread. No files, live services or evaluation prompts."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from statistics import median
from time import perf_counter_ns

import numpy as np

from genesis import av_options as net
from scripts import av_options_train as training, av_quartet as score, av_unlisted
from scripts.av_options_eval import coverage, best

SEEDS = (17, 29, 41)
STARTS = (1152, 1408)
COUNT = 128
PERMS = np.array(list(permutations(range(4))))


def triples(x):
    codes = x.reshape(len(x), 9, 3, 4).argmax(-1)
    if not np.array_equal(x, np.eye(4)[codes].reshape(x.shape)):
        raise ValueError("expected one-hot triples")
    return codes


def index(x):
    return triples(x) @ np.array([16, 4, 1])


def fit_lookup(x, unordered):
    """Fit a finite function from shuffled alternatives; no equations, IDs or generator metadata.

    All nine contexts in a work share one assignment. Propagate entries forced
    by every remaining permutation and branch only on unresolved assignments.
    A partial result uses -1 for missing contexts, never a guessed label.
    """
    keys = index(x)
    if unordered.shape != (len(x), 4, 9):
        raise ValueError("expected four alternatives per work")
    choices = unordered[:, PERMS].transpose(0, 1, 3, 2)
    visits = 0

    def solve(table, remaining):
        nonlocal visits
        visits += 1
        if visits > 1024:
            raise ValueError("search budget exceeded")
        while remaining:
            before = (table >= 0).sum()
            left, best_size = [], len(PERMS) + 1
            for i in remaining:
                k, possible = keys[i], choices[i]
                observed = table[k]
                valid = possible[((possible == observed) | (observed < 0)).all((1, 2))]
                if not len(valid):
                    return None
                forced = (valid == valid[0]).all(0)
                table[k] = np.where(forced, valid[0], observed)
                if not forced.all():
                    left.append(i)
                    if len(valid) < best_size:
                        best_size, pivot = len(valid), (k, valid)
            if not left:
                return table
            if before == (table >= 0).sum():
                k, options = pivot
                for branch in options:
                    trial = table.copy()
                    trial[k] = branch
                    result = solve(trial, left)
                    if result is not None:
                        return result
                return None
            remaining = left
        return table

    table = solve(np.full((64, 4), -1, dtype=np.int8), list(range(len(x))))
    if table is None or coverage(table[keys].swapaxes(1, 2), unordered)["complete_sets"] != len(x):
        raise ValueError("no consistent finite function for the observations")
    return table, visits


def metrics(pred, truth, novelty):
    result = {}
    known = (pred >= 0).all((1, 2))
    for name, idx in (("familiar", ~novelty), ("contains_removed", novelty)):
        valid = known & idx
        scores = coverage(pred[valid], truth[valid]) if valid.any() else {}
        result[name] = dict(works=int(idx.sum()), withheld=int((idx & ~known).sum()),
                            complete=scores.get("complete_sets", 0), available=scores.get("available", 0))
    return result


def timed(fn, samples=301):
    for _ in range(15):
        fn()
    times = []
    for _ in range(samples):
        t = perf_counter_ns()
        fn()
        times.append(perf_counter_ns()-t)
    return int(median(times))


def cost(model, x):
    book = net.compile_choices(model)
    codes = triples(x)
    predicted = model.forward(x).argmax(-1)
    np.testing.assert_array_equal(net.predict_codes(book, codes), predicted)
    # Inspect all 64 inputs in mixed positions, including inputs never observed in a split.
    mixed = np.indices((4, 4, 4)).reshape(3, 64).T[(np.arange(64)[:, None]+np.arange(9)) % 64]
    np.testing.assert_array_equal(net.predict_codes(book, mixed),
                                  model.forward(np.eye(4)[mixed].reshape(64, 9, 12)).argmax(-1))
    speeds = {}
    for n in (1, 128):
        batch = codes[:n]
        speeds[n] = dict(dense_ns=timed(lambda: model.forward(np.eye(4)[batch].reshape(n, 9, 12)).argmax(-1)),
                         packed_ns=timed(lambda: net.predict_codes(book, batch)))
    return dict(parameters=sum(w.size for w in model.heads.p.values()),
                bytes=sum(w.nbytes for w in model.heads.p.values()), packed_bytes=len(book),
                packed_sha256=sha256(book).hexdigest(), top1_equal=True, median_per_batch=speeds)


def unlisted(pred, targets):
    """Same cost cap as the development study. Fully observed packets are never called predictions."""
    groups = ("cycle0", "cycle1", "cycle2", "xor", "bounded", "one_change", "independent")
    out = {name: Counter() for name in groups}
    witness = Counter()
    for options, answers in zip(pred, targets):
        for j, (name, target) in enumerate(zip(groups, answers)):
            acquired = []
            def read(pos):
                acquired.append(pos)
                return int(target[pos])
            result = net.resolve(options, read, budget=3)
            if tuple(acquired) != result.observations or len(set(acquired)) != len(acquired):
                raise RuntimeError("unexpected observations")
            out[name]["reads"] += len(acquired)
            if result.answers is None:
                out[name][result.status] += 1
                continue
            unseen = result.answers != -1
            correct = np.array_equal(result.answers[unseen], target[unseen])
            out[name]["correct" if correct else "wrong"] += 1
            if j == 0 and correct:
                # Post-hoc logical counterexample, not an estimate of frequency.
                for i in np.flatnonzero(unseen):
                    altered = target.copy()
                    altered[i] = (int(altered[i]) + 1) % 4
                    check = net.resolve(options, lambda p: int(altered[p]), budget=3)
                    if (check.observations != result.observations
                            or not np.array_equal(result.answers, check.answers) or check.answers[i] == altered[i]):
                        raise RuntimeError("changed a read position")
                    witness["undetected_single_edits"] += 1
                witness["correct_originals"] += 1
    return dict(groups=out, counterexamples=witness)


def run():
    x, y = score.batch(0, score.TRAIN)
    keys = index(x)
    withheld = [16*((c+1) % 4) + 4*c + ((c+2) % 4) for c in range(4)]
    keep = ~np.isin(keys, withheld).any(1)
    if set(keys[keep].ravel()) != set(range(64)) - set(withheld):
        raise ValueError("unexpected training coverage")
    dev = {}
    for material in ("sine", "stroke"):
        data = [av_unlisted.batch(start, COUNT, material) for start in STARTS]
        dx, dy = (np.concatenate(a) for a in zip(*data))
        dev[material] = (dx, dy, np.isin(index(dx), withheld).any(1))
    output = {"train": len(x), "distinct_inputs": len(np.unique(keys)), "removed": withheld,
              "reduced": int(keep.sum()), "starts": STARTS, "count_per_block": COUNT,
              "steps": 1500, "batch": 16, "runs": {}}
    for seed in SEEDS:
        results = output["runs"][seed] = dict(lookup={}, neural={})
        rng = np.random.default_rng(seed)
        shuffle = np.argsort(rng.random((len(y), 4)), axis=1)
        randomized = y[np.arange(len(y))[:, None], shuffle]
        for n in (16, 32, 64, 128, 512):
            start = perf_counter_ns()
            table, visits = fit_lookup(x[:n], randomized[:n])
            info = results["lookup"][n] = dict(contexts=int((table >= 0).all(1).sum()), visits=visits,
                                                fit_ns=perf_counter_ns()-start)
            for material, (dx, dy, novel) in dev.items():
                info[material] = metrics(table[index(dx)].swapaxes(1, 2), dy[:, :4], novel)
        matched = rng.choice(len(y), keep.sum(), replace=False)
        for name, part in (("full", np.arange(len(y))), ("without_four", np.flatnonzero(keep)),
                           ("same_count", np.sort(matched))):
            model = net.Options(seed)
            train_x, train_y = x[part], y[part]
            info = results["neural"][name] = dict(contexts=len(np.unique(index(train_x))))
            start = perf_counter_ns()
            for _ in range(1500):
                training.update(model, train_x, train_y, seed, recipe="pit")
            info.update(train_ns=perf_counter_ns()-start, weight_sha256=model.heads.param_hash())
            for material, (dx, dy, novel) in dev.items():
                pred = model.forward(dx).argmax(-1)
                info[material] = metrics(pred, dy[:, :4], novel)
                if name == "full" and material == "sine":
                    info["active"] = unlisted(pred, dy)
                    info["budget_two"] = best(pred, dy[:, :4], 0, 2, False)
                    info["cost"] = cost(model, dx)
    return output


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
