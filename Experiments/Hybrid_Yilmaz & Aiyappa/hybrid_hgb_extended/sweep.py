import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import sampling as h

def evaluate(y, s, w, cells, minimum):
    # Keep the old minimum of 20 positives AND 20 negatives per cell.
    # A blank result means no comparable cell, never an assumed AUROC of .5.
    valid = [(lo, hi, ix) for lo, hi, ix in cells
             if min(y[ix].sum(), len(ix)-y[ix].sum()) >= minimum]
    summaries = []
    h.joint_score(valid, y, s, w, [], summaries)
    vals = [h.joint_auc(y, s, weight)[0] for weight in (np.ones(len(y)), w)]
    vals += [r["within_auc"] for r in summaries]
    return dict(zip(SCORES, vals), **{
        "Mean absolute within-cell gap": summaries[0]["mean_abs_gap"],
        "Weighted mean absolute within-cell gap": summaries[1]["mean_abs_gap"],
        "Positive coverage": summaries[0]["positive_coverage"],
        "Negative coverage": summaries[0]["negative_coverage"],
        "Eligible cells": len(valid)})


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=float))
    tmp.replace(path)


STRATEGIES = dict(A="Uniform", B="Yılmaz", C="Joint degree matching", D="Hybrid")
PANELS = dict(cres_val="CRESCENDDI validation", random="Random negatives",
              matched="Degree-matched negatives", cres="CRESCENDDI test")
SCORES = ["Standard", "Node-weighted", "Within-bin", "Node-weighted within-bin"]
from itertools import product
from reports import report

GRID = list(product([7,15,31,63], [20,50,200], [0,1,10], [.04,.08]))
LEVELS = [0., .01, .1]
BINS = [20,30]
SEEDS = list(range(5))
FEATURES = {2:"Degree only",3:"Degree and common neighbours"}
STAGES = [80,150]


def model(setting, seed, rounds):
    leaves, minimum, penalty, rate = setting
    return HistGradientBoostingClassifier(max_iter=rounds, max_leaf_nodes=leaves,
        min_samples_leaf=minimum, learning_rate=rate, l2_regularization=penalty,
        early_stopping=False, random_state=seed)


def predict_stages(x,y,w,setting,seed,test):
    # The first 80 trees form the shorter model. Copy the scores before
    # the remaining trees update them. No validation labels enter training.
    tree = model(setting,seed,150).fit(x,y,sample_weight=w)
    return {i:v.ravel().copy() for i,v in enumerate(tree.staged_decision_function(test),1)
            if i in STAGES}


def run(a):
    start = time.monotonic()
    data,_ = h.demo() if a.demo else h.load_data(a)
    n = 100 if a.demo else 4267
    blocked = h.validate(data,n,not a.demo)
    out = a.out
    # The small demo covers every sampler, strength and feature set.
    grid = [(15,50,1,.08),(63,20,0,.04)] if a.demo else GRID
    seeds = [0,1] if a.demo else SEEDS
    total = len(grid)*len(seeds)*len(STRATEGIES)*len(FEATURES)*len(BINS)*len(LEVELS)
    signature = dict(strengths=LEVELS, grid=[list(g) for g in grid], rounds=STAGES, seeds=seeds, training_bins=BINS, evaluation_bins=5, features=list(FEATURES.values()), early_stopping=False, inputs={k:h.digest(e) for k,e in data.items()},
        versions=[np.__version__,h.scipy.__version__,h.sklearn.__version__],
        source=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (__file__,h.__file__)],
        demo=a.demo, minimum=1 if a.demo else 20)
    marker = out/"experiment.json"
    if marker.exists():
        if json.loads(marker.read_text()) != signature:
            raise ValueError("Code, data or versions changed. Choose a new output directory.")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty output folder")
    (out/"checkpoints").mkdir(parents=True, exist_ok=True)
    atomic(marker, signature)
    train = data["train"]
    d = h.degree(train,n)
    cn = h.common_counts(train,n)
    eval_bins,_ = h.degree_bins(d,5)
    panels = {}
    cache = {}
    for panel in PANELS:
        label = "val" if panel=="cres_val" else "test"
        keys = (label,panel)
        for k in keys:
            if k not in cache:
                cache[k] = h.weights(data[k],n,100)[0]
        edges = np.vstack([data[k] for k in keys])
        panels[panel] = (h.features(edges,d,cn), np.repeat([1,0],[len(data[k]) for k in keys]),
                         np.concatenate([cache[k] for k in keys]),h.joint_cells(edges,eval_bins))
    rows = []
    if a.previous:
        old = json.loads((a.previous/'experiment.json').read_text())
        if old['inputs'] != signature['inputs']:
            raise ValueError("Previous frozen data differ")
    # Predict duplicate feature vectors once, then restore the original
    # ordering and multiplicity before applying the four evaluation rules.
    test = np.vstack([v[0] for v in panels.values()])
    queries = {k:np.unique(test[:,:k],axis=0,return_inverse=True) for k in FEATURES}
    for count in BINS:
        bins,_ = h.degree_bins(d,count)
        ids,groups,_ = h.plan(train,blocked,d,bins,True,0)
        pos = train[ids]
        xp = h.features(pos,d,cn)
        wp = h.weights(pos,n,100)[0]
        y = np.repeat([1,0],len(pos))
        for seed,arm in product(seeds,STRATEGIES):
            neg,_,_ = h.draw(arm,seed,groups,blocked,d,len(pos))
            hashes = dict(positive=h.digest(pos),negative=h.digest(neg))
            if a.previous:
                prior = json.loads((a.previous/'checkpoints'/f'bins_{count}_{arm}_{seed}.json').read_text())
                if any(prior[k]!=v for k,v in hashes.items()):
                    raise ValueError(f"Different training pairs for {arm} seed {seed}")
            x = np.vstack((xp,h.features(neg,d,cn)))
            full = np.concatenate((wp,h.weights(neg,n,100)[0]))
            # One draw is shared across both feature sets and every model setting.
            weights = {v:h.blend(full,v) if v else None for v in LEVELS}
            for strength,cols,setting in product(LEVELS,FEATURES,grid):
                unique,index = queries[cols]
                name = f"{count}_{cols}_{arm}_{seed}_{strength}_{'_'.join(map(str,setting))}"
                path = out/'checkpoints'/(name+'.json')
                if not path.exists():
                    print(f"Fit {len(rows)//8+1}/{total}  {name}",flush=True)
                    predictions = predict_stages(x[:,:cols],y,weights[strength],setting,seed,unique)
                    block = []
                    for rounds in STAGES:
                        scores = predictions[rounds][index.ravel()]
                        offset = 0
                        for panel,(_,yt,wt,cells) in panels.items():
                            score = scores[offset:offset+len(yt)]
                            offset += len(yt)
                            result = evaluate(yt,score,wt,cells,signature['minimum'])
                            block.append(dict(Sampling=STRATEGIES[arm],Seed=seed,Iterations=rounds,
                                Population=PANELS[panel], **{'Training strength (λ)':strength,
                                'Maximum leaves':setting[0],'Minimum leaf samples':setting[1],
                                'L2 penalty':setting[2],'Training bins':count,
                                'Features':FEATURES[cols],'Learning rate':setting[3]},**result))
                    atomic(path,dict(**hashes,name=name,rows=block))
                saved = json.loads(path.read_text())
                if saved['name']!=name or len(saved['rows'])!=8 or any(saved[k]!=v for k,v in hashes.items()):
                    raise ValueError(f"Checkpoint mismatch at {path}")
                rows.extend(saved['rows'])
        del groups
    if len(rows)!=total*8:
        raise ValueError("Incomplete sweep")
    report(out/'comparison',rows,SCORES)
    print(f'Complete: {total} fits, {total*2} configurations with seeds. Reports saved in',
          out/'comparison','elapsed seconds',round(time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,default=Path('/home/renku/work/data'))
    p.add_argument('--files',type=Path,default=Path(__file__).with_name('frozen_r5_files.json'))
    p.add_argument('--previous',type=Path)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--demo',action='store_true')
    args=p.parse_args()
    if args.threads<1 or (args.demo and args.previous):
        p.error("Use positive threads and omit --previous in demo mode")
    with threadpool_limits(limits=args.threads):
        run(args)
