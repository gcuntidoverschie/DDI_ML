"""Seven training bin counts with a fixed five-bin evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import hybrid_controls as h

BINS = (1, 5, 10, 15, 20, 30, 40)
LEVELS = (0., .01, .05, .10, .25, .50, 1.)


def prepare(a):
    data, _ = h.demo() if a.demo else h.load_data(a)
    n = 100 if a.demo else a.nodes
    blocked = h.validate(data, n, not (a.demo or a.custom))
    train = data["train"]
    d = h.degree(train,n)
    shared = np.ones(len(train),dtype=bool)
    rows = []
    for count in BINS:
        bins, _ = h.degree_bins(d,count)
        ids, groups, coverage = h.plan(train,blocked,d,bins,True,a.subset_seed)
        # Every subset of a feasible selection is also feasible. Intersect
        # the actual row IDs so all seven fits can use identical positives.
        mask = np.zeros(len(train),dtype=bool)
        mask[ids] = True
        shared &= mask
        rows.append(dict(training_bins=count, occupied_bins=len(np.unique(bins)),
                         total=len(train), variable_retained=len(ids),
                         variable_share=len(ids)/len(train), requested_cells=len(coverage),
                         shortage_cells=sum(r["dropped"]>0 for r in coverage),
                         saturated_cells=sum(len(pool)==quota for pool,quota in groups),
                         sampled_cells=len(groups)))
        del groups
    if not shared.any() and a.design!="variable":
        raise ValueError("The seven training subsets have no common positives")
    for row in rows:
        row.update(fixed_retained=int(shared.sum()), fixed_share=shared.mean())
    fingerprint = dict(inputs={k:h.digest(v) for k,v in data.items()},
                       common=h.digest(train[shared]), levels=LEVELS, bins=BINS,
                       options={k:str(v) for k,v in vars(a).items() if k not in ("resume","out")},
                       versions=[np.__version__,h.sklearn.__version__,h.scipy.__version__],
                       code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                             (Path(__file__),Path(h.__file__),Path(__file__).with_name("numbered_reports.py"))})
    return np.flatnonzero(shared), rows, json.dumps(fingerprint,sort_keys=True,indent=2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--design",choices=["variable","fixed","both"],default="both")
    p.add_argument("--data-dir",type=Path,default=Path("/home/renku/work/data"))
    p.add_argument("--files",type=Path,default=Path(__file__).with_name("frozen_r5_files.json"))
    p.add_argument("--nodes",type=int,default=4267)
    p.add_argument("--seeds",type=int,nargs="+",default=list(range(5)))
    p.add_argument("--subset-seed",type=int,default=0)
    p.add_argument("--demo",action="store_true")
    p.add_argument("--custom",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--save-negatives",action="store_true")
    a=p.parse_args()
    if min(a.seeds+[a.subset_seed])<0 or len(set(a.seeds))!=len(a.seeds):
        p.error("Use distinct nonnegative seeds")
    if a.out.exists() and not a.resume:
        p.error("Choose a fresh directory or use --resume")
    shared, rows, signature = prepare(a)
    a.out.mkdir(parents=True,exist_ok=True)
    marker=a.out/"sweep.json"
    if a.resume:
        if marker.read_text()!=signature:
            p.error("Inputs, settings, versions or source changed. Choose a fresh directory.")
    else:
        marker.write_text(signature)
    h.write(a.out/"retention.csv",rows)
    designs=["variable","fixed"] if a.design=="both" else [a.design]
    for design in designs:
        for count in BINS:
            folder=a.out/design/f"bins_{count:02d}"
            if folder.exists():
                if not a.resume:
                    raise FileExistsError(folder)
                # Move an interrupted run aside so its rows cannot be appended twice.
                m=folder/"manifest.json"
                if m.exists() and json.loads(m.read_text()).get("status")=="complete":
                    print("Already complete",folder,flush=True)
                    continue
                import time
                folder.rename(folder.with_name(folder.name+f"_partial_{time.time_ns()}"))
            print("Starting",design,count,flush=True)
            config=argparse.Namespace(**vars(a))
            config.out,config.n_bins,config.allow_partial,config.indices=folder,count,True,None
            h.run(config,shared if design=="fixed" else None,LEVELS)
    from sweep_reports import combine
    combine(a.out,designs,BINS)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
