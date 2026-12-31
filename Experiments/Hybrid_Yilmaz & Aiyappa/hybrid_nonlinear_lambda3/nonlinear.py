"""Compare two nonlinear models on the same drug pairs as the bin sweep."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
import openpyxl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits
import sampling as h

STRATEGIES = dict(A="Uniform", B="Yılmaz", C="Joint degree matching", D="Hybrid")
PANELS = dict(cres_val="CRESCENDDI validation", random="Random negatives",
              matched="Degree-matched negatives", cres="CRESCENDDI test")
MODELS = ["Quadratic logistic regression", "Histogram gradient boosting"]
INPUTS = ["Degree only", "Degree and common neighbours"]
SCORES = ["Standard", "Node-weighted", "Within-bin", "Node-weighted within-bin"]
KEY = ["Training bins", "Sampling", "Training strength (λ)", "Classifier", "Features", "Population"]
# The 1% blend checks whether the sharp change in the earlier linear
# degree ranking also occurs with curved terms and tree splits.
STRENGTHS = (0.0, 0.01, 0.10)
ROWS_PER_BLOCK = len(STRENGTHS) * len(MODELS) * len(INPUTS) * len(PANELS)


def fit(x, y, w, model, seed):
    # The first columns are the smaller and larger log degrees. Sorting them
    # keeps the prediction unchanged when the two drugs swap places.
    if model == MODELS[0]:
        # With two inputs this adds a², ab and b². Adding common neighbours
        # also allows their effect to depend on either drug's degree.
        poly = PolynomialFeatures(2, include_bias=False)
        scaler = StandardScaler()
        design = scaler.fit_transform(poly.fit_transform(x))
        clf = h.fit_classifier(design, y, w)
        return lambda a: clf.decision_function(scaler.transform(poly.transform(a)))

    # Shallow trees limit the complexity of the degree rules. Fixed rounds
    # keep the training rows identical across the two feature sets.
    clf = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15,
        min_samples_leaf=50, learning_rate=.08, l2_regularization=1.,
        early_stopping=False, random_state=seed)
    clf.fit(x, y, sample_weight=w)
    return clf.decision_function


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


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def reference(root, data, count, pos, draws):
    # Compare the linear baseline only if all graph, panel and sample hashes agree.
    folder = root/"variable"/f"bins_{count:02d}"
    manifest = json.loads((folder/"manifest.json").read_text())
    if manifest["status"] != "complete" or any(
        h.digest(e) != manifest["inputs"][k]["sha256"] for k,e in data.items()):
        raise ValueError("Previous sweep is incomplete or used different data")
    previous = {(r["arm"], int(r["seed"])):r for r in read(folder/"sampling.csv")}
    for arm, seed, neg_hash in draws:
        r = previous[arm, seed]
        if (r["positive_sha256"],r["negative_sha256"]) != (h.digest(pos), neg_hash):
            raise ValueError("Different training pairs in the previous sweep")


def report(out, rows, previous):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in KEY)
        groups.setdefault(key, []).append(row)
    overview = []
    for i,(key, group) in enumerate(groups.items(), 1):
        item = {"Result":f"N{i:03}", **dict(zip(KEY,key)), "Seeds":len(group)}
        for field in list(group[0])[len(KEY)+1:]:
            vals = [r[field] for r in group if r[field] is not None]
            item[field] = statistics.mean(vals) if vals else None
            if field in SCORES:
                item[field+" SD"] = statistics.stdev(vals) if len(vals)>1 else None
                item[field+" mean |AUROC − 0.5|"] = statistics.mean(abs(v-.5) for v in vals) if vals else None
        overview.append(item)
    # The paired differences use the same seeds, labels and evaluation weights.
    changes = []
    for key, group in groups.items():
        if key[4] != INPUTS[1]:
            continue
        base = {r["Seed"]:r for r in groups[key[:4]+(INPUTS[0],key[5])]}
        item = dict(zip(KEY,key))
        del item["Features"]
        for field in SCORES:
            delta = [r[field]-base[r["Seed"]][field] for r in group if r[field] is not None]
            item[field+" gain"] = statistics.mean(delta) if delta else None
            item[field+" gain SD"] = statistics.stdev(delta) if len(delta)>1 else None
        changes.append(item)
    tables = {"evaluation_overview":overview, "common_neighbour_gain":changes}
    if previous:
        old = {}
        for name in ["validation","test"]:
            for r in read(previous/"comparison"/(name+".csv")):
                if r["Retention design"]=="Variable" and "Identity" not in r["Model"]:
                    old[int(r["Training bins"]),r["Strategy"].split()[0],float(r[KEY[2]]),
                        "common" in r["Model"],r["Population"]] = r
        comparison = []
        for r in overview:
            k = (r[KEY[0]],r["Sampling"].split()[0],r[KEY[2]],r["Features"]==INPUTS[1],r["Population"])
            original = old[k]
            if int(original["Runs"]) != r["Seeds"]:
                raise ValueError("Baseline seed count differs")
            item = {f:r[f] for f in ["Result"]+KEY}
            for field in SCORES:
                a = float(original[field]) if original[field] else None
                b = r[field]
                item[field+" linear"] = a
                item[field+" nonlinear"] = b
                item[field+" change in absolute gap"] = None if a is None or b is None else abs(b-.5)-abs(a-.5)
            comparison.append(item)
        tables["linear_comparison"] = comparison
    tables["per_seed"] = rows
    book = openpyxl.Workbook()
    book.remove(book.active)
    for name, table in tables.items():
        h.write(out/(name+".csv"), table)
        sheet = book.create_sheet(name.replace("_"," ").title())
        sheet.append(list(table[0]))
        for r in table:
            sheet.append(list(r.values()))
        sheet.auto_filter.ref = sheet.dimensions
        sheet.freeze_panes = "B2"
        for cell in sheet[1]:
            sheet.column_dimensions[cell.column_letter].width = max(24,len(cell.value)+3)
    book.save(out/"nonlinear_comparison.xlsx")


def run(a):
    data,_ = h.demo() if a.demo else h.load_data(a)
    n = 100 if a.demo else 4267
    blocked = h.validate(data,n,not a.demo)
    out = a.out
    signature = dict(strengths=list(STRENGTHS), models=MODELS, inputs={k:h.digest(e) for k,e in data.items()},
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
    start = time.monotonic()
    for count in (20,30):
        bins,_ = h.degree_bins(d,count)
        ids, groups,_ = h.plan(train,blocked,d,bins,True,0)
        pos = train[ids]
        xp = h.features(pos,d,cn)
        wp = h.weights(pos,n,100)[0]
        y = np.repeat([1,0],len(pos))
        draws = []
        for seed in range(1 if a.pilot else 5):
            for arm, name in STRATEGIES.items():
                path = out/"checkpoints"/f"bins_{count}_{arm}_{seed}.json"
                if not path.exists():
                    print("Training",count,name,seed,flush=True)
                    # Reuse this draw for both classifiers and all three strengths.
                    neg,_,_ = h.draw(arm,seed,groups,blocked,d,len(pos))
                    x = np.vstack((xp,h.features(neg,d,cn)))
                    full = np.concatenate((wp,h.weights(neg,n,100)[0]))
                    block = []
                    for strength in STRENGTHS:
                        w = h.blend(full,strength) if strength else None
                        for model in MODELS:
                            for cols,features in enumerate(INPUTS,2):
                                predict = fit(x[:,:cols],y,w,model,seed)
                                for panel,(xf,yt,wt,cells) in panels.items():
                                    row = dict(zip(KEY,[count,name,strength,model,features,PANELS[panel]]))
                                    row["Seed"] = seed
                                    row.update(evaluate(yt,predict(xf[:,:cols]),wt,cells,signature["minimum"]))
                                    block.append(row)
                    atomic(path,dict(positive=h.digest(pos),negative=h.digest(neg),pairs=len(pos),rows=block))
                saved = json.loads(path.read_text())
                if len(saved["rows"]) != ROWS_PER_BLOCK or saved["positive"] != h.digest(pos):
                    raise ValueError(f"Invalid checkpoint {path}")
                draws.append((arm,seed,saved["negative"]))
                rows.extend(saved["rows"])
        if a.previous:
            reference(a.previous,data,count,pos,draws)
        del groups
    dest = out/"pilot" if a.pilot else out/"comparison"
    dest.mkdir(exist_ok=True)
    report(dest,rows,a.previous if not a.pilot else None)
    print("Complete",len(rows)//len(PANELS),"fits represented in",dest,"elapsed seconds",round(time.monotonic()-start))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data-dir",type=Path,default=Path("/home/renku/work/data"))
    p.add_argument("--files",type=Path,default=Path(__file__).with_name("frozen_r5_files.json"))
    p.add_argument("--previous",type=Path,help="Earlier bin sweep output directory")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--demo",action="store_true")
    args = p.parse_args()
    if args.threads<1 or (args.previous and args.demo):
        p.error("Use positive threads and real data for baseline comparison")
    with threadpool_limits(limits=args.threads):
        run(args)
