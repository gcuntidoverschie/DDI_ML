"""Create full-name reports for five-bin results without fitting any models."""
import argparse
import csv
import itertools
import math
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

STRATEGIES = dict(A="Uniform sampling", B="Yılmaz degree-balanced sampling",
                  C="Joint degree-bin matching", D="Hybrid degree-bin and degree-product sampling")
LEVELS = (0, .01, .025, .05, .10, .15, .20, .25, .50, .75, 1)
MODELS = dict(degree="Degree-only logistic regression",
              identity="Identity-only logistic regression",
              degree_plus_cn="Degree and common-neighbour logistic regression",
              degree_product_log1p="Modified degree-product heuristic",
              common_neighbors="Common-neighbour heuristic")
PANELS = dict(random="Random negatives", matched="Degree-matched negatives",
              cres="CRESCENDDI test", cres_val="CRESCENDDI validation")
EVAL = ["Standard", "Node-weighted", "Within-bin", "Node-weighted within-bin"]
MODES = ("standard", "node_weighted")
NOTES = [
    "R = test, V = validation, H = fixed heuristic, S = test sensitivity. IDs stay fixed after sorting.",
    "Standard and node-weighted AUROC use all comparisons. Both within-bin measures compare pairs in the same joint degree bin.",
    "R, V and H require 20 observations per class per bin. S requires one. Blank means no eligible comparison.",
    "Training strength (λ) ranges from 0 (uniform weights) to 1 (full node weights). Fixed heuristics have no training strength.",
    "Scores are mean AUROCs across the reported runs. Each fixed heuristic is evaluated once per panel.",
    "Shortcut distance is the absolute difference between mean AUROC and 0.5. It can hide cancellation.",
    "Common-neighbour increment is combined minus degree-only mean AUROC, in AUROC units.",
    "The increment is descriptive. Common-neighbour counts can still reflect endpoint degree."
]


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def index(rows, fields):
    result = {}
    for r in rows:
        key = tuple(r[k] for k in fields)
        if key in result:
            raise ValueError(f"Duplicate result {key}")
        result[key] = r
    return result


def collect(source, repaired=None):
    # Join by identifiers rather than row position. The input files use
    # different sort orders for the models, panels and training strengths.
    overall = read(source/"lambda_comparison.csv") + read(source/"lambda_validation.csv")
    for mode, folder in zip(MODES, (source, source/"weighted")):
        for row in read(folder/"heuristics.csv"):
            overall.append(dict(row, strength="", evaluation=mode, runs=1))
    within = read((repaired or source)/"joint5_sensitivity.csv")
    for row in overall + within:
        row["strength"] = float(row["strength"]) if row["strength"] else None
    fields = ["arm","strength","model","panel","evaluation"]
    present = {r["strength"] for r in overall if r["arm"] != "fixed"}
    if present not in (set(LEVELS), {0,.01,.05,.10,.25,.50,1}):
        raise ValueError("Unexpected training strength grid")
    scores = index(overall,fields)
    joint = index(within,fields+["min_per_class"])
    coverage = index(read(source/"joint5_coverage.csv"),["panel","evaluation","min_per_class"])
    result = {}
    # Explicit ordering protects references such as R138 within-bin across reruns.
    for prefix in "RVHS":
        models = list(MODELS)[3:] if prefix=="H" else list(MODELS)[:3]
        panels = ["cres_val"] if prefix=="V" else list(PANELS)[:3]
        combinations = itertools.product([("fixed",None)] if prefix=="H" else
                                         itertools.product(STRATEGIES,LEVELS),models,panels)
        minimum = 1 if prefix=="S" else 20
        for i, ((arm, strength),model,panel) in enumerate(combinations,1):
            # Skip unused strengths after numbering to preserve earlier result IDs.
            if strength is not None and strength not in present:
                continue
            rid = f"{prefix}{i:03d}"
            vals, runs = [], set()
            for mode in MODES:
                key = (arm,strength,model,panel,mode)
                a = scores[key]
                b = joint[key+(str(minimum),)]
                expected = int(coverage[panel,mode,str(minimum)]["eligible_bins"])
                if int(b["eligible_bins"])!=expected or bool(b["within_auc"])!=bool(expected):
                    raise ValueError(f"Coverage mismatch for {rid}. Use the corrected sensitivity CSV with --repaired.")
                runs.update([int(a["runs"]),int(b["runs"])])
                vals.extend([float(a["auroc"]),float(b["within_auc"]) if expected else None])
            if len(runs)!=1 or any(v is not None and not 0<=v<=1 for v in vals):
                raise ValueError(f"Invalid run counts or scores for {rid}")
            result[rid] = [rid,arm,strength,model,panel,minimum,runs.pop(),vals[0],vals[2],vals[1],vals[3]]
    return result


def tables(raw):
    header = ["Result ID","Strategy","Training strength (λ)","Model",
              "Population","Min per class","Runs"] + EVAL
    rows, gaps, gains = [], [], []
    degree = {}
    for rid, data in raw.items():
        _, arm, strength, model, panel, minimum, runs, *values = data
        strategy = STRATEGIES.get(arm,"Fixed heuristic")
        m = MODELS[model]
        p = PANELS[panel]
        meta = [rid,strategy,strength,m,p,minimum,runs]
        rows.append(meta+values)
        key = (rid[0],arm,strength,panel)
        if model in ("degree","identity"):
            gaps.append(meta+[None if x is None else abs(x-.5) for x in values])
        if model=="degree":
            degree[key] = (rid,values)
        if model=="degree_plus_cn":
            ref, base = degree[key]
            gains.append([rid,strategy,strength,ref,p,minimum,runs]+[
                None if x is None or y is None else x-y for x,y in zip(values,base)])
    return {
        "evaluation_overview":(header,[r for r in rows if r[0].startswith("R")]), "validation":(header,[r for r in rows if r[0].startswith("V")]),
        "heuristics":(header,[r for r in rows if r[0].startswith("H")]), "sensitivity":(header,[r for r in rows if r[0].startswith("S")]),
        "shortcut_comparison":(header,gaps),
        "cn_increment_comparison":(header[:3]+["Degree reference ID"]+header[4:],gains)
    }


def sheet(book, title, header, rows):
    ws = book.create_sheet(title)
    ws.append(header)
    for row in rows:
        ws.append(row)
    ws.freeze_panes = "B2"
    ws.sheet_view.showGridLines = False
    ws.auto_filter.ref = ws.dimensions
    ws.row_dimensions[1].height = 33
    for j,h in enumerate(header,1):
        width = max([len(h)]+[len(str(r[j-1] or "")) for r in rows])
        ws.column_dimensions[get_column_letter(j)].width = min(145,max(14,width+5))
    for line in ws:
        for cell in line:
            first = cell.row==1
            color = "123453" if cell.column<8 else "08695F"
            if first or cell.row%2==0:
                cell.fill = PatternFill("solid",fgColor=color if first else "ECF4F6")
            if first:
                cell.font=Font(color="FFFFFF",bold=True)
                cell.alignment=Alignment(vertical="center")
            elif cell.column>=8:
                cell.number_format="0.0000;-0.0000;0.0000"


def generate(source, dest, repaired=None):
    raw = collect(source,repaired)
    folder = dest/"full_names"
    folder.mkdir(parents=True,exist_ok=True)
    book = Workbook()
    book.remove(book.active)
    sheet(book,"Guide",["Key","Meaning"],[(f"Note {i}",v) for i,v in enumerate(NOTES,1)])
    for stem,(header,rows) in tables(raw).items():
        with (folder/f"{stem}_full_names.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        title = stem.replace("_"," ").title()
        sheet(book,title,header,rows)
        with (folder/f"{stem}_full_names.md").open("w",encoding="utf-8") as f:
            print("#",title,"\n",file=f)
            for note in NOTES:
                print("-",note,file=f)
            last = None
            for row in rows:
                if row[1]!=last:
                    last=row[1]
                    print("\n##",last,"\n",file=f)
                    print("| "+" | ".join(header)+" |",file=f)
                    print("|"+"---|"*len(header),file=f)
                print("| "+" | ".join("—" if v is None else f"{v:.4f}" if j>=7 else str(v)
                                      for j,v in enumerate(row))+" |",file=f)
        if stem=="evaluation_overview":
            for j, label in ((3,"Model"),(4,"Population")):
                for name in dict.fromkeys(row[j] for row in rows):
                    sheet(book, name.removesuffix(" logistic regression"),header,[r for r in rows if r[j]==name])
    book.save(folder/"evaluation_overview_full_names.xlsx")
    print("Numbered tables saved in",dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--repaired",type=Path,help="Directory with corrected joint5_sensitivity.csv")
    args=parser.parse_args()
    generate(args.source,args.dest,args.repaired)
