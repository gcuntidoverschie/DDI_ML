"""Combine completed training-bin experiments into one descriptive workbook."""
import csv
import json
from collections import defaultdict
from statistics import mean
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Font, PatternFill
from numbered_reports import STRATEGIES, read, sheet


def combine(root, designs, counts):
    book=Workbook()
    book.remove(book.active)
    sheet(book,"Guide",["Topic","Interpretation"],[
        ["Training bins","One bin removes joint quotas. The five evaluation bins and 50-bin reference stay fixed."],
        ["Variable","Each grid retains as many positive training pairs as its quotas permit."],
        ["Fixed","All grids use the intersection of the seven feasible positive subsets."],
        ["Validation","Review validation and retention before examining test outcomes. The test panels are exploratory."],
        ["Test","Mean AUROC across seeds. Within-bin results require 20 examples per class. Blank means unavailable."],
        ["Heatmaps","CRESCENDDI test, standard evaluation. Darker shading indicates a larger value within each block."],
        ["Shortcut gap","Absolute distance of mean AUROC from 0.5. Smaller values can still conceal cancellation."],
        ["Reference TV","Weighted joint degree mismatch on a shared 50-bin grid. Lower means closer alignment."],
        ["ESS","Effective sample size as a fraction of retained examples in that class."],
        ["IDs","The prefix identifies design and bin count. The final ID retains the original configuration number."],
    ])
    results=defaultdict(list)
    maps=defaultdict(dict)
    design_hash=None
    panels=None
    for design in designs:
        for count in counts:
            folder=root/design/f"bins_{count:02d}"
            meta=json.loads((folder/"manifest.json").read_text())
            if meta["status"]!="complete" or meta["retention_design"]!=design:
                raise ValueError(f"Incomplete or incorrect run in {folder}")
            if panels is None:
                panels=meta["panels"]
            if meta["panels"]!=panels:
                raise ValueError("Evaluation pairs changed between grids")
            if design=="fixed":
                design_hash=design_hash or meta["positive_sha256"]
                if design_hash!=meta["positive_sha256"]:
                    raise ValueError("Fixed training positives changed")
            cov=read(folder/"coverage.csv")
            active=[r for r in cov if int(r["retained"])]
            saturated=sum(int(r["retained"])==int(r["available"]) for r in active)
            prefix=[design.title(),count,meta["occupied_bins"],meta["retained"],meta["retained_fraction"]]
            results["Retention"].append(prefix+[len(active),saturated,saturated/len(active)])
            for row in read(folder/"training_profiles.csv"):
                results["Degree profiles"].append(prefix+[row["subset"],int(row["pairs"]),int(row["drugs"]),
                    *[float(row[k]) if row[k] else None for k in ("lower_mean","higher_mean")]])
            grouped=defaultdict(list)
            for row in read(folder/"lambda_balance.csv"):
                grouped[STRATEGIES[row["arm"]],float(row["strength"])].append(row)
            for (strategy,level), records in grouped.items():
                keys=["reference_tv","endpoint_tv","joint_bin_tv","degree_ks","product_ks","positive_share","negative_share"]
                metrics=[mean(float(r[k]) for r in records) for k in keys]
                results["Balance"].append(prefix+[strategy,level]+metrics)
                for label,value in zip(["Reference TV","Positive ESS","Negative ESS"],[metrics[0],*metrics[-2:]]):
                    maps[label,design,strategy][count,level]=value
            for stem,title in [("validation","Validation"),("evaluation_overview","Test"),
                               ("sensitivity","Sensitivity"),("heuristics","Heuristics"),
                               ("shortcut_comparison","Shortcut gaps"),("cn_increment_comparison","CN increment")]:
                path=folder/"numbered_reports"/"full_names"/(stem+"_full_names.csv")
                for row in read(path):
                    tag=f"{design.title()}-{count:02d}-"
                    rid=row["Result ID"]
                    level=float(row["Training strength (λ)"]) if row["Training strength (λ)"] else None
                    scores=[float(row[k]) if row[k] else None for k in (
                        "Standard","Node-weighted","Within-bin","Node-weighted within-bin")]
                    model=row["Model"] if "Model" in row else tag+row["Degree reference ID"]
                    results[title].append([tag+rid,*prefix[:2],row["Strategy"],level,model,row["Population"],
                        int(row["Min per class"]),int(row["Runs"]),*scores])
                    if title=="Test" and row["Population"]=="CRESCENDDI test":
                        label={"Degree-only logistic regression":"Degree gap",
                               "Identity-only logistic regression":"Identity gap",
                               "Degree and common-neighbour logistic regression":"Combined AUROC"}[model]
                        maps[label,design,row["Strategy"]][count,level]=(
                            scores[0] if label=="Combined AUROC" else abs(scores[0]-.5))
    base=["Retention design","Training bins","Occupied bins","Retained per class","Retained fraction"]
    headers={"Retention":base+["Active cells","Saturated cells","Saturated fraction"],
             "Degree profiles":base+["Subset","Pairs","Distinct drugs","Mean lower degree","Mean higher degree"],
             "Balance":base+["Strategy","Training strength (λ)","Reference TV","Endpoint TV","Own-grid TV",
                             "Degree KS","Degree-product KS","Positive ESS share","Negative ESS share"]}
    dest=root/"comparison"
    dest.mkdir(exist_ok=True)
    for name,rows in results.items():
        header=headers.get(name,["Result ID","Retention design","Training bins","Strategy","Training strength (λ)",
              "Degree reference ID" if name=="CN increment" else "Model","Population","Minimum per class",
              "Runs","Standard","Node-weighted","Within-bin","Node-weighted within-bin"])
        with (dest/(name.lower().replace(" ","_")+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        sheet(book,name,header,rows)
        ws=book[name]
        for row in ws.iter_rows(min_row=2):
            for c in row:
                if isinstance(c.value,int):
                    c.number_format="0"
                elif isinstance(c.value,float):
                    c.number_format="0.0000"
    heat=book.create_sheet("Heatmaps")
    heat.freeze_panes="B2"
    heat.column_dimensions["A"].width=21
    for (label,design,strategy),values in sorted(maps.items()):
        levels=sorted({k[1] for k in values})
        heat.append([f"{label}  |  {design.title()} retention  |  {strategy}"])
        heat.merge_cells(start_row=heat.max_row,end_row=heat.max_row,start_column=1,end_column=len(levels)+1)
        cell=heat.cell(heat.max_row,1)
        cell.fill=PatternFill("solid",fgColor="123453")
        cell.font=Font(bold=True,color="FFFFFF")
        heat.append(["Training bins"]+[f"λ = {x:g}" for x in levels])
        start=heat.max_row+1
        for count in counts:
            heat.append([count]+[values[count,l] for l in levels])
            for cell in heat[heat.max_row][1:]:
                cell.number_format="0.0000"
        heat.conditional_formatting.add(f"B{start}:{cell.coordinate}",
            ColorScaleRule(start_type="min",start_color="EFF6F8",end_type="max",end_color="49BBAF"))
        heat.append([""])
    book.save(dest/"training_bin_comparison.xlsx")
