"""Run after saving the recursive example JSON lines."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path = Path(sys.argv[1])
runs = [json.loads(line) for line in path.read_text().splitlines()]
rows = []
for run in runs:
    selected = run["all"][run["index"]]
    methods = {z["name"]: z["test"] for z in run["all"]}
    rows.append(dict(case=run["case"], seed=run["seed"], selected=selected["name"],
                     recovered=selected["recovered"], test=selected["test"],
                     brier=selected["brier"], active=run["trace"][-1]["active"],
                     cold_us=run["cold_us"], reuse_us=run["trace"][-1]["reuse_us"],
                     **{k: methods.get(k) for k in ["observed","flat2","flat3","flat4","tetrad","hard","oracle"]}))
with path.with_suffix(".csv").open("w") as file:
    out = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
ink, teal, orange = "#193548", "#008679", "#d36235"
plt.rcParams.update({"figure.facecolor":"#faf9f4","axes.facecolor":"#faf9f4",
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.titleweight":"bold","text.color":ink})
def diagram(ax,z):
    groups = z["groups"]
    top = [i for i,g in enumerate(groups) if not g]
    lower = [i for i,g in enumerate(groups) if g]
    def xs(ids):
        return np.linspace(0.12,0.88,len(ids)) if len(ids)>1 else [.5]
    coords = {i:(x,.75) for i,x in zip(top,xs(top))}
    if top:
        lower.sort(key=lambda j: next(a for a,b in z["edges"] if b==j))
    coords.update({i:(x,.36) for i,x in zip(lower,xs(lower))})
    for a,b in z["edges"]:
        ax.annotate("",xy=coords[b],xytext=coords[a],arrowprops=dict(arrowstyle="-",lw=1.8,color=ink,connectionstyle="arc3,rad=-.34" if not top and b-a>1 else "arc3,rad=0"))
    for i,(x,y) in coords.items():
        ax.scatter(x,y,s=740,color=orange if i in top else teal,zorder=4)
        ax.text(x,y,f"H{i}",ha="center",va="center",color="white",zorder=5)
        if groups[i]:
            ax.text(x,y-.16," ".join(map(str,sorted(groups[i]))),ha="center",fontsize=9)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
fig,axes = plt.subplots(2,3,figsize=(13,6))
for row,run in zip(axes,[runs[0],runs[3]]):
    opts = run["all"]
    for ax,z,name in zip(row,[opts[3],opts[run["index"]],opts[-1]],["Initial contraction","Selected by validation","Truth revealed"]):
        diagram(ax,z)
        ax.set_title(f'{run["case"]}  /  {name}',fontsize=11)
fig.suptitle("Hidden separators in orange   •   Anonymous binary inputs below each leaf",fontsize=16,weight="bold")
plt.tight_layout()
plt.savefig(path.with_suffix(".png"),dpi=150)
fig,(a,b)=plt.subplots(1,2,figsize=(12,4))
for i,case in enumerate(dict.fromkeys(r["case"] for r in rows)):
    subset=[r for r in rows if r["case"]==case]
    for j,(m,color) in enumerate(zip(["tetrad","test","hard"],[ink,teal,orange])):
        vals=[r[m]-r["oracle"] for r in subset if r[m] is not None]
        if vals:
            a.scatter(np.full(len(vals),i+(j-1)*.18),vals,color=color,label=["One level","Selected","Hard"][j] if i==0 else None)
a.legend()
a.set_xticks(range(5),["Balanced","Weak","Noise","Branch","Nuisance"])
a.set_title("Test loss above oracle fit • nats per bit")
a.axhline(0,color="gray",lw=1)
for i,run in enumerate(runs[:3]):
    b.plot(range(6),[t["active"] for t in run["trace"]],"o-",label=run["seed"])
b.set_xticks(range(6),["Null","Six","Level 2","Beam 1","Beam 2","All"])
b.set_title("Active candidates • balanced")
b.legend()
plt.tight_layout()
plt.savefig(path.with_name("beam.png"),dpi=150)
