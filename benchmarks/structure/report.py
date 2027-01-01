"""Optional figures and cross-run assertions. Pass a completed experiment directory."""
import json
import re
import sys
from pathlib import Path
from fractions import Fraction
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

d=Path(sys.argv[1])
def records(path):
    return [json.loads(line) for line in (d/path).read_text().splitlines()]

def load(path):
    return json.loads((d/path).read_text())

ink,teal,rust,gray="#17384b","#047d70","#c25a2b","#71899a"
plt.rcParams.update({"figure.facecolor":"#fcfaf6","axes.facecolor":"#fcfaf6",
                     "text.color":ink,"axes.labelcolor":ink,"axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"font.size":10})
def save(name,title):
    plt.suptitle(title,fontsize=16,fontweight="bold")
    plt.tight_layout(pad=1.8)
    plt.savefig(d/(name+".png"),dpi=145)
    plt.close()

def csv(name,rows):
    frame=pd.DataFrame(rows)
    frame.to_csv(d/(name+".csv"),index=False,float_format="%.9g")
    return frame

a,b=[pd.read_csv(d/f/"results.csv").set_index("case") for f in ("base","new")]
assert len(a)==len(b)==34 and a.model.equals(b.model)
for k in ["nll","brier"]:
    np.testing.assert_allclose(a[k],b[k],atol=1e-8,rtol=0)
for case in a.index:
    assert load(f"base/{case}/model.json")==load(f"new/{case}/model.json")
for path in (d/"base").glob("*/proof.json"):
    assert load(path)["conditionals"]==load(d/"new"/path.parent.name/"proof.json")["conditionals"]

runs=records("scale/runs.jsonl")
assert len(runs)==100 and runs.pop()=={"refused":"width","width":1025}
rss=list(map(int,re.findall("rss_kb=(\\d+)",(d/"scale/runs.log").read_text())))
assert len(rss)==34
for j,x in enumerate(runs):
    proof=load("scale/w{width}-n{n}-s{seed}.proof".format(**x))
    stats=proof["proofs"][0]["plan"]["observed"]
    x.update(stats,rss_kib=rss[j//3],**x.pop("counts"))
    assert len(x.pop("trace")["trials"])==4
raw=csv("timings",runs)
summary=[]
for (w,n),group in raw.groupby(["width","n"]):
    first=group.drop_duplicates("seed")
    assert len(first)==3
    summary.append(dict(width=w,rows=n,seeds=len(first),recovered=int(first.correct.sum()),
        peak_kib=group.rss_kib.max(),live=group.nodes.median(),
        largest=group.largest_table.max(),proof=group.proof_bytes.median(),
        search=group.propose.median(),fit=group.fit.median(),total=group.total.median(),
        fastest=group.total.min(),slowest=group.total.max(),loss=group.nll.mean()))
s=csv("scaling",summary)
print(s.to_string(index=False))
wide=s[s.rows==2000]
fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(13,4.6))
ax.plot(wide.width,wide.total,"o-",color=ink,label="Through proof replay")
ax.fill_between(wide.width,wide.fastest,wide.slowest,color=ink,alpha=.11)
ax.plot(wide.width,wide.fit,".-",color=teal,label="Through validation")
ax.set_title("Seconds • median and range")
ax.legend(frameon=False)
bx.plot(wide.width,wide.peak_kib/1024,"o-",color=teal)
bx.set_title("Peak memory • MiB")
for axis in (ax,bx):
    axis.set_xlabel("Measured bits · 2,000 training rows")
    axis.set_xticks([0,256,512,768,1024])
cx.plot(wide.width,wide.width*1.25,"o-",color=ink,label="All fitted nodes")
cx.plot(wide.width,wide.live,"o-",color=rust,label="Live nodes")
cx.set_yscale("log")
cx.legend(frameon=False)
cx.set_title("Nodes for P(x1 | x0) • log scale")
cx.set_xlabel("Measured bits")
save("scaling","Sparse tree discovery   /   Four proposals · three seeds · three timings each")

matched=[]
for path in sorted((d/"matched").glob("*/report.json")):
    mode,width,rep=path.parent.name.split("-")
    z=load(path)
    matched.append(dict(mode=mode,width=int(width),rep=rep,seconds=z["elapsed"],
                        rss=int((path.parent/"time").read_text().split()[0])))
matched=csv("matched-runs",matched)
print(matched.groupby(["width","mode"]).seconds.agg(["min","median","max"]))

p=records("policies3.jsonl")
csv("multiplicity",p[-3:])
for row in p[:-3]:
    t=row.pop("trace")
    row.update(cold=t["cold_us"],reuse=t["reuse_us"],hits=t["hits"],
        refused=sum("preflight_refusal" in v for v in t["trials"]))
policies=csv("policies",p[:-3])
assert len(policies)==75
print(policies.groupby("policy").agg({"cold":"median","reuse":"median","hits":"sum","execution_refusal":"count","refused":"sum"}))
upd=records("updates.jsonl")
u=pd.DataFrame([dict(targets=len(x["outputs"])-1,**x) for x in upd if "outputs" in x])
fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(13,4.6))
for j,(targets,g) in enumerate(u[u.n==1000].groupby("targets")):
    vals=g[["cold_us","warm_us","cached_joint_us"]].median()/1000
    ax.bar(np.arange(3)+.36*j,vals,width=.34,color=[teal,ink][j],label=f"{targets} target(s)")
ax.set_xticks([.18,1.18,2.18],["Rebuild","Plan","Joint"])
ax.set_title("1,000 updates • ms")
ax.set_yscale("log")
ax.legend(frameon=False)
labels=["open","local4","pair","broad","broad128"]
labels2=["Open","Local 4","Pair 40","Four 40","Four 128"]
count=policies.groupby("policy").execution_refusal.count().loc[labels]
bx.barh(labels2,15-count,color=teal)
bx.barh(labels2,count,left=15-count,color=rust)
bx.set_title("Verified vs refused • 15 fits")
bx.set_xticks([0,5,10,15])
bx.set_xlabel("Orange = final planner refused")
for j,key in enumerate(["cold","reuse"]):
    v=policies.groupby("policy")[key].median().loc[labels]/1000
    cx.barh(np.arange(5)+j*.35,v,height=.33,color=[ink,teal][j],label=["Cold","Session"][j])
cx.set_yticks(np.arange(5)+.17,labels2)
cx.set_xscale("log")
cx.set_title("Selection • median ms")
cx.legend(frameon=False,loc="lower right",bbox_to_anchor=(1,1.13),ncol=2,fontsize=8)
save("cost","Compiler and fit reuse   ·   Matched validation scores")

fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.7))
har=[]
for i in [1,2,3]:
    fit=load(f"new/har{i}/fit.out")
    tree=fit["tree"]
    har.append(dict(split=i,model=fit["winner"],nll=fit["latent_nll"],depth=tree["chosen"],
                    brier=fit["tree_brier"],first=fit["first_p"]))
    v=[z["mean"] for z in tree["comparisons"]]
    color=[ink,teal,rust][i-1]
    ax.plot(range(len(v)),v,color=color,label=f"Split {i}")
    ax.scatter(tree["chosen"],v[tree["chosen"]],s=95,color=color)
ax.set_xticks(range(4))
ax.set_title("Validation Brier • dots mark selection")
ax.set_xlabel("Depth of tree predicting last bit")
ax.legend(frameon=False)
print(csv("client",har))
tree=load("new/har1/quotient.model")
values=[float(Fraction(row[1])) for row in tree["nodes"][1]["rows"]]
mass=[float(Fraction(v)) for v in tree["nodes"][0]["rows"][0]]
bx.bar(np.arange(len(mass))-.18,mass,.36,color=ink,label="Training mass")
bx.bar(np.arange(len(mass))+.18,values,.36,color=teal,label="P(last bit = 1 | block)")
bx.set_xticks(range(len(mass)))
bx.set_xlabel("Selected block in split 1")
bx.set_ylim(0,1.22)
bx.set_yticks([0,.25,.5,.75,1])
bx.set_title("Conditional laws • exact in artifact")
bx.legend(frameon=False,ncol=2,fontsize=9)
save("routing","Supervised phone signal prediction   /   Seven input bits · no activity labels")

pages=[
 ("recursive","Discovering internal separators"),
 ("beam","Competing explanations and search breadth"),
 ("new/gallery/tree2","When validation adds an unnecessary factor"),
 ("new/gallery/overlap","A higher-order relation"),
 ("new/gallery/stress","When observations cannot distinguish explanations"),
 ("new/gallery/sequences","Transfer across temporal laws"),
 ("new/gallery/sensor","The full latent bank on unseen subjects"),
 ("routing","The second client predicts a withheld signal"),
 ("scaling","Scaling with width"),
 ("cost","Shape estimates and actual execution")]
with (d/"index.html").open("w") as out:
    print('<!doctype html><meta charset=utf-8><title>Learning structure</title><style>body{font:18px system-ui;color:#17384b;background:#fcfaf6;margin:4% auto;max-width:1150px}img{width:100%}h2{margin-top:3em}</style><h1>Learning structure from anonymous measurements</h1><p>Binary observations · three confirmation seeds · exact inference on frozen diagrams. The planted graphs are evaluation data. Phone states have no verified semantic labels.</p>',file=out)
    for item,title in pages:
        assert (d/(item+".png")).exists()
        print(f'<h2>{title}</h2><img src="{item}.png" alt="{title}">',file=out)
