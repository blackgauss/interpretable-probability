"""Run in the completed study directory."""
from fractions import Fraction
from itertools import permutations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read(case, name):
    return json.loads(Path(case, name + ".json").read_text())

def p(x):
    return float(Fraction(x))

def graph(m):
    blocks = [tuple(sorted(g)) for g in m["groups"]]
    return sorted(blocks), {frozenset((blocks[a], blocks[b])) for a,b in m["edges"]}

def recovery(m,t):
    if "original_fields" in t:
        return None,None
    ok = graph(m)==graph(t) and [m["k"]]*len(m["groups"])==t["k"]
    nodes = {n["name"]:n for n in m["nodes"]}
    if t["xor"]:
        ok &= m["selected"]=="triple" and any(
            set([n["name"]]+n["parents"])=={f"x{i}" for i in t["xor"]}
            for n in nodes.values())
    elif not t["groups"]:
        ok &= m["selected"]=="independent"
    for i in t["shared"]:
        ok &= set(nodes[f"x{i}"]["parents"])=={"h0","h1"}
    if not ok or not t["groups"]:
        return ok,None
    errors=[]
    for g in m["groups"]:
        def err(perm):
            for i in g:
                j=t["original_columns"][i]
                c=t["original_emission_strengths"][j]
                for a,row in zip(perm,nodes[f"x{i}"]["rows"]):
                    hit = a if len(perm)==2 else a==j%3
                    yield abs(p(row[1-t["flip"][i]])-(1+c*(2*hit-1))/2)
        errors.extend(min((list(err(z)) for z in permutations(range(m["k"]))),key=sum))
    return True,np.mean(errors)

gallery=Path("gallery")
gallery.mkdir(exist_ok=True)
rows=[]
subjects=[]
rng=np.random.default_rng(410)
for path in sorted(Path().glob("*/report.json")):
    case=path.parent.name
    r,m,t,a=[read(case,key) for key in ["report","model","truth","diagnostic"]]
    key=m["selected"]
    scores=r["scores"]
    ok,mae=recovery(m,t)
    diff=np.subtract(scores["observed"]["loss"],scores[key]["loss"])
    by=pd.Series(diff).groupby(r["ids"]).mean()
    if case.startswith("har"):
        subjects.append(by)
    y=np.loadtxt(path.parent/"test.txt")[:,-1]
    pred=abs(y-np.sqrt(scores[key]["masked"]))
    bins=np.minimum(9,(pred*10).astype(int))
    ece=abs(pd.Series(pred-y).groupby(bins).sum()).sum()/len(y)
    lo,hi=np.quantile(rng.choice(by.values,(2000,len(by))).mean(1),[.025,.975])
    stats=dict(case=case,model=key,h=len(m["groups"]),k=m["k"] if m["groups"] else 0,
               recovered=ok,emission_mae=mae,nll=scores[key]["nll"],brier=scores[key]["brier"],
               ece=ece,gain=by.mean(),low=lo,high=hi,optimizer_range=np.ptp(a["fixed_structure"]),
               oracle=(a["oracle"] or [None])[0],tight=r["candidates"][r["tight"]]["selected"],
               drift=m["drift"],settled=m["settled"],seconds=r["elapsed"],candidates=len(r["candidates"]))
    stats.update({k:v["nll"] for k,v in scores.items()})
    rows.append(stats)
df=pd.DataFrame(rows).set_index("case")
df.to_csv("results.csv",float_format="%.8g")
print(df.iloc[:,:6])
by=pd.concat(subjects,axis=1).mean(axis=1)
print("HAR paired",by.mean(),np.quantile(rng.choice(by.values,(10000,len(by))).mean(1),[.025,.975]))
print(df.filter(regex="^har",axis=0).mean(numeric_only=True))
ink,teal,rust="#183449","#00887c","#cb5a32"
plt.rcParams.update({"figure.facecolor":"#faf9f4","axes.facecolor":"#faf9f4","text.color":ink,"axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False})
def save(name,title):
    plt.suptitle(title,fontsize=16,fontweight="bold")
    plt.tight_layout(pad=1.6)
    plt.savefig(gallery/(name+".png"),dpi=145)
    plt.close()

def draw(ax,m):
    ax.axis("off")
    groups=m["groups"]
    for a,b in m["edges"]:
        ax.annotate("",xy=(0,b),xytext=(0,a),arrowprops=dict(arrowstyle="-",lw=2,color=ink,connectionstyle="arc3,rad=-.18"))
    for i,g in enumerate(groups):
        ax.scatter(0,i,s=850,color=teal,zorder=3)
        ax.text(0,i,f"H{i}",color="white",ha="center",va="center")
        ax.text(.16,i,"  ".join(f"x{j}" for j in sorted(g)),va="center")
    ax.set(xlim=(-.2,1.3),ylim=(len(groups)-.5,-.5))

for c in ["tree1","tree2","groups1"]:
    r,m,t=[read(c,k) for k in ["report","model","truth"]]
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,k,label in zip(axes[0],["correlation","residual"],["Observed correlation","Largest cross minor • absolute"]):
        im=ax.imshow(r[k],cmap="RdBu_r" if k=="correlation" else "magma",vmin=-1 if k=="correlation" else 0)
        fig.colorbar(im,ax=ax,shrink=.75)
        ax.set_title(label)
    ax=axes[0,2]
    best=sorted(r["candidates"],key=lambda v:v["val_nll"])[:6]
    ax.barh([z["selected"] for z in best],[z["val_nll"] for z in best],color=[teal if z["selected"]==m["selected"] else "#98aab5" for z in best])
    ax.set_xlim(best[0]["val_nll"]-.003,best[-1]["val_nll"]+.002)
    ax.invert_yaxis()
    ax.set_title("Validation loss • selected in teal")
    for ax,z,label in zip(axes[1],[r["candidates"][3],m,t],["Local proposal","Selected • "+m["selected"],"Truth revealed after fitting"]):
        draw(ax,z)
        ax.set_title(label)
    save(c,c+"   /   Anonymous binary inputs · tree proposals · hidden labels interchangeable")

m,t=[read("har1",k) for k in ["model","truth"]]
fig,(ax,b,c)=plt.subplots(1,3,figsize=(13,5))
laws=np.zeros((8,4))
for n in m["nodes"][1:]:
    i=int(n["name"][1:])
    laws[t["original_columns"][i]]=[p(row[1-t["flip"][i]]) for row in n["rows"]]
ax.imshow(laws,cmap="BuGn",vmin=0,vmax=1,aspect="auto")
for (i,j),v in np.ndenumerate(laws):
    ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if v>.6 else ink)
ax.set_yticks(range(8),t["original_fields"])
ax.set_xticks(range(4))
ax.set_title("P(above median | state)")
post=json.loads(Path("har1/proof.log").read_text().splitlines()[2])["answers"][0]
b.bar(np.arange(4)-.17,list(map(p,m["nodes"][0]["rows"][0])),.34,color=ink,label="Prior")
b.bar(np.arange(4)+.17,list(map(p,post)),.34,color=teal,label="High gyro Z")
b.set_xticks(range(4))
b.set_title("State probabilities")
b.legend()
c.barh(by.index.astype(str),by,color=[teal if v>0 else rust for v in by])
c.axvline(0,color=ink)
c.set_title("Gain over observed tree")
c.set_xlabel("Nats per bit • three fits averaged")
c.set_ylabel("Unseen subject")
save("sensor","Phone motion   /   Eight thresholded signals · four inferred states in fit 1")
fig,(ax,b)=plt.subplots(1,2,figsize=(11,4))
width=[16,32,64,128]
for i,w in enumerate(width):
    case="wide"+str(w)
    z=json.loads(Path(case,"proof.log").read_text().splitlines()[0])["observed"]
    ax.bar(i-.17,len(read(case,"model")["nodes"]),.34,color=ink,label="Entire model" if not i else None)
    ax.bar(i+.17,int(z["nodes"]),.34,color=teal,label="Compiled query" if not i else None)
ax.set_xticks(range(4),width)
ax.set_title("Nodes used for P(x1 | x0)")
ax.legend()
b.plot(width,[df.loc["wide"+str(w),"seconds"] for w in width],"o-",color=teal)
b.set_title("Discovery and scoring • seconds")
b.set_xticks(width)
save("scale","Sparse binary trees   /   Observed width · four candidate families")

# Small independent check. Enumerate only the four latent assignments.
from itertools import product
r=read("overlap1","report")
t=read("overlap1","truth")
obs=np.loadtxt("overlap1/test.txt")[:,1:].astype(int)
child=t["shared"][0]
witness=[child]+[g[0] for g in t["groups"]]
def predictions(candidate):
    joint=np.zeros(len(obs))
    triple=0.
    for h in product(range(2),repeat=2):
        row=dict(zip(["h0","h1"],h))
        mass=1.
        laws={}
        for n in candidate["nodes"]:
            idx=0
            for parent in n["parents"]:
                idx=2*idx+row[parent]
            q=p(n["rows"][idx][1])
            name=n["name"]
            if name in row:
                mass*=q if row[name] else 1-q
            else:
                laws[int(name[1:])]=q
        triple+=mass*np.prod([2*laws[i]-1 for i in witness])
        prob=np.array([laws[i] for i in range(obs.shape[1])])
        joint+=mass*np.where(obs,prob,1-prob).prod(1)
    assert np.max(abs(-np.log(joint)/obs.shape[1]-r["scores"][candidate["selected"]]["loss"]))<1e-10
    return triple

labels=["tetrad","shared"]
values=[predictions(next(z for z in r["candidates"] if z["selected"]==k)) for k in labels]
values.append(np.prod(2*obs[:,witness]-1,axis=1).mean())
fig,(a,b)=plt.subplots(1,2,figsize=(10,4))
a.bar(["Tree","Shared child","Test data"],values,color=[ink,teal,rust])
a.set_title("Mean sign product • "+", ".join(f"x{i}" for i in witness))
a.axhline(0,color=ink,lw=.8)
b.bar(["Tree","Shared child"],[r["scores"][k]["nll"] for k in labels],color=[ink,teal])
b.set_title("Test loss • nats per measurement")
save("overlap","Overlap   /   Third-order dependence · witness chosen after truth reveal")
Path("gallery/index.html").write_text('<title>Factor discovery</title>'+''.join(f'<img style="width:100%;max-width:1300px" src="{q.name}">' for q in sorted(gallery.glob("*.png"))))
