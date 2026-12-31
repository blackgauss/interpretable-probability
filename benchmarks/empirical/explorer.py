"""Build a self-contained, aggregate-only explanation for a saved wine model."""

import json
import subprocess
import tempfile
from fractions import Fraction as Q
from pathlib import Path

cli = "target/release/iprob-tabular"
folder = Path("benchmarks/learning/cache/Wine0")
names = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
cuts = []
with tempfile.TemporaryDirectory() as tmp:
    for depth in range(6):
        dest = Path(tmp) / str(depth)
        info = json.loads(
            subprocess.check_output(
                [cli, "simplify", folder / "model6.json", str(depth), dest]
            )
        )
        ev = json.loads(
            subprocess.check_output([cli, "explain", dest, folder / "test.csv", "0"])
        )["evidence"]
        paths = []
        for c in ev["components"]:
            checks = [
                [
                    names[s["column"]],
                    float(Q(s["value"])),
                    s["operator"],
                    float(Q(s["threshold"])),
                ]
                for s in c["path"]
            ]
            paths.append([checks, int(c["sum"][1]), c["n"]])
        p = Q(ev["prediction"][1])
        assert sum(Q(y, n) for _, y, n in paths) / 6 == p
        cuts.append([info["model"]["leaves"], str(p), float(p), paths])
page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wine • evidence explorer</title>
<style>
body{background:#f1f5f6;color:#17314a;font:16px/1.5 system-ui;margin:4% auto;width:min(93%,900px)}
h1{font: bold 2.2rem/1.2 Georgia;margin:0}small{color:#425e74}section{background:white;border-radius:12px;padding:22px;margin:18px 0}
input{width:100%;accent-color:#007965}output,b{color:#006857}output{font-size:1.45rem;font-weight:700}
details{border-bottom:1px solid #dce5ea;padding:12px 0}summary{cursor:pointer}
.line{display:grid;grid-template-columns:1fr 3fr 1fr;gap:.7em;align-items:center}
.track{height:14px;background:#e8f1f1;border-radius:3px}.bar{height:100%;background:#087c70;border-radius:3px}
ul{font-size:15px;color:#355165}li{padding:3px}strong{font-weight:500}a{color:#006857}
</style>
<small>IPROB &nbsp; / &nbsp; UCI RED WINE &nbsp; / &nbsp; FIRST HELD-OUT ROW, FOLD 1</small>
<h1>What changes when the trees get shorter?</h1>
<p>The wine scored at least 6. The model only saw its measurements. Move the depth slider to see which training groups supported its estimate.</p>
<section>
<label for="depth">Maximum depth &nbsp; <b id="d"></b></label><input type="range" id="depth" min="0" max="5" step="1" value="5">
<output id="prob"></output> predicted chance of quality ≥ 6 <br><small id="note"></small>
</section>
<section><b>Positive wines among all matching training rows</b><br>
<small>Expand a tree to inspect the actual comparisons. Each tree receives one sixth of the weight.</small>
<div id="groups"></div></section>
<small>Thresholds are displayed as decimals. The mean is computed as an exact fraction. Training groups can overlap. These estimates describe associations. Pruning can change the answer. Data from <a href="https://doi.org/10.24432/C56S3T">Cortez et al.</a></small>
<script>
const cuts=PAYLOAD;
const el=id=>document.getElementById(id);
function draw(){
 const depth=el('depth').value,[leaves,exact,p,trees]=cuts[depth];
 el('d').textContent=depth;
 el('prob').textContent=(100*p).toFixed(2)+'%';
 el('note').textContent=leaves+' leaves across the six trees   ·   Exact estimate '+exact;
 el('groups').innerHTML=trees.map(([steps,y,n],j)=>{
 let ratio=(100*y/n).toFixed(1)+'%';
 return '<details><summary>Tree '+(j+1)+' · '+steps.length+' tests<div class="line"><strong>'+y+'/'+n+'</strong><div class="track"><div class="bar" style="width:'+ratio+'"></div></div><b>'+ratio+'</b></div></summary><ul>'+
 (steps.length?steps.map(([key,x,op,t])=>'<li>'+key+' &nbsp; '+x+' '+(op==='>'?'&gt;':'≤')+' '+t+'</li>').join(''):'<li>All training wines</li>')+'</ul></details>';
 }).join('');
}
el('depth').oninput=draw;draw();
</script></html>"""
Path(__file__).with_name("wine.html").write_text(
    page.replace("PAYLOAD", json.dumps(cuts))
)
