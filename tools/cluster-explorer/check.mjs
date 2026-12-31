// Run interaction handlers and check displayed connected components against Rust.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const html=fs.readFileSync(new URL('../../docs/cluster/explorer.html',import.meta.url),'utf8');
const code=html.split('<script>')[1].split('</script>')[0];
const context=new Proxy({}, {get:(target,key)=>target[key]??(()=>{})});
const fields=Object.fromEntries([...html.matchAll(/id="(\w+)"/g)].map(([,id])=>[id,{
  value:id==='b'?12:0,
  getContext:()=>context, getBoundingClientRect:()=>({left:0,top:0,width:1100,height:1100}),
  replaceChildren(...children){this.options=children;this.value=0}
}]));
const sandbox=vm.createContext({document:{getElementById:id=>fields[id]},Option:class{},assert,console,clearInterval(){},setInterval(fn){fn()}});
vm.runInContext(code+`
for(let h=0;h<fits.length;h++){
  el("dataset").value=h;el("dataset").onchange();
  console.log(data.status,data.selected,data.candidates.length);
  for(const [i,c] of data.candidates.entries()){
    el("choice").value=i;el("choice").onchange();
    if(c.family===null)continue;
    const joins=data.families[c.family].joins.filter(e=>e[3]<data.minimum||c.cut===null||e[2]<c.cut);
    const normalized=labels=>labels.map(x=>labels.indexOf(x));
    assert.deepEqual(normalized(components(joins)),normalized(c.labels));
  }
  for(const [i,f] of data.families.entries()){
    el("family").value=i;el("family").onchange();
    for(const n of [0,50,f.joins.length]){
      el("scale").value=n;el("scale").oninput();
      assert.match(el("stats").textContent,new RegExp((points.length-n)+" groups"));
    }
  }
  el("play").onclick();
  for(const i of el("view").options.keys()){el("view").value=i;el("view").onchange()}
  el("axes").checked=true;el("axes").onchange();
  el("links").checked=true;el("links").onchange();
  const [x,y]=points[10];cv.onclick({clientX:x,clientY:y});cv.onclick({clientX:x,clientY:y});
  assert.match(el("pair").innerHTML,/100.0%/);
  el("reset").onclick();
}
`,sandbox);
