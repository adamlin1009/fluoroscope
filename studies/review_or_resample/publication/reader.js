"use strict";
const $ = (id) => document.getElementById(id);
const label = (id) => $(id).selectedOptions[0].textContent;
const fixed = (v, d=1, sign=false) => {
  if(v==null || !Number.isFinite(v)) return "—";
  const a=Math.abs(v).toFixed(d);
  return (Number(a)===0?"":v<0?"−":sign?"+":"")+a;
};
const fmt = r => r==null ? "—" : fixed(r[0],2,true)+" ["+fixed(r[1],2)+", "+fixed(r[2],2)+"]";
const names = {
  review:"Review on splits",sample6:"Three more samples",writer3:"Keep three",stop5:"Stop at three matching",
  fresh_gemma:"Ask Gemma on splits",gemma_alone:"Gemma alone",
  fresh_panel:"Unaided panel on splits",one_expert:"Ask Phi on splits",always_review:"Always review",
  random:"Random review",panel_alone:"Only panel",expert_alone:"Only Phi",writer1:"One writer sample",
  value:"Review value",risk:"Error risk",disagreement:"Split first",confidence:"Log confidence"
};
function line(parent,tag,value,cls) {
  const x=document.createElement(tag);
  if(cls) x.className=cls;
  x.textContent=value;
  parent.appendChild(x);
  return x;
}
function row(body,title,fields,focus) {
  const tr=line(body,"tr","",focus?"focus":"");
  line(tr,"th",title).scope="row";
  for(const v of fields)line(tr,"td",v);
}
function selection(prefix) {return $(prefix+"task").value+"/"+$(prefix+"writer").value}
function price(id,left,right,a,b){
  const percent=Number($(id+"loss").value), k=percent/100;
  $(id+"pct").textContent=percent+"%";
  $(id+"loss").setAttribute("aria-valuetext",percent+"% of one wrong decision");
  const gain=b[1]-a[1]+k*(b[2]-a[2]);
  const node=$(id+"impact");
  node.replaceChildren();
  line(node,"strong",names[left]+" compared with "+names[right].toLowerCase()+". ");
  if(Math.abs(gain)<.005) {
    line(node,"span","The difference is smaller than 0.005 loss units.");
  } else {
    line(node,"span",fixed(Math.abs(gain),2)+(gain>0?" fewer":" more")+" loss units.");
  }
  const zero=(a[1]-b[1])/(b[2]-a[2]);
  if(zero>1e-8&&zero<1-1e-8) {
    line(node,"span"," The preference reverses at "+fixed(zero*100,1)+"%.");
  }
}
function decision(){
  const selected=selection("a");
  const view=dataset.decisions[selected];
  const ref=$("aref").value;
  const x=$("asummary");
  x.replaceChildren();
  line(x,"span",ref==="sample6"&&selected==="five_task/equal_writers"?"Primary comparison":"Secondary comparison","tag");
  line(x,"div",fmt(view.arms[ref])+" pp","big");
  line(x,"small","Correct yield for review on splits minus "+names[ref].toLowerCase()+
       ". Of all starts, "+fixed(view.split)+"% split and "+fixed(100-view.valid)+"% lack a verdict.");
  price("a","review",ref,view.raw.review,view.raw[ref]);
  const table=$("apolicies");
  table.replaceChildren();
  for(const [k,v] of Object.entries(view.raw)){
    row(table,names[k],[...v.slice(0,3).map(n=>fixed(n)),fixed(v[3],2),fixed(v[5],0),fixed(v[4],3)],
        k==="review"||k===ref);
  }
}
function allocation(){
  const selected=selection("b"), quota=$("brate").value;
  const group=dataset.transfer[selected];
  const r=group.budget[quota];
  const d=$("bsummary");
  d.replaceChildren();
  line(d,"span",quota==="10"&&selected==="new/olmo"?"Primary comparison":"Secondary comparison","tag");
  line(d,"div",fmt(r.delta)+" pp","big");
  line(d,"small","Value minus risk on correct yield. At the corresponding matched spend, "
       +(r.equal===null?"estimates are unavailable.": "the paired difference is "+fmt(r.equal)+" pp.")+
       " An oracle that sees outcomes could gain "+fixed(r.oracle?.[0],2,true)+" pp over stopping.");
  price("b","value","risk",r.out.value,r.out.risk);
  const table=$("btable");
  table.replaceChildren();
  for(const k of ["value","risk","disagreement","confidence","random"]){
    const v=r.out[k];
    row(table,names[k],[...v.slice(0,3).map(n=>fixed(n)),fixed(v[3],3),fmt(v[4])],k==="value"||k==="risk");
  }
  $("trace-title").textContent=label("bwriter")+" · "+label("btask");
  const box=$("trace");
  box.replaceChildren();
  for(const p of ["","unanimous_"]){
    for(const n of ["value","risk"]){
      const a=group.trace[n];
      row(box,names[n]+(p?" · unanimous":" · all"),["corrected","spoiled","lost","net"].map(
          k=>fixed(a[p+k],2,k==="net")),false);
    }
  }
}
function attach(prefix, keys, fn){
  for(const key of Object.keys(keys))$(prefix+key).addEventListener("change",fn);
  $(prefix+"loss").addEventListener("input",fn);
  $(prefix+"reset").addEventListener("click",()=>{
    $(prefix+"loss").value="100";
    for(const [key,val] of Object.entries(keys))$(prefix+key).value=val;
    fn();
  });
  fn();
}
attach("a",{task:"five_task",writer:"equal_writers",ref:"sample6"},decision);
attach("b",{task:"new",writer:"olmo",rate:"10"},allocation);

function assignments(grid) {
  const votes = (a,b,c) => {
    const triple = [grid[a],grid[3+b],grid[6+c]];
    const status = triple.includes(-1)?2:(triple[0]+triple[1]+triple[2] >= 2?0:1);
    return {triple,status,order:[a+1,b+1,c+1]};
  };
  return {
    review:[votes(0,1,2),votes(0,2,1),votes(1,0,2),votes(1,2,0),votes(2,0,1),votes(2,1,0)],
    shared:[votes(0,0,0),votes(1,1,1),votes(2,2,2)]
  };
}
function example(){
  let grid = [];
  const ids = Array.from("ABC").flatMap(r=>[1,2,3].map(j=>r+j));
  const wording = ["Correct","Wrong","Defer"];
  function fill(){
    grid.forEach((v,i)=>{
      const b=$("toy"+ids[i]);
      b.textContent=["Missing","No","Yes"][v+1];
      b.setAttribute("aria-label","Reader "+ids[i][0]+", draft "+ids[i][1]+", "+b.textContent+". Click to change.");
      b.dataset.value=String(v);
    });
    const data = assignments(grid);
    const list=$("outcomes");
    list.replaceChildren();
    for(const v of data.review){
      row(list,v.order.join(" · "),[v.triple.map(z=>["–","N","Y"][z+1]).join(" "),wording[v.status]],false);
    }
    const out=$("toyresult");
    out.replaceChildren();
    for(const [name,ways] of [["Distributed",data.review],["Shared",data.shared]]) {
      const totals = [0,0,0];
      ways.forEach(x=>totals[x.status]++);
      const para=line(out,"p","");
      line(para,"strong",name+". ");
      line(para,"span",totals[0]+"/"+ways.length+" correct, "+totals[1]+"/"+ways.length+
           " wrong and "+totals[2]+"/"+ways.length+" deferred.");
    }
  }
  function choose(next) {grid=next.slice();fill()}
  const copy=[1,1,0,1,1,0,1,1,0];
  ids.forEach((key,i)=>$("toy"+key).addEventListener("click",()=>{
    grid[i] = grid[i]===1?0:grid[i]===0?-1:1;
    fill();
  }));
  $("copy").addEventListener("click",()=>choose(copy));
  $("rotate").addEventListener("click",()=>choose([1,1,0,1,0,1,0,1,1]));
  $("missing").addEventListener("click",()=>choose([-1,...copy.slice(1)]));
  choose(copy);
  $("example").hidden=false;
}
example();
