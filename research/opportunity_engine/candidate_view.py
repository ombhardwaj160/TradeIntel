"""Export a self-contained read-only view of actual sealed research candidates."""
import argparse
import json
from pathlib import Path
from dataset import read

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TradeIntel opportunity research</title>
<style>
:root {color-scheme:light; font:14px/1.5 system-ui,sans-serif;color:#152836;background:#f3f6f7}
* {box-sizing:border-box} body {margin:0} main {max-width:1260px;margin:auto;padding:36px 24px}
header {border-top:5px solid #135b73;padding-top:15px;margin-bottom:24px}
h1 {font-size:clamp(1.55rem,4vw,2.4rem);margin:0 0 6px;letter-spacing:-.04em}
p {margin:.3rem 0;color:#375460} .metadata {font-variant-numeric:tabular-nums}
.controls {display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin:0 0 12px}
label {display:grid;gap:4px;font-weight:650} input,select,button {font:inherit}
input,select {padding:8px 10px;border:1px solid #88a0a8;border-radius:5px;background:#fff;color:inherit}
input:focus-visible,select:focus-visible,button:focus-visible,tr:focus-within {outline:2px solid #126681;outline-offset:2px}
.table-wrap {overflow:auto;background:#fff;border:1px solid #c6d4d8;border-radius:7px}
table {border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td {padding:9px 11px;text-align:right;border-bottom:1px solid #e3e9ec}
th {font-weight:650;background:#e9f1f2} th:first-child,td:first-child,th:last-child,td:last-child {text-align:left}
td strong {font-size:1rem} td button {cursor:pointer;border:0;background:transparent;color:#135b73;padding:0;text-decoration:underline}
nav {display:flex;align-items:center;gap:9px;margin:12px 0}
nav button {padding:6px 10px;border:1px solid #88a0a8;border-radius:4px;background:#fff;color:inherit}
nav button:disabled {opacity:.45}
details {margin:16px 0;background:#fff;padding:12px;border:1px solid #c6d4d8;border-radius:7px}
summary {cursor:pointer;font-weight:650} dl {display:grid;grid-template-columns:minmax(8rem,max-content) 1fr;gap:5px 20px}
dt {font-weight:650} dd {margin:0;overflow-wrap:anywhere} #position {min-width:80px}
</style>
<main>
<header><h1>TradeIntel opportunity research</h1><p id="metadata" class="metadata"></p>
<p>Historical NSE daily-bar scenarios. Levels are indicative at the opening ceiling. Probabilities are conditional on resolved paths.</p></header>
<section class="controls" aria-label="Candidate filters">
<label>Ticker or ISIN<input id="search" type="search" placeholder="Filter candidates"></label>
<label>Setup<select id="setup"><option value="">All setups</option></select></label>
<label>Sort by<select id="sort"><option value="net">Expected net return</option><option value="target">Target-first probability</option><option value="symbol">Ticker</option></select></label>
</section>
<p id="count" role="status"></p>
<div class="table-wrap"><table>
<thead><tr><th scope="col">Ticker</th><th scope="col">Entry band</th><th scope="col">Stop</th><th scope="col">Target</th><th scope="col">Target first</th><th scope="col">Stop first</th><th scope="col">Expiry</th><th scope="col">Expected net</th><th scope="col">Qty</th><th scope="col">Status</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<nav aria-label="Results pages"><button id="prev">Previous</button><span id="position"></span><button id="next">Next</button></nav>
<details id="details"><summary id="detail-title">Candidate details</summary><dl id="detail"></dl></details>
</main>
<script id="research-data" type="application/json">__DATA__</script>
<script>
"use strict";
const all = JSON.parse(document.getElementById("research-data").textContent);
const $ = document.getElementById.bind(document);
const pct = n => n == null ? "—" : new Intl.NumberFormat("en-IN",{style:"percent",minimumFractionDigits:1,maximumFractionDigits:2}).format(n);
const inr = n => n == null ? "—" : new Intl.NumberFormat("en-IN",{style:"currency",currency:"INR"}).format(n);
const text = (tag,v) => {const el=document.createElement(tag);el.textContent=v;return el};
let page=0;
const pageSize=25;
$("metadata").textContent = all.length ? all[0].session + " · " + all[0].policy + " · " + all.length.toLocaleString("en-IN") + " candidates" : "No historical candidates";
for(const setup of [...new Set(all.map(row=>row.setup))].sort()){const choice=text("option",setup);choice.value=setup;$("setup").append(choice)}
function detail(r){
  $("detail-title").textContent=r.symbol+" · Research candidate";
  const values=[
    ["ISIN",r.isin],["Origin clock",r.origin_timestamp+" (assumed historical time)"],["Setup",r.setup],
    ["Entry and expiry",r.entry_session+" to "+r.expiry_session+" · maximum "+r.max_holding_sessions+" regular sessions"],
    ["Expected net basis",r.expected_net_basis.replaceAll("_"," ")],["Expected net return",pct(r.expected_net_pct)],
    ["Estimated costs",inr(r.cost_estimate_inr)],["Planned risk",inr(r.planned_risk_inr)],["Calibration",r.calibration.replaceAll("_"," ")],
    ["Decision reasons",r.rejection_reasons.map(x=>x.replaceAll("_"," ")).join(", ")||"Research replay eligible"],
    ["Uncertainty",r.uncertainty],["Model hash",r.model_sha256]];
  $("detail").replaceChildren(...values.flatMap(([key,value])=>[text("dt",key),text("dd",value)]));
  $("details").open=true;
  $("detail-title").focus();
}
$("detail-title").tabIndex=-1;
function render(){
 const query=$("search").value.trim().toUpperCase(), mode=$("sort").value, setup=$("setup").value;
 const current=all.filter(r=>(!setup||r.setup===setup)&&(!query||r.symbol.includes(query)||r.isin.includes(query)));
 current.sort((a,b)=>mode==="symbol"?a.symbol.localeCompare(b.symbol):
   (mode==="target"?(b.p_target??-1)-(a.p_target??-1):(b.expected_net_pct??-999)-(a.expected_net_pct??-999))||a.symbol.localeCompare(b.symbol));
 const pages=Math.max(1,Math.ceil(current.length/pageSize));
 page=Math.min(page,pages-1);
 $("rows").replaceChildren(...current.slice(page*pageSize,(page+1)*pageSize).map(r=>{
   const line=document.createElement("tr");
   const id=document.createElement("td");
   const item=text("button",r.symbol);item.addEventListener("click",()=>detail(r));id.append(item);line.append(id);
   for(const val of [inr(r.entry_lower_inr)+" – "+inr(r.entry_ceiling_inr),inr(r.stop_inr),inr(r.target_inr),
      pct(r.p_target),pct(r.p_stop),pct(r.p_expiry),inr(r.expected_net_inr),r.quantity,r.status])line.append(text("td",val));
   return line;
 }));
 $("count").textContent=current.length.toLocaleString("en-IN")+" matching candidates";
 $("position").textContent="Page "+(page+1)+" of "+pages;
 $("prev").disabled=page===0;$("next").disabled=page===pages-1;
}
for(const id of ["search","setup","sort"]){$(id).addEventListener("input",()=>{page=0;render()})}
$("prev").addEventListener("click",()=>{page--;render()});$("next").addEventListener("click",()=>{page++;render()});
render();
</script></html>"""


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    records=read(args.candidates)
    embedded=json.dumps(records,ensure_ascii=True,allow_nan=False).replace("<","\\u003c")
    args.out.write_text(PAGE.replace("__DATA__",embedded),encoding="utf-8")

