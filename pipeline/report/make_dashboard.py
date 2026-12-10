"""Make the project dashboard: one self-contained HTML page from the files in results/.

Usage: python pipeline/report/make_dashboard.py [RESULTS_DIR] [OUT_HTML]
Defaults: results/ and results/dashboard.html. No network, no extra packages (pandas only).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


def load(results: Path) -> dict:
    j = lambda p: json.loads((results / p).read_text())
    ingest, stream = j("ingest/ingest_report.json"), j("stream/stream_report.json")
    ml1, ml2 = j("ml/ml_report.json"), j("ml/ml_v2_report.json")
    links = j("thread_links/links_summary.json")
    graph = j("thread_links/thread_graph.json")

    weekly = pd.read_csv(results / "stream/weekly_arrivals.csv")
    weekly["week"] = pd.to_datetime(weekly["week"]).dt.strftime("%Y-%m-%d")
    wk = weekly.groupby("week")["count"].sum().reset_index()
    batches = pd.read_csv(results / "stream/batches.csv")
    batches["cum"] = batches["arrivals"].cumsum()

    judg = pd.read_csv(results / "diagnosis/judgements_clean.csv")
    groups = pd.read_csv(results / "diagnosis/SEALED_groups.csv")
    diag = (groups.merge(judg, on="id").groupby(["group", "cat"]).size().unstack(fill_value=0)
            .reindex(columns=["A", "B", "C"], fill_value=0))

    sizes = ["1000", "10000", "50000", "100000"]
    methods = [("B_centroid_user", "Averaged conversation vectors"), ("C_pairs_user", "Message by message"),
               ("D_lexical_user", "Shared words")]
    scaling = {"x": ["1K", "10K", "50K", "100K"],
               "series": [{"name": lab, "values": [links["summary"][s][f"{m}_R@5"] for s in sizes]}
                          for m, lab in methods],
               "random": [links["summary"][s]["random_R@5"] for s in sizes],
               "candidates": [links["summary"][s]["median_candidates"] for s in sizes]}

    cond = ml2["conditions"]
    cmp_methods = [("cos_centroid", "Averaged vectors"), ("pair_best3", "Message by message"),
                   ("lexical", "Shared words"), ("lr_v2", "Logistic regression"), ("gbt_v2", "Gradient-boosted trees")]
    compare = {"x": [lab for _, lab in cmp_methods],
               "series": [{"name": "Many simulated people", "values": [cond["many"]["link_R@5"][m] for m, _ in cmp_methods]},
                          {"name": "One person", "values": [cond["one"]["link_R@5"][m] for m, _ in cmp_methods]}]}
    models = []
    for c, label in [("many", "Many simulated people"), ("one", "One person")]:
        for m, mlab in [("lr_v1", "LR, v1 features"), ("gbt_v1", "GBT, v1 features"),
                        ("lr_v2", "LR, v2 features"), ("gbt_v2", "GBT, v2 features")]:
            v = cond[c]["models"][m]
            models.append([label, mlab, v["auc_roc"], v["auc_pr"], cond[c]["link_R@5"][m]])
    d = ml1["models"]["lr_content_date"]
    models.append(["Many simulated people (v1 pool)", "LR + date gap (benchmark artefact)", d["auc_roc"], d["auc_pr"],
                   ml1["link_R@5_top50"]["lr_content_date"]])

    kmeans = [[int(k), v["linked_pairs_same_cluster"], v["shuffled"], v["largest_share"], v["median_cluster_size"],
               v["matched_pairs_median_cluster_size"], v["silhouette_cosine"]] for k, v in ml1["kmeans"].items()]

    raw_gb = sum(s["bytes"] for s in ingest["sources"].values()) / 1e9
    pq_mb = sum(ingest["parquet_bytes"].values()) / 1e6
    return {
        "kpi": {"raw_gb": raw_gb, "questions": ingest["rows"]["questions"], "uses": ingest["rows"]["question_sessions"],
                "sessions": ingest["rows"]["sessions"], "messages": ingest["rows"]["messages"],
                "words": ingest["words"], "parquet_mb": pq_mb, "spark_s": sum(ingest["write_seconds"].values())},
        "kinds": ingest["sessions_by_kind"],
        "scaling": scaling,
        "graph": graph["mutual_top5"] | {"random_largest_share": graph["random_edges_mean"]["largest_share"]},
        "stream": stream,
        "weekly": {"x": wk["week"].tolist(), "y": wk["count"].astype(int).tolist()},
        "threads": {"x": batches["cum"].astype(int).tolist(), "y": batches["threads_total"].astype(int).tolist(),
                    "largest": batches["largest_thread"].astype(int).tolist()},
        "compare": compare,
        "pool": {c: [cond[c]["targets_in_centroid_top50"], cond[c]["targets_in_pool"]] for c in cond},
        "test": {c: cond[c]["test"] for c in cond},
        "models": models,
        "kmeans": kmeans,
        "diag": {"groups": diag.index.tolist(), "A": diag["A"].tolist(), "B": diag["B"].tolist(), "C": diag["C"].tolist()},
    }


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chat-archive threads: pipeline results</title>
<style>
.viz-root{color-scheme:light;--surface-0:#f6f6f4;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
--grid:#e6e5e1;--axis:#bdbcb8;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--muted:#9c9c9c}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-0:#111111;
--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2b2b2b;--axis:#4a4a4a;--series-1:#338ced;
--series-2:#e76624;--series-3:#00a888;--muted:#6f6f6f}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-0:#111111;--surface-1:#191919;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#2b2b2b;--axis:#4a4a4a;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--muted:#6f6f6f}
body{margin:0}
.viz-root{background:var(--surface-0);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;
min-height:100vh;padding:24px 16px 48px;box-sizing:border-box}
.wrap{max-width:1080px;margin:0 auto}
h1{font-size:22px;margin:0 0 4px;font-weight:650}
h2{font-size:16px;margin:0 0 2px;font-weight:620}
.sub{color:var(--text-secondary);margin:0 0 20px;max-width:760px}
.cap{color:var(--text-secondary);font-size:12.5px;margin:2px 0 10px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:16px;margin-bottom:16px}
.card{background:var(--surface-1);border-radius:10px;padding:16px;box-shadow:0 0 0 1px var(--grid)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:16px}
.kpi{background:var(--surface-1);border-radius:10px;padding:12px 14px;box-shadow:0 0 0 1px var(--grid)}
.kpi .v{font-size:24px;font-weight:650;font-variant-numeric:tabular-nums}
.kpi .l{color:var(--text-secondary);font-size:12.5px}
.chart{position:relative;width:100%}
.chart svg{display:block;width:100%;overflow:visible}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12.5px;color:var(--text-secondary);margin:6px 0 4px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.key{display:inline-block;width:14px;height:3px;border-radius:2px}
.keyb{display:inline-block;width:10px;height:10px;border-radius:2px}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border-radius:6px;
box-shadow:0 2px 10px rgba(0,0,0,.18),0 0 0 1px var(--grid);padding:6px 9px;font-size:12.5px;display:none;z-index:5;white-space:nowrap}
.tip b{font-variant-numeric:tabular-nums}
.tip .row{display:flex;align-items:center;gap:6px}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid)}
th{color:var(--text-secondary);font-weight:560}
td.n,th.n{text-align:right}
details{margin-top:8px}summary{cursor:pointer;color:var(--text-secondary);font-size:12.5px}
.note{font-size:12.5px;color:var(--text-secondary);margin-top:10px}
.big{font-size:30px;font-weight:650;font-variant-numeric:tabular-nums}
.pair{display:flex;gap:28px;flex-wrap:wrap;margin:6px 0}
</style></head>
<body><div class="viz-root"><div class="wrap">
<h1>Chat-archive threads: pipeline results</h1>
<p class="sub">Can a growing chat archive find the conversations that belong to the same train of thought? LongMemEval S + M,
processed with Spark (ingestion, transformations, Structured Streaming, MLlib). Ground truth: conversations that one
multi-session question needs together (121 questions). Every number comes from the files in <code>results/</code>.</p>

<div class="kpis" id="kpis"></div>

<div class="grid">
 <div class="card" id="card-scaling"><h2>Related conversations found in the top 5, by archive size</h2>
  <p class="cap">Start from one conversation of a question, rank every other conversation; share of the question's other
  conversations in the top 5. Random: 0.05 at 1K, 0.0005 at 100K. LongMemEval S, embedding cache run.</p>
  <div class="legend" id="lg-scaling"></div><div class="chart" id="ch-scaling"></div>
  <details><summary>Table</summary><table id="tb-scaling"></table></details></div>
 <div class="card" id="card-compare"><h2>Top-5 recall by method: many simulated people vs one person</h2>
  <p class="cap">Many: all 14,796 conversations with vectors (hundreds of simulated people). One person: the question's own
  conversations + 7,789 generic chats. Candidates: top 50 by meaning ∪ top 50 by rare words.</p>
  <div class="legend" id="lg-compare"></div><div class="chart" id="ch-compare"></div>
  <p class="note" id="nt-compare"></p></div>
</div>

<div class="grid">
 <div class="card" id="card-weekly"><h2>Streaming: conversations arriving per week</h2>
  <p class="cap">Replayed day by day into Spark Structured Streaming (event-time weekly windows with a watermark).</p>
  <div class="chart" id="ch-weekly"></div><div class="pair" id="st-stream"></div></div>
 <div class="card" id="card-threads"><h2>Streaming: threads as conversations arrive</h2>
  <p class="cap">Each arrival joins the most similar thread (centroid similarity ≥ the label-free threshold) or starts one.</p>
  <div class="legend" id="lg-threads"></div><div class="chart" id="ch-threads"></div></div>
</div>

<div class="grid">
 <div class="card" id="card-models"><h2>MLlib link classifiers (5-fold CV grouped by question)</h2>
  <p class="cap">AUC on held-out questions; top-5 recall after re-ranking each conversation's candidates.</p>
  <table id="tb-models"></table></div>
 <div class="card" id="card-groups"><h2>Grouping into threads</h2>
  <p class="cap">Share of same-question pairs placed in one group, and how big those groups are.</p>
  <table id="tb-groups"></table></div>
</div>

<div class="grid">
 <div class="card" id="card-diag"><h2>Why links are missed (45 pairs read blind)</h2>
  <p class="cap">A: same topic. B: different topics, shared specific detail. C: linked only by the question.</p>
  <table id="tb-diag"></table>
  <p class="note">Misses are same-topic links lost among other simulated people's chats on the same topics and near-copies
  of the same storyline, not links that can't be found from the text.</p></div>
 <div class="card" id="card-data"><h2>The data after ingestion</h2>
  <p class="cap">Distinct sessions by kind (each stored once, however many questions use it).</p>
  <table id="tb-kinds"></table></div>
</div>
</div></div>

<script id="data" type="application/json">__DATA__</script>
<script>
(function(){
const D=JSON.parse(document.getElementById('data').textContent);
const css=n=>getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
const NS='http://www.w3.org/2000/svg';
const el=(t,a,p)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e};
const fmt=(v,d=2)=>v==null?'—':Number(v).toFixed(d);
const pct=v=>(v*100).toFixed(v<0.1?1:0)+'%';
const comma=v=>Number(v).toLocaleString('en-US');
function h(tag,txt,cls){const e=document.createElement(tag);if(txt!=null)e.textContent=txt;if(cls)e.className=cls;return e}

// KPI tiles
const k=D.kpi, kp=document.getElementById('kpis');
[[k.raw_gb.toFixed(1)+' GB','raw input (S + M)'],[comma(k.questions),'questions'],[comma(k.uses),'question–session uses'],
 [comma(k.sessions),'distinct sessions'],[comma(k.messages),'messages'],[(k.words/1e6).toFixed(1)+'M','words'],
 [Math.round(k.parquet_mb)+' MB','Parquet'],[Math.round(k.spark_s)+' s','Spark writes']].forEach(([v,l])=>{
  const d=h('div',null,'kpi');d.appendChild(h('div',v,'v'));d.appendChild(h('div',l,'l'));kp.appendChild(d)});

function tipFor(box){let t=box.querySelector('.tip');if(!t){t=h('div',null,'tip');box.appendChild(t)}return t}
function placeTip(t,box,x,y){t.style.display='block';const w=t.offsetWidth,bw=box.clientWidth;
  t.style.left=Math.max(0,Math.min(bw-w,x+12))+'px';t.style.top=Math.max(0,y-t.offsetHeight-8)+'px'}
function legend(id,items,bar){const lg=document.getElementById(id);lg.replaceChildren();items.forEach(([n,c])=>{
  const s=h('span');const key=h('i',null,bar?'keyb':'key');key.style.background=c;s.appendChild(key);s.appendChild(document.createTextNode(n));lg.appendChild(s)})}

// line chart, categorical or numeric x
function lineChart(id,{x,series,yMax,yFmt,numericX,height=230,endLabels=true,xFmt}){
  const box=document.getElementById(id);box.replaceChildren();
  const W=box.clientWidth||600,H=height,m={l:42,r:endLabels?118:14,t:10,b:28};
  const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,height:H},box);
  const iw=W-m.l-m.r,ih=H-m.t-m.b;
  const xs=numericX?(v=>m.l+iw*(v-x[0])/(x[x.length-1]-x[0])):(i=>m.l+iw*i/(x.length-1));
  const ys=v=>m.t+ih*(1-v/yMax);
  for(let i=0;i<=4;i++){const v=yMax*i/4,y=ys(v);el('line',{x1:m.l,x2:m.l+iw,y1:y,y2:y,stroke:css('--grid')},svg);
    const t=el('text',{x:m.l-6,y:y+4,'text-anchor':'end','font-size':11,fill:css('--text-secondary')},svg);t.textContent=yFmt(v)}
  const ticks=numericX?[0,1,2,3,4].map(i=>x[0]+(x[x.length-1]-x[0])*i/4):x.map((_,i)=>i);
  ticks.forEach(tv=>{const t=el('text',{x:numericX?xs(tv):xs(tv),y:H-8,'text-anchor':'middle','font-size':11,fill:css('--text-secondary')},svg);
    t.textContent=numericX?(xFmt?xFmt(tv):comma(Math.round(tv))):x[tv]});
  series.forEach(s=>{const pts=s.values.map((v,i)=>[numericX?xs(x[i]):xs(i),ys(v)]);
    el('path',{d:'M'+pts.map(p=>p.join(',')).join('L'),fill:'none',stroke:s.color,'stroke-width':2,'stroke-linejoin':'round'},svg);
    if(!numericX)pts.forEach(p=>el('circle',{cx:p[0],cy:p[1],r:4,fill:s.color,stroke:css('--surface-1'),'stroke-width':2},svg))});
  if(endLabels){const ends=series.map(s=>({s,y:ys(s.values[s.values.length-1])})).sort((a,b)=>a.y-b.y);
    for(let i=1;i<ends.length;i++)if(ends[i].y-ends[i-1].y<14)ends[i].y=ends[i-1].y+14;
    ends.forEach(e=>{const t=el('text',{x:m.l+iw+8,y:e.y+4,'font-size':11.5,fill:css('--text-primary')},svg);
      t.textContent=yFmt(e.s.values[e.s.values.length-1])+' '+e.s.short})}
  const hair=el('line',{y1:m.t,y2:m.t+ih,stroke:css('--axis'),'stroke-width':1,visibility:'hidden'},svg);
  const tip=tipFor(box);
  const hit=el('rect',{x:m.l,y:m.t,width:iw,height:ih,fill:'transparent'},svg);
  const near=px=>{let bi=0,bd=1e9;x.forEach((xv,i)=>{const d=Math.abs((numericX?xs(xv):xs(i))-px);if(d<bd){bd=d;bi=i}});return bi};
  hit.addEventListener('pointermove',ev=>{const r=svg.getBoundingClientRect(),px=(ev.clientX-r.left)*W/r.width;const i=near(px);
    const X=numericX?xs(x[i]):xs(i);hair.setAttribute('x1',X);hair.setAttribute('x2',X);hair.setAttribute('visibility','visible');
    tip.replaceChildren(h('div',numericX?(xFmt?xFmt(x[i]):comma(x[i])):x[i]));
    series.forEach(s=>{const row=h('div',null,'row');const key=h('i',null,'key');key.style.background=s.color;row.appendChild(key);
      row.appendChild(h('b',yFmt(s.values[i],true)));row.appendChild(h('span',s.name));tip.appendChild(row)});
    placeTip(tip,box,X*r.width/W,ys(Math.max(...series.map(s=>s.values[i])))*r.height/H)});
  hit.addEventListener('pointerleave',()=>{tip.style.display='none';hair.setAttribute('visibility','hidden')});
}

// grouped horizontal bars with direct value labels
function groupedBars(id,{x,series}){
  const box=document.getElementById(id);box.replaceChildren();
  const W=box.clientWidth||600,bh=12,gap=2,grp=series.length*(bh+gap)+12,m={l:150,r:44,t:4,b:4};
  const H=m.t+m.b+grp*x.length,iw=W-m.l-m.r;const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,height:H},box);
  const xs=v=>iw*v;const tip=tipFor(box);
  x.forEach((cat,i)=>{const y0=m.t+i*grp;const t=el('text',{x:m.l-8,y:y0+series.length*(bh+gap)/2+3,'text-anchor':'end','font-size':12,fill:css('--text-primary')},svg);t.textContent=cat;
    series.forEach((s,j)=>{const y=y0+j*(bh+gap),w=Math.max(2,xs(s.values[i]));
      const r=el('rect',{x:m.l,y,width:w,height:bh,rx:4,fill:s.color},svg);
      const lab=el('text',{x:m.l+w+5,y:y+bh-2,'font-size':11,fill:css('--text-primary')},svg);lab.textContent=fmt(s.values[i]);
      const hit=el('rect',{x:m.l,y:y-1,width:iw,height:bh+gap,fill:'transparent'},svg);
      hit.addEventListener('pointermove',ev=>{const b=svg.getBoundingClientRect();tip.replaceChildren();
        const row=h('div',null,'row');const key=h('i',null,'key');key.style.background=s.color;row.appendChild(key);
        row.appendChild(h('b',fmt(s.values[i],3)));row.appendChild(h('span',s.name+' · '+cat));tip.appendChild(row);
        placeTip(tip,box,(m.l+w)*b.width/W,y*b.height/H);r.setAttribute('opacity',0.85)});
      hit.addEventListener('pointerleave',()=>{tip.style.display='none';r.removeAttribute('opacity')})})});
}

// single-series bars (weekly arrivals)
function bars(id,{x,y,height=200}){
  const box=document.getElementById(id);box.replaceChildren();
  const W=box.clientWidth||600,H=height,m={l:42,r:8,t:8,b:28};const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,height:H},box);
  const iw=W-m.l-m.r,ih=H-m.t-m.b,yMax=Math.ceil(Math.max(...y)/500)*500,bw=iw/x.length;
  for(let i=0;i<=4;i++){const v=yMax*i/4,yy=m.t+ih*(1-v/yMax);el('line',{x1:m.l,x2:m.l+iw,y1:yy,y2:yy,stroke:css('--grid')},svg);
    const t=el('text',{x:m.l-6,y:yy+4,'text-anchor':'end','font-size':11,fill:css('--text-secondary')},svg);t.textContent=comma(v)}
  const tip=tipFor(box);let lastYear='';
  x.forEach((d,i)=>{const hgt=ih*y[i]/yMax,bx=m.l+i*bw;
    const r=el('rect',{x:bx+0.5,y:m.t+ih-hgt,width:Math.max(1,bw-1),height:Math.max(1,hgt),rx:Math.min(2,bw/3),fill:css('--series-1')},svg);
    const yr=d.slice(0,4);if(yr!==lastYear){lastYear=yr;const t=el('text',{x:bx,y:H-8,'font-size':11,fill:css('--text-secondary')},svg);t.textContent=yr}
    const hit=el('rect',{x:bx-2,y:m.t,width:bw+4,height:ih,fill:'transparent'},svg);
    hit.addEventListener('pointermove',()=>{const b=svg.getBoundingClientRect();tip.replaceChildren(h('b',comma(y[i])+' conversations'),h('div','week of '+d));
      placeTip(tip,box,bx*b.width/W,(m.t+ih-hgt)*b.height/H);r.setAttribute('opacity',0.8)});
    hit.addEventListener('pointerleave',()=>{tip.style.display='none';r.removeAttribute('opacity')})});
}

function table(id,head,rows,numCols){const t=document.getElementById(id);t.replaceChildren();const tr=h('tr');
  head.forEach((c,i)=>{const th=h('th',c);if(numCols.includes(i))th.className='n';tr.appendChild(th)});t.appendChild(tr);
  rows.forEach(r=>{const tr=h('tr');r.forEach((c,i)=>{const td=h('td',c);if(numCols.includes(i))td.className='n';tr.appendChild(td)});t.appendChild(tr)})}

function draw(){
  const c1=css('--series-1'),c2=css('--series-2'),c3=css('--series-3');
  const sc=D.scaling, short=['averaged','message pairs','shared words'];
  const ser=sc.series.map((s,i)=>({name:s.name,short:short[i],values:s.values,color:[c1,c2,c3][i]}));
  legend('lg-scaling',ser.map(s=>[s.name,s.color]));
  lineChart('ch-scaling',{x:sc.x,series:ser,yMax:1,yFmt:(v,t)=>t?fmt(v,3):fmt(v,2)});
  table('tb-scaling',['Archive size','Median candidates',...ser.map(s=>s.name),'Random'],
    sc.x.map((x,i)=>[x,comma(sc.candidates[i]),...ser.map(s=>fmt(s.values[i],3)),fmt(sc.random[i],4)]),[1,2,3,4,5]);

  const cp=D.compare, cs=cp.series.map((s,i)=>({name:s.name,values:s.values,color:[c1,c2][i]}));
  legend('lg-compare',cs.map(s=>[s.name,s.color]),true);groupedBars('ch-compare',{x:cp.x,series:cs});
  const tm=D.test.many,to=D.test.one;
  document.getElementById('nt-compare').textContent=
    `Best model vs shared words alone: many people ${tm['diff_R@5']>=0?'+':''}${fmt(tm['diff_R@5'],3)} (p = ${fmt(tm.p,2)}), `+
    `one person ${to['diff_R@5']>=0?'+':''}${fmt(to['diff_R@5'],3)} (p = ${fmt(to.p,2)}). Right conversations inside the candidate pool: `+
    `many ${pct(D.pool.many[1])} (meaning alone ${pct(D.pool.many[0])}), one person ${pct(D.pool.one[1])}.`;

  bars('ch-weekly',{x:D.weekly.x,y:D.weekly.y});
  const st=D.stream,sp=document.getElementById('st-stream');sp.replaceChildren();
  [[comma(st.sessions_streamed),'conversations'],[comma(st.micro_batches),'micro-batches'],[Math.round(st.stream_seconds)+' s','stream time'],
   [Math.round(st.mean_batch_ms)+' ms','mean batch']].forEach(([v,l])=>{const d=h('div');d.appendChild(h('div',v,'big'));d.appendChild(h('div',l,'cap'));sp.appendChild(d)});

  const th=D.threads;const tser=[{name:'Threads',short:'threads',values:th.y,color:c1},{name:'Largest thread (conversations)',short:'largest',values:th.largest,color:c2}];
  legend('lg-threads',tser.map(s=>[s.name,s.color]));
  lineChart('ch-threads',{x:th.x,series:tser,yMax:Math.ceil(Math.max(...th.y)/500)*500,yFmt:v=>comma(Math.round(v)),numericX:true,
    xFmt:v=>comma(Math.round(v))+' arrived',endLabels:true});

  table('tb-models',['Condition','Model','AUC-ROC','AUC-PR','Top-5 recall'],D.models.map(r=>[r[0],r[1],fmt(r[2],3),fmt(r[3],3),fmt(r[4],3)]),[2,3,4]);
  const g=D.graph;
  table('tb-groups',['Method','Pairs together','Chance','Largest group','Typical group holding a pair'],[
    ['Connected components (mutual top 5)',pct(g.evidence_pairs_same_thread),'—',pct(g.largest_share),comma(g.median_size_of_their_thread)],
    ['Streaming threads',pct(st.evidence_pairs_same_thread),pct(st.shuffled_labels_same_thread),pct(st.largest_share),comma(st.matched_pairs_median_thread_size)],
    ...D.kmeans.map(r=>['KMeans, k = '+comma(r[0]),pct(r[1]),pct(r[2]),pct(r[3]),comma(r[5])])],[1,2,3,4]);

  const dg=D.diag,names={found:'Found (top 5)',missed_in50:'Missed, inside candidates',missed_out50:'Missed, outside candidates'};
  table('tb-diag',['Group','A','B','C'],dg.groups.map((gr,i)=>[names[gr]||gr,dg.A[i],dg.B[i],dg.C[i]]),[1,2,3]);
  const kd=D.kinds;table('tb-kinds',['Kind','Sessions'],Object.entries(kd).sort((a,b)=>b[1]-a[1]).map(([a,b])=>[a,comma(b)]),[1]);
}
draw();let rt;window.addEventListener('resize',()=>{clearTimeout(rt);rt=setTimeout(draw,150)});
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);
})();
</script></body></html>
"""


def main():
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else results / "dashboard.html"
    data = json.dumps(load(results)).replace("</", "<\\/")
    out.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
