"""Quarterly results as a CSV file and as a web page with charts. Both work without internet."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from supplyline import paths
from supplyline.economy import ledger as L
from supplyline.game.game import Game
from supplyline.types import DAYS_PER_QUARTER

KPI_LABELS = {
    "fill": "Fill rate (share of demand you served)",
    "otif": "OTIF (truck stops on time and in full)",
    "turns": "Inventory turns a year (how fast stock sells)",
    "cost_unit": "Running cost per case, $",
    "share": "Market share",
    "spoilage": "Spoiled goods, share of sales",
}


def quarter_statement(game: Game, quarter: int) -> L.Statement:
    """A finished quarter's statement, or the running one."""
    done = game.company.ledger.statements
    if 0 <= quarter < len(done):
        return done[quarter]
    if quarter == game.quarter:
        statement = game.company.ledger.snapshot(quarter)
        statement.kpis = game.kpis(max(1, game.day % DAYS_PER_QUARTER))
        return statement
    raise ValueError(f"Quarter {quarter + 1} has not been played yet.")


def _stem(game: Game, quarter: int) -> str:
    return f"{game.config.mode}-seed{game.config.seed}-quarter{quarter + 1}"


def _place(folder: Path) -> Path:
    """The folder, created when it is missing."""
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def export_csv(game: Game, quarter: int, folder: Path | None = None) -> Path:
    """Write one quarter to a CSV file: statement, key numbers, then every day."""
    statement = quarter_statement(game, quarter)
    path = _place(folder or paths.exports()) / f"{_stem(game, quarter)}.csv"
    daily = game.company.daily
    first = quarter * DAYS_PER_QUARTER
    with path.open("w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["section", "item", "value"])
        for key, amount in statement.income.items():
            sign = 1 if key in L.INCOME else -1
            out.writerow(["income statement", L.LABELS[key], sign * amount / 100])
        out.writerow(["income statement", "Profit", statement.profit / 100])
        for key, amount in statement.balance.items():
            label = L.LABELS.get(key, "Profit kept so far")
            out.writerow(["balance sheet", label, amount / 100])
        for key, amount in statement.cash_flow.items():
            out.writerow(["cash flow", key.capitalize(), amount / 100])
        for key, label in KPI_LABELS.items():
            out.writerow(["key numbers", label, round(statement.kpis.get(key, 0.0), 4)])
        out.writerow([])
        keys = list(daily)
        out.writerow(["day", *keys])
        for d in range(first, min(first + DAYS_PER_QUARTER, game.day)):
            out.writerow([d + 1, *(daily[k][d] for k in keys)])
    return path


def _weekly(values: list[float], first: int, last: int) -> list[float]:
    rows = [values[k : k + 7] for k in range(first, last, 7)]
    return [round(sum(r) / len(r), 4) for r in rows if r]


def export_html(game: Game, quarter: int, folder: Path | None = None) -> Path:
    """Write one quarter to a self-contained web page."""
    s = quarter_statement(game, quarter)
    d = game.company.daily
    first, last = quarter * DAYS_PER_QUARTER, min((quarter + 1) * DAYS_PER_QUARTER, game.day)
    asked = _weekly(d.get("demand", []), first, last)
    sold = _weekly(d.get("sold", []), first, last)
    fill = [round(100 * b / a, 2) if a else 100.0 for a, b in zip(asked, sold, strict=True)]
    weeks = game.share_history[quarter * 13 : quarter * 13 + 13]
    names = ["You", *(r.name for r in game.league.rivals)]
    costs = sorted(((L.LABELS[k], s.income[k] / 100) for k in L.EXPENSES if s.income[k] > 0),
                   key=lambda t: -t[1])  # fmt: skip
    charts = [
        {"title": "Revenue per day, by week", "unit": "$", "names": ["Revenue"],
         "rows": [[round(v)] for v in _weekly(d.get("revenue", []), first, last)]},
        {"title": "Fill rate by week: share of demand you served", "unit": "%",
         "names": ["Fill rate"], "rows": [[v] for v in fill]},
        {"title": "Market share by week", "unit": "%", "names": names,
         "rows": [[round(100 * v, 2) for v in row] for row in weeks]},
        {"title": "Cash in the bank, by week", "unit": "$", "names": ["Cash"],
         "rows": [[round(v)] for v in _weekly(d.get("cash", []), first, last)]},
    ]  # fmt: skip
    tiles = [
        ("Revenue", f"${s.revenue / 100:,.0f}"), ("Profit", f"${s.profit / 100:,.0f}"),
        ("Fill rate", f"{100 * s.kpis.get('fill', 0):.1f}%"),
        ("On time and in full", f"{100 * s.kpis.get('otif', 0):.1f}%"),
        ("Inventory turns", f"{s.kpis.get('turns', 0):.1f}"),
        ("Cost per case", f"${s.kpis.get('cost_unit', 0):.2f}"),
    ]  # fmt: skip
    income = [(L.LABELS[k], v / 100) for k, v in s.income.items() if v and k in L.INCOME]
    income += [(L.LABELS[k], -v / 100) for k, v in s.income.items() if v and k in L.EXPENSES]
    income.append(("Profit", s.profit / 100))
    balance = [(L.LABELS.get(k, "Profit kept so far"), v / 100) for k, v in s.balance.items()]
    page = _PAGE
    for key, value in {
        "@@TITLE@@": html.escape(f"{game.company.name}: quarter {quarter + 1}"),
        "@@SUB@@": html.escape(f"{game.summary()['title']}, seed {game.config.seed}"),
        "@@TILES@@": "".join(f"<div class=tile><span>{html.escape(a)}</span><b>{b}</b></div>"
                             for a, b in tiles),
        "@@INCOME@@": _table(income), "@@BALANCE@@": _table(balance),
        "@@DATA@@": json.dumps({"charts": charts, "costs": costs}).replace("</", "<\\/"),
    }.items():  # fmt: skip
        page = page.replace(key, value)
    path = _place(folder or paths.exports()) / f"{_stem(game, quarter)}.html"
    path.write_text(page, encoding="utf-8")
    return path


def _table(rows: list[tuple[str, float]]) -> str:
    body = "".join(
        f"<tr><td>{html.escape(a)}</td><td class=n>{'-' if b < 0 else ''}${abs(b):,.0f}</td></tr>"
        for a, b in rows
    )
    return f"<table>{body}</table>"


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>@@TITLE@@</title>
<style>
:root{color-scheme:light;--page:#f5f5f3;--card:#fff;--ink:#191919;--soft:#666;--line:#e4e4e0;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#111;--card:#191919;--ink:#efefef;
--soft:#9c9c9c;--line:#333;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);
font:15px/1.5 system-ui,sans-serif}main{max-width:1080px;margin:auto;padding:28px 16px 60px}
h1{font-size:26px;margin:0}h2{font-size:16px;margin:0 0 10px}p{color:var(--soft);margin:4px 0 20px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.tile,.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile span{color:var(--soft);display:block;font-size:13px}.tile b{font-size:22px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:14px;
margin-top:14px}.card{position:relative;min-width:0}svg{width:100%;height:auto;display:block}
svg text{fill:var(--soft);font-size:11px}table{width:100%;border-collapse:collapse}
td,th{padding:5px 0;border-bottom:1px solid var(--line);text-align:left;font-weight:400}
.n{text-align:right;font-variant-numeric:tabular-nums}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:13px;margin-bottom:6px}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;
vertical-align:middle}.tip{position:absolute;pointer-events:none;background:var(--card);
border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:13px;display:none;
box-shadow:0 4px 14px #0002;white-space:nowrap}details{margin-top:8px;color:var(--soft)}
</style></head><body><main>
<h1>@@TITLE@@</h1><p>@@SUB@@. All companies, places and products are made up.</p>
<div class="tiles">@@TILES@@</div><div class="grid" id="charts"></div>
<div class="grid"><div class="card" id="costs"><h2>Where the money went</h2></div>
<div class="card"><h2>Income statement: what came in and went out</h2>@@INCOME@@</div>
<div class="card"><h2>Balance sheet: what you own and owe</h2>@@BALANCE@@</div></div></main>
<script>
const D=@@DATA@@,S=["--s1","--s2","--s3","--s4","--s5"].map(v=>`var(${v})`);
const fmt=(v,u)=>u==="$"?(v<0?"-$":"$")+Math.abs(v).toLocaleString("en-US",
{notation:Math.abs(v)>=1e4?"compact":"standard",maximumFractionDigits:1}):v.toFixed(1)+"%";
const esc=t=>{const e=document.createElement("span");e.textContent=t;return e.innerHTML};
for(const c of D.charts){const el=document.createElement("div");el.className="card";
document.getElementById("charts").append(el);let h=`<h2>${esc(c.title)}</h2>`;
if(!c.rows.length){el.innerHTML=h+"<p>No full week has been played yet.</p>";continue}
if(c.names.length>1)h+='<div class="legend">'+c.names.map((n,i)=>
`<span><i style="background:${S[i]}"></i>${esc(n)}</span>`).join("")+"</div>";
const W=480,H=200,L=52,R=12,T=10,B=24,all=c.rows.flat();let lo=Math.min(...all),hi=Math.max(...all);
if(c.names.length>1)lo=0;if(hi-lo<1e-9){hi+=1;lo-=1}const pad=(hi-lo)*.08;hi+=pad;
if(c.names.length===1)lo-=pad;if(c.unit==="%"){hi=Math.min(hi,100);lo=Math.max(lo,0)}
if(hi<=lo)lo=hi-1;const n=c.rows.length,X=i=>L+(W-L-R)*(n>1?i/(n-1):.5),
Y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));let g="";
for(let k=0;k<4;k++){const v=lo+(hi-lo)*k/3;g+=`<line x1=${L} x2=${W-R} y1=${Y(v)} y2=${Y(v)}
 stroke="var(--line)"/><text x=${L-6} y=${Y(v)+4} text-anchor=end>${fmt(v,c.unit)}</text>`}
const step=Math.ceil(n/7);for(let i=0;i<n;i+=step)
g+=`<text x=${X(i)} y=${H-6} text-anchor=${i===n-1&&i?"end":"middle"}>wk ${i+1}</text>`;
c.names.forEach((_,s)=>{g+=`<polyline fill=none stroke="${S[s]}" stroke-width=2
 stroke-linejoin=round points="${c.rows.map((r,i)=>X(i)+","+Y(r[s])).join(" ")}"/>`;
if(n===1)g+=`<circle cx=${X(0)} cy=${Y(c.rows[0][s])} r=4 fill="${S[s]}"/>`});
h+=`<svg viewBox="0 0 ${W} ${H}" role=img aria-label="${esc(c.title)}">${g}<line class=x y1=${T}
 y2=${H-B} stroke="var(--soft)" visibility=hidden /></svg><div class=tip></div>`;
h+="<details><summary>Show the numbers</summary><table><tr><th>Week</th>"+c.names.map(n=>
`<th class=n>${esc(n)}</th>`).join("")+"</tr>"+c.rows.map((r,i)=>`<tr><td>${i+1}</td>`+
r.map(v=>`<td class=n>${fmt(v,c.unit)}</td>`).join("")+"</tr>").join("")+"</table></details>";
el.innerHTML=h;const svg=el.querySelector("svg"),tip=el.querySelector(".tip"),x=el.querySelector(".x");
svg.onpointermove=e=>{const b=svg.getBoundingClientRect(),px=(e.clientX-b.left)/b.width*W;
const i=Math.max(0,Math.min(n-1,Math.round((px-L)/(W-L-R)*(n-1))));x.setAttribute("x1",X(i));
x.setAttribute("x2",X(i));x.setAttribute("visibility","visible");tip.style.display="block";
tip.innerHTML=`<b>Week ${i+1}</b><br>`+c.names.map((m,s)=>`${esc(m)}: ${fmt(c.rows[i][s],c.unit)}`)
.join("<br>");const o=el.getBoundingClientRect();let l=e.clientX-o.left+14;
if(l+tip.offsetWidth>o.width)l-=tip.offsetWidth+28;tip.style.left=l+"px";
tip.style.top=e.clientY-o.top-10+"px"};
svg.onpointerleave=()=>{tip.style.display="none";x.setAttribute("visibility","hidden")}}
const top_=Math.max(1,...D.costs.map(c=>c[1]));document.getElementById("costs").innerHTML+=
"<table>"+D.costs.map(([n,v])=>`<tr title="${esc(n)}: ${fmt(v,"$")}"><td style="width:42%">${esc(n)}
</td><td><div style="height:14px;border-radius:0 4px 4px 0;background:var(--s1);
width:${Math.max(.5,100*v/top_)}%"></div></td><td class=n style="width:70px">${fmt(v,"$")}</td></tr>`)
.join("")+"</table>";
</script></body></html>
"""
