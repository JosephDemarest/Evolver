"""Read-only web dashboard — leaderboard, blackboard, spend, queue, backends.

Zero extra dependencies: stdlib http.server + a tiny HTML page that polls a JSON
endpoint. Read-only — it never writes the DB. Run with `evolver dashboard`.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .store import Store

_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Evolver</title>
<style>
 body{font:14px/1.4 system-ui,Segoe UI,Arial;margin:0;background:#0d1117;color:#c9d1d9}
 header{padding:10px 16px;background:#161b22;border-bottom:1px solid #30363d;position:sticky;top:0}
 h1{font-size:16px;margin:0 12px 0 0;display:inline}
 .pill{padding:2px 8px;border-radius:10px;background:#21262d;margin-right:8px;font-size:12px}
 .on{color:#f85149}.off{color:#3fb950}
 main{padding:16px;display:grid;grid-template-columns:1fr 1fr;gap:16px}
 section{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
 h2{font-size:13px;margin:0 0 8px;color:#8b949e;text-transform:uppercase;letter-spacing:.05em}
 table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:3px 8px;border-bottom:1px solid #21262d}
 th{color:#8b949e;font-weight:600}.g{color:#3fb950}.y{color:#d29922}.r{color:#f85149}.dim{color:#6e7681}
 code{color:#79c0ff}.wide{grid-column:1/3}
</style></head><body>
<header><h1>Evolver</h1><span id="bar"></span></header>
<main>
 <section><h2>Leaderboard</h2><div id="lb"></div></section>
 <section><h2>Backends</h2><div id="be"></div></section>
 <section><h2>Models</h2><div id="md"></div></section>
 <section><h2>Reject reasons</h2><div id="rj"></div></section>
 <section class="wide"><h2>Blackboard</h2><div id="bb"></div></section>
</main>
<script>
const TASK=new URLSearchParams(location.search).get('task')||'';
function esc(s){return (s==null?'':''+s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function hum(n){n=+n||0;if(n<1000)return ''+n;if(n<1e6)return (n/1e3).toFixed(1)+'K';if(n<1e9)return (n/1e6).toFixed(1)+'M';return (n/1e9).toFixed(1)+'B'}
function tbl(cols,rows){let h='<table><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr>';
 for(const r of rows)h+='<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>';return h+'</table>'}
async function tick(){
 const s=await (await fetch('/state.json?task='+encodeURIComponent(TASK))).json();
 const kill=s.kill==='on'?'<span class="pill on">KILL ON</span>':'<span class="pill off">running</span>';
 const champ=s.champion?('champion cand '+s.champion.id+' @ <code>'+s.champion.value+' '+s.unit+'</code>'):'no champion yet';
 const q=Object.entries(s.queue||{}).map(([k,v])=>k+'='+v).join('  ')||'—';
 document.getElementById('bar').innerHTML=kill+
   '<span class="pill">task '+esc(s.task)+'</span>'+
   '<span class="pill">spend <code>$'+s.spent+'</code> / $'+s.cap+'</span>'+
   '<span class="pill">tokens <code>'+hum(s.usage.totals.tokens_in)+'</code> in / <code>'+hum(s.usage.totals.tokens_out)+'</code> out · '+s.usage.totals.calls+' calls</span>'+
   '<span class="pill">'+champ+'</span><span class="pill">queue '+q+'</span>';
 document.getElementById('lb').innerHTML=tbl(['cand','gen','status',s.unit,'valid','ok','hypothesis'],
   s.leaderboard.map(r=>[r.id,r.gen,
     '<span class="'+({accepted:'g',rejected:'y',broken:'r'}[r.status]||'')+'">'+r.status+'</span>',
     r.value,r.validity,r.verified?'yes':'',esc(r.hyp)]));
 document.getElementById('be').innerHTML=tbl(['backend','on','jobs','spend','tpm/rpm'],
   s.backends.map(b=>[esc(b.name),b.enabled?'<span class=g>yes</span>':'<span class=dim>no</span>',
     b.used_jobs+'/'+(b.cap_jobs==null?'∞':b.cap_jobs),'$'+b.spent,
     (b.tpm||'∞')+'/'+(b.rpm||'∞')]));
 document.getElementById('md').innerHTML=tbl(['model','calls','in','out','$'],
   s.usage.by_model.map(m=>[esc(m.model),m.calls,hum(m.tokens_in),hum(m.tokens_out),'$'+m.cost_usd]));
 document.getElementById('rj').innerHTML=tbl(['count','signature'],
   (s.rejects||[]).map(r=>[r.count,esc(r.signature)]));
 document.getElementById('bb').innerHTML=tbl(['kind','role','message'],
   s.board.map(p=>['<span class="dim">'+esc(p.kind)+'</span>',esc(p.role),esc(p.body)]));
}
tick();setInterval(tick,2000);
</script></body></html>"""


def _state(project: str, task: str) -> dict:
    st = Store(Path(project) / "evolver.db")
    try:
        best = st.best_candidate(task)
        return {
            "task": task,
            "kill": st.get_config("kill_switch", "off"),
            "spent": round(st.total_spent_usd(), 4),
            "cap": st.get_config("global_cap_usd", "0"),
            "lock": st.get_config("active_backend_lock", "") or "",
            "unit": (best["primary_unit"] if best and best["primary_unit"] else "value"),
            "champion": ({"id": best["id"], "gen": best["generation"],
                          "value": round(best["primary_value"], 4)} if best else None),
            "leaderboard": [{"id": r["id"], "gen": r["generation"], "status": r["status"],
                             "value": round(r["value"], 4), "validity": r["validity"],
                             "verified": bool(r["verified"]), "hyp": (r["hypothesis"] or "")[:48]}
                            for r in st.leaderboard(task, limit=15)],
            "board": [{"kind": r["kind"], "role": r["author_role"] or "", "body": r["body"]}
                      for r in st.recent_posts(15)],
            "queue": st.queue_counts(task),
            "rejects": st.rejection_signatures(task),
            "backends": [{"name": r["backend"], "enabled": bool(r["enabled"]),
                          "used_jobs": r["used_jobs"], "spent": round(r["spent_usd"], 4),
                          "cap_jobs": r["cap_jobs"],
                          "tpm": (rb["tpm"] if (rb := st.rate_bucket(r["backend"])) else None),
                          "rpm": (rb["rpm"] if rb else None)}
                         for r in st.list_backends()],
            "usage": {
                "totals": st.usage_totals(),
                "by_model": [{"model": r["model"], "calls": r["calls"],
                              "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"],
                              "cost_usd": round(r["cost_usd"], 4)}
                             for r in st.usage_by_model(limit=12)],
            },
        }
    finally:
        st.close()


def serve(project: str, task: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            if self.path.startswith("/state.json"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                t = (q.get("task") or [task])[0] or task
                body = json.dumps(_state(project, t)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
            else:
                body = _HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
