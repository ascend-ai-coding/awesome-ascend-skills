#!/usr/bin/env python3
"""Offline metadata report, no model/framework dependencies or service calls."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from runtime import integer, request_row


def finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def balance(values):
    peak = max(values, default=0)
    return sum(values) / (len(values) * peak) if peak else None


def load(paths):
    files = set()
    for path in paths:
        path = Path(path)
        if path.is_dir():
            files.update(path.glob("*.jsonl"))
            files.update(p for p in path.iterdir() if p.name in {"dp-sync.json", "device-events.json"})
        elif path.is_file():
            files.add(path)
        else:
            raise ValueError("Input does not exist: " + str(path))
    records = []
    seen = set()
    for path in sorted(files):
        if path.suffix == ".json":
            rows = json.loads(path.read_text())
            if not isinstance(rows, list):
                raise ValueError("Only event arrays are accepted: " + str(path))
        else:
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for row in rows:
            key = json.dumps(row, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                records.append(row)
    return records


def analyze(records, *, run_id=None, phase="formal", prefix=None, dp_size=None, budget=None,
            expected=None, strict_prefill=False, require_device=False, legacy_host=None):
    if budget is not None and (integer(budget, "budget") == 0):
        raise ValueError("budget must be positive")
    if dp_size is not None and integer(dp_size, "dp_size") == 0:
        raise ValueError("dp_size must be positive")
    if legacy_host and not prefix:
        raise ValueError("Legacy traces require --request-prefix; phase cannot be reconstructed")
    batches, devices, syncs, lifecycle = defaultdict(dict), {}, {}, []
    warnings, errors = [], []
    for original in records:
        r = dict(original)
        legacy = r.get("schema") != "batch-trace-light/1"
        if legacy:
            if not legacy_host:
                raise ValueError("Legacy schema requires --legacy-host and --request-prefix")
            r.update(run_id="legacy-selected", host_id=legacy_host,
                session="legacy-%s-%s" % (r.get("pid"), r.get("rank", "lifecycle")),
                component=r.get("role", r.get("component", "worker")), phase="legacy-id-filter")
        elif r.get("run_id") != run_id or r.get("phase") != phase:
            continue
        host, session = r["host_id"], r["session"]
        dp = r.get("dp_rank", 0)
        event = r.get("event")
        identity = (host, session, r.get("chunk_id"))
        if event in {"chunk_start", "chunk_end"}:
            selected = [q for q in r["requests"] if prefix is None or q["request_id"].startswith(prefix)]
            if not selected:
                continue
            if len(selected) != len(r["requests"]):
                raise ValueError("Selected and unrelated requests share a batch; cannot slice its timing")
            if event in batches[identity]:
                raise ValueError("Duplicate chunk event/session")
            batches[identity][event] = r
        elif event == "forward_device" and r.get("chunk_id") is not None:
            if identity in devices:
                raise ValueError("Multiple device intervals for one chunk; choose one representative boundary")
            devices[identity] = r
        elif event == "dp_sync":
            key = (dp, r["sync_id"])
            if key in syncs and syncs[key] != r:
                raise ValueError("Multiple sessions/collectives reuse a DP round; isolate the run")
            syncs[key] = r
        elif "request_id" in r and (prefix is None or r["request_id"].startswith(prefix)):
            lifecycle.append(r)
    if not batches:
        raise ValueError("No selected batches; check run_id/phase or legacy request prefix")
    chunks, requests, origins, sessions = [], {}, {}, defaultdict(set)
    for key, pair in batches.items():
        if set(pair) != {"chunk_start", "chunk_end"}:
            raise ValueError("Unpaired selected batch")
        start, end = pair["chunk_start"], pair["chunk_end"]
        if start["requests"] != end["requests"] or start["start_time_ns"] != end["start_time_ns"]:
            raise ValueError("Batch snapshots differ")
        if not finite(end["duration_ms"]) or end["end_time_ns"] < start["start_time_ns"]:
            raise ValueError("Invalid host interval")
        dp = integer(end["dp_rank"], "dp_rank")
        if dp_size and dp >= dp_size:
            raise ValueError("DP rank outside declared topology")
        sessions[dp].add((key[0], key[1]))
        rows = [request_row(q) for q in end["requests"]]
        if len({q["request_id"] for q in rows}) != len(rows):
            raise ValueError("Duplicate request within batch")
        if len(rows) != end["num_requests"] or sum(q["scheduled_tokens"] for q in rows) != end["total_scheduled_tokens"]:
            raise ValueError("Token/request totals disagree")
        for raw, q in zip(end["requests"], rows):
            if raw.get("token_end", q["token_end"]) != q["token_end"] or raw.get("prefill_tokens", q["prefill_tokens"]) != q["prefill_tokens"]:
                raise ValueError("Invalid token range/prefill count")
        token_count = sum(q["scheduled_tokens"] for q in rows)
        if budget and token_count > budget:
            raise ValueError("Observed scheduled tokens exceed declared budget")
        measured = devices.get(key)
        device_ms = measured.get("device_duration_ms") if measured else None
        if measured and (not finite(device_ms) or measured.get("timing_error")):
            raise ValueError("Invalid device elapsed time")
        if measured and "sync_id" in measured and measured["sync_id"] != end.get("sync_id"):
            raise ValueError("Device and host DP rounds disagree")
        if require_device and measured is None:
            errors.append("Missing device interval for " + str(key))
        if end.get("status") != "ok":
            errors.append("Execution error in " + str(key))
        uid = ":".join(map(str, key))
        chunk = {"uid": uid, "host": key[0], "dp": dp, "start_ns": end["start_time_ns"],
            "end_ns": end["end_time_ns"], "cpu_ms": end["duration_ms"], "device_ms": device_ms,
            "device_scope": measured.get("timing_scope", "legacy boundary") if measured else None,
            "tokens": token_count, "prefill": sum(q["prefill_tokens"] for q in rows),
            "prompt_exposure": sum(q["prompt_tokens"] for q in rows),
            "fill": token_count / budget if budget else None, "round": end.get("sync_id"),
            "requests": rows, "status": end.get("status")}
        chunks.append(chunk)
        origins[key[0]] = min(origins.get(key[0], chunk["start_ns"]), chunk["start_ns"])
        for q in rows:
            req = requests.setdefault(q["request_id"], {"id": q["request_id"], "prompt": q["prompt_tokens"],
                "members": [], "events": []})
            if req["prompt"] != q["prompt_tokens"]:
                raise ValueError("Prompt length changed for the same request id")
            req["members"].append({"batch": uid, "host": chunk["host"], "dp": dp, **q})
    if any(len(s) > 1 for s in sessions.values()):
        raise ValueError("More than one representative worker session for a DP; isolate restarts/TP copies")
    for r in lifecycle:
        if r["request_id"] not in requests:
            continue
        # Output only metadata even when importing a broader external event record.
        when = integer(r["time_ns"], "time_ns")
        requests[r["request_id"]]["events"].append({"event": str(r["event"]),
            "host": r["host_id"], "component": r["component"], "time_ns": when})
        origins.setdefault(r["host_id"], when)
    for chunk in chunks:
        chunk["start_s"] = (chunk.pop("start_ns") - origins[chunk["host"]]) / 1e9
        chunk["end_s"] = (chunk.pop("end_ns") - origins[chunk["host"]]) / 1e9
    chunks.sort(key=lambda c: (c["host"], c["start_s"], c["uid"]))
    for req in requests.values():
        members = req["members"]
        req.update(tokens=sum(q["scheduled_tokens"] for q in members),
                   prefill=sum(q["prefill_tokens"] for q in members),
                   decode=sum(q["scheduled_tokens"] - q["prefill_tokens"] for q in members))
        intervals = sorted((q["token_start"], min(q["token_end"], req["prompt"]))
                           for q in members if q["prefill_tokens"] > 0)
        holes, overlap = False, False
        frontier = intervals[0][0] if intervals else 0
        for begin, end in intervals:
            holes |= begin > frontier
            overlap |= begin < frontier
            frontier = max(frontier, end)
        req.update(range_holes=holes, recompute=overlap, prefill_end=frontier)
        if holes or overlap:
            warnings.append("Range holes/recompute for " + req["id"] + "; check selected phase/resume")
        if len({(q["host"], q["dp"]) for q in members}) > 1:
            warnings.append("Request crosses lanes/hosts: " + req["id"] + "; verify migration identity")
        if strict_prefill and (holes or frontier < req["prompt"]):
            errors.append("Incomplete selected prefill coverage: " + req["id"])
        for event in req["events"]:
            event["time_s"] = (event.pop("time_ns") - origins[event["host"]]) / 1e9
        req["events"].sort(key=lambda e: (e["host"], e["time_s"]))
    if expected is not None and len(requests) != expected:
        errors.append("Selected request count differs from --expected-requests")
    rounds = []
    if dp_size and dp_size > 1:
        grouped = defaultdict(dict)
        for c in chunks:
            if c["round"] is None:
                warnings.append("No cross-DP round id; only cumulative distribution is available")
                continue
            if c["dp"] in grouped[c["round"]]:
                raise ValueError("Duplicate real batch in a DP round")
            grouped[c["round"]][c["dp"]] = c
        for rid, lanes in grouped.items():
            peers = [syncs.get((rank, rid)) for rank in range(dp_size)]
            if any(p is None for p in peers):
                warnings.append("Missing idle/active DP sync peer for round " + str(rid))
                continue
            counts = peers[0]["counts"]
            if len(counts) != dp_size or any(p["counts"] != counts for p in peers):
                raise ValueError("DP sync vectors disagree")
            for n in counts:
                integer(n, "sync count")
            if any(counts[rank] != c["tokens"] for rank, c in lanes.items()):
                raise ValueError("DP shape counts differ from logical scheduled tokens")
            q = [lanes[i]["prefill"] if i in lanes else 0 for i in range(dp_size)]
            exposure = [lanes[i]["prompt_exposure"] if i in lanes else 0 for i in range(dp_size)]
            rounds.append({"id": rid, "q": q, "q_balance": balance(q),
                           "prompt": exposure, "prompt_balance": balance(exposure)})
    totals = [{"dp": i, "tokens": sum(c["tokens"] for c in chunks if c["dp"] == i),
               "prefill": sum(c["prefill"] for c in chunks if c["dp"] == i),
               "prompt_exposure": sum(c["prompt_exposure"] for c in chunks if c["dp"] == i)}
              for i in (range(dp_size) if dp_size else sorted(sessions))]
    if legacy_host:
        warnings.append("Legacy import filtered by request prefix; run_id/phase were not recorded and cannot be proven")
    if len(origins) > 1:
        warnings.append("Host-relative axes only; no cross-host wall-clock alignment or end-to-end latency")
    if any(c["device_ms"] is None for c in chunks):
        warnings.append("Device intervals optional/incomplete; never replaced by CPU timing")
    warnings.append("Prompt exposure repeats per batch; balance/fill is not hardware utilization or throughput gain")
    return {"validation": {"passed": not errors, "errors": errors, "warnings": sorted(set(warnings))},
            "scope": {"run_id": run_id if not legacy_host else "legacy-id-filter", "phase": phase,
                      "dp_size": dp_size, "budget": budget, "host_relative_axes": list(origins),
                      "timing": "CPU execution span; optional supplied device boundary; raw lifecycle events"},
            "stats": {"requests": len(requests), "chunks": len(chunks),
                "device_chunks": sum(c["device_ms"] is not None for c in chunks),
                "tokens": sum(c["tokens"] for c in chunks), "prefill": sum(c["prefill"] for c in chunks),
                "mean_fill": sum(c["fill"] for c in chunks) / len(chunks) if budget else None,
                "q_balance": balance([r["prefill"] for r in totals]) if dp_size else None,
                "verified_dp_rounds": len(rounds)},
            "chunks": chunks, "requests": list(requests.values()), "dp_totals": totals, "rounds": rounds}


PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>请求/批次观测</title><style>
body{font:14px/1.6 system-ui;margin:24px;color:#182940}button,input,select{font:inherit;padding:6px;margin:3px}table{border-collapse:collapse;width:100%}td,th{padding:6px;border:1px solid #d4dce7;text-align:left}pre{white-space:pre-wrap}.box{border:1px solid #d4dce7;padding:12px;margin:12px 0}svg{width:100%;height:240px}tr[data-id]{cursor:pointer}tr:hover{background:#eef5ff}.scroll{overflow:auto;max-height:420px}</style>
<h1>请求／批次观测 · 轻量离线报告</h1><p>逻辑token、CPU窗口、可选设备间隔分别统计；DP/预算不是硬件利用率。不同主机只看各自相对时间轴。</p>
<div id="summary" class="box"></div><pre id="warnings"></pre>
<h2>1 批次：点击行查看成员，再点击成员追踪请求</h2>
<input id="filter" placeholder="请求ID/批次ID"><select id="host"></select><label><input id="under" type="checkbox">仅未满批</label>
<svg id="timeline" viewBox="0 0 1100 240"></svg><p>横轴：所选主机的相对墙钟秒；条形是CPU执行窗口，不是设备绝对时间线。</p>
<div class="scroll"><table id="batches"></table></div><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button><div id="members" class="box"></div>
<h2>2 请求：范围／参与批次／原始生命周期事件</h2><div id="request" class="box">点击成员或输入request ID。</div>
<h2>3 DP分配：同轮仅显示已通过peer/counts验收者</h2><div class="scroll"><table id="totals"></table><table id="rounds"></table></div>
<script type="application/json" id="data">__DATA__</script><script>
'use strict';const D=JSON.parse(document.getElementById('data').textContent),E=id=>document.getElementById(id);let page=0;
const text=(tag,s)=>{let n=document.createElement(tag);n.textContent=String(s??'—');return n;},fmt=n=>n==null?'—':Number(n).toFixed(3),pct=n=>n==null?'—':(n*100).toFixed(1)+'%';
function table(node,headers,rows,click){node.replaceChildren();let h=node.insertRow();headers.forEach(s=>h.appendChild(text('th',s)));rows.forEach((r,i)=>{let tr=node.insertRow();r.forEach(s=>tr.appendChild(text('td',s)));if(click){tr.dataset.id=i;tr.onclick=()=>click(i);}});}
E('summary').textContent=JSON.stringify({validation:D.validation.passed,scope:D.scope,stats:D.stats},null,2);E('warnings').textContent=D.validation.errors.concat(D.validation.warnings).join('\n');
D.scope.host_relative_axes.forEach(h=>{let o=text('option',h);o.value=h;E('host').appendChild(o);});
function request(id){let r=D.requests.find(x=>x.id===id);if(!r)return;let n=E('request');n.replaceChildren(text('h3',id),text('p','Prompt '+r.prompt+' · Prefill计算 '+r.prefill+' · Decode计算 '+r.decode+' · range holes '+r.range_holes+' · recompute '+r.recompute));let t=document.createElement('table');n.appendChild(t);table(t,['Host/DP','Token范围','Scheduled/Prefill','Admission','批次'],r.members.map(m=>[m.host+'/'+m.dp,'['+m.token_start+','+m.token_end+')',m.scheduled_tokens+'/'+m.prefill_tokens,m.admission,m.batch]),i=>batch(D.chunks.find(c=>c.uid===r.members[i].batch)));let a=document.createElement('table');n.appendChild(text('p','以下是原始边界事件，不自动补全缺失的等待段，不跨主机相加。'),a);table(a,['Host','Component','相对秒','Event'],r.events.map(e=>[e.host,e.component,fmt(e.time_s),e.event]));}
function batch(c){if(!c)return;let n=E('members');n.replaceChildren(text('h3',c.uid),text('p','CPU '+fmt(c.cpu_ms)+' ms · Device '+fmt(c.device_ms)+' ms · scope '+(c.device_scope??'未采')));let t=document.createElement('table');n.appendChild(t);table(t,['Request','Prompt','Token范围','Scheduled/Prefill','Stage'],c.requests.map(r=>[r.request_id,r.prompt_tokens,'['+r.token_start+','+r.token_end+')',r.scheduled_tokens+'/'+r.prefill_tokens,r.stage]),i=>request(c.requests[i].request_id));}
function timeline(rows){let s=E('timeline');s.replaceChildren();if(!rows.length)return;let a=rows.reduce((n,c)=>Math.min(n,c.start_s),Infinity),b=rows.reduce((n,c)=>Math.max(n,c.end_s),-Infinity),lanes=[...new Set(rows.map(c=>c.dp))];let width=Math.max(.000001,b-a);function add(tag,attrs,value){let n=document.createElementNS('http://www.w3.org/2000/svg',tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(value!=null)n.textContent=value;s.appendChild(n);return n;}for(let i=0;i<5;i++){let x=90+i*245;add('line',{x1:x,x2:x,y1:10,y2:210,stroke:'#ddd'});add('text',{x,y:235},fmt(a+i*width/4));}lanes.forEach((dp,i)=>add('text',{x:4,y:35+i*170/lanes.length},'DP'+dp));rows.forEach(c=>{let y=20+lanes.indexOf(c.dp)*170/lanes.length;let n=add('rect',{x:90+(c.start_s-a)/width*980,y,width:Math.max(1,(c.end_s-c.start_s)/width*980),height:Math.min(25,130/lanes.length),fill:c.status==='ok'?'#3379aa':'#c44'});let title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent=c.uid+' tokens='+c.tokens+' CPU='+fmt(c.cpu_ms);n.appendChild(title);n.onclick=()=>batch(c);});}
function render(){let f=E('filter').value,host=E('host').value,rows=D.chunks.filter(c=>c.host===host&&(!E('under').checked||(c.fill!=null&&c.fill<1))&&(!f||c.uid.includes(f)||c.requests.some(r=>r.request_id.includes(f))));page=Math.min(page,Math.max(0,Math.ceil(rows.length/20)-1));let slice=rows.slice(page*20,page*20+20);table(E('batches'),['Batch','DP','Start/End s','Scheduled/Prefill','Fill','CPU ms','Device ms','Round'],slice.map(c=>[c.uid,c.dp,fmt(c.start_s)+'/'+fmt(c.end_s),c.tokens+'/'+c.prefill,pct(c.fill),fmt(c.cpu_ms),fmt(c.device_ms),c.round]),i=>batch(slice[i]));E('page').textContent=' '+(page+1)+' / '+Math.max(1,Math.ceil(rows.length/20));E('prev').disabled=page===0;E('next').disabled=(page+1)*20>=rows.length;timeline(rows);if(D.requests.some(r=>r.id===f))request(f);}
['filter','host','under'].forEach(id=>{E(id).oninput=()=>{page=0;render();};});E('prev').onclick=()=>{page--;render();};E('next').onclick=()=>{page++;render();};
table(E('totals'),['DP','Scheduled','Prefill','Prompt exposure'],D.dp_totals.map(r=>[r.dp,r.tokens,r.prefill,r.prompt_exposure]));table(E('rounds'),['Round','Q各路','Q balance','Prompt各路','Prompt balance'],D.rounds.map(r=>[r.id,r.q.join('/'),pct(r.q_balance),r.prompt.join('/'),pct(r.prompt_balance)]));render();
</script></html>'''


def render(data):
    # Prevent JSON data from closing the script tag; DOM values use textContent.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c").replace("&", r"\u0026")
    return PAGE.replace("__DATA__", payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run-id")
    p.add_argument("--phase", default="formal")
    p.add_argument("--request-prefix")
    p.add_argument("--legacy-host", help="Assert one clock host for imported legacy traces")
    p.add_argument("--dp-size", type=int)
    p.add_argument("--budget", type=int)
    p.add_argument("--expected-requests", type=int)
    p.add_argument("--strict-prefill", action="store_true")
    p.add_argument("--require-device", action="store_true")
    args = p.parse_args()
    if not args.legacy_host and not args.run_id:
        p.error("--run-id required for the generic schema")
    if args.output.exists():
        p.error("output already exists; choose a new directory")
    data = analyze(load(args.input), run_id=args.run_id, phase=args.phase, prefix=args.request_prefix,
        dp_size=args.dp_size, budget=args.budget, expected=args.expected_requests,
        strict_prefill=args.strict_prefill, require_device=args.require_device, legacy_host=args.legacy_host)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "analysis.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    (args.output / "report.html").write_text(render(data), encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "validation": data["validation"], "stats": data["stats"]}, ensure_ascii=False, indent=2))
    if not data["validation"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
