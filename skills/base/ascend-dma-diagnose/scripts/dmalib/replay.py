"""Offline import of private history or an explicitly invented public demo."""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import statistics

from .util import atomic_json,digest,relative,software_context


def validate_legacy(records):
    if any(row.get('measurement_kind')=='synthetic_fixture' or row.get('data_origin')=='synthetic' for row in records):
        raise ValueError('Synthetic data cannot be imported as historical hardware evidence')
    if not records or records[0].get('type') not in ('run_meta','meta') or records[-1].get('type')!='summary':
        raise ValueError('Historical case is not complete')
    if any(r.get('type') in ('error','fatal','unsupported') for r in records):raise ValueError('Historical case contains failure')
    meta,old=records[0],records[-1];config=meta.get('case') or meta.get('config')
    if not isinstance(config,dict) or old.get('verified') is not True:raise ValueError('Historical metadata/verification absent')
    cards=old.get('card_ids') or config.get('cards') or config.get('selected_cards')
    if not cards or len(set(cards))!=len(cards):raise ValueError('Missing historical card set')
    cards=sorted(cards);directions=config.get('directions') or {str(n):config['direction'] for n in cards}
    if set(directions)!={str(n) for n in cards} or set(directions.values())-{'H2D','D2H','HD'}:raise ValueError('Invalid historical directions')
    mib,iters,warmup,repeats=(config[k] for k in ('mib','iters','warmup','repeats'))
    if any(type(n) is not int or n<=0 for n in (mib,iters,warmup,repeats)):raise ValueError('Invalid historical measurement parameters')
    samples=[r for r in records if r.get('type')=='sample']
    expected={(rank,repeat) for rank in cards for repeat in range(repeats)}
    pairs=[(r['rank'],r['repeat']) for r in samples]
    if len(pairs)!=len(expected) or set(pairs)!=expected:raise ValueError('Historical samples incomplete/duplicated')
    verified=[r['rank'] for r in records if r.get('type')=='verified' and r.get('verified') is True]
    if sorted(verified)!=cards:raise ValueError('Historical data validation is incomplete')
    workers=[r for r in records if r.get('type')=='worker_meta']
    if sorted(r['rank'] for r in workers)!=cards:raise ValueError('Historical worker metadata incomplete')
    bdfs=meta.get('rank_bdfs')
    for row in samples:
        rank=row['rank'];b=row['bytes'];expected_bytes=mib*2**20*iters*(2 if directions[str(rank)]=='HD' else 1)
        duration=row['end_s']-row['start_s']
        if b!=expected_bytes or not math.isfinite(duration) or duration<=0 or not math.isclose(duration,row['wall_s'],rel_tol=1e-8) or not math.isclose(b/duration/1e9,row['GBs'],rel_tol=1e-8):raise ValueError('Historical bytes/timing/bandwidth do not reconcile')
        if bdfs and row['bdf']!=bdfs[rank]:raise ValueError('Historical BDF mismatch')
    rates={str(n):statistics.median(r['GBs'] for r in samples if r['rank']==n) for n in cards}
    oldrates=old.get('card_GBs');oldrates=dict(zip(map(str,cards),oldrates)) if isinstance(oldrates,list) else oldrates
    if set(oldrates)!=set(rates) or any(not math.isclose(oldrates[n],rates[n],rel_tol=1e-8) for n in rates):raise ValueError('Historical per-card summary changed')
    totals=[]
    for repeat in range(repeats):
        rr=[r for r in samples if r['repeat']==repeat];start=min(r['start_s'] for r in rr);end=max(r['end_s'] for r in rr)
        total=sum(r['bytes'] for r in rr)/(end-start)/1e9;totals.append(total)
        group=[r for r in records if r.get('type')=='group_trial' and r['repeat']==repeat]
        if group:
            if len(group)!=1 or not math.isclose(group[0]['total_GBs'],total,rel_tol=1e-8):raise ValueError('Historical group timing changed')
    total=statistics.median(totals)
    # Legacy serial solo campaigns contain multiple sequential cards and no group
    # wall time. They must be split before this importer can compare concurrency.
    if len(cards)>1 and old.get('mode')=='solo':raise ValueError('Split legacy multi-card serial campaigns before importing')
    if old.get('total_GBs') is not None and not math.isclose(old['total_GBs'],total,rel_tol=1e-8):raise ValueError('Historical total summary changed')
    case_id=config.get('name') or config.get('id') or 'historical-'+digest(config)[:12]
    if any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._' for ch in case_id):raise ValueError('Unsafe historical case ID')
    event=bool(config.get('record_events',False))
    case=dict(id=case_id,cards=cards,mode='solo' if len(cards)==1 else 'concurrent',purpose='historical-control',memory=config.get('memory','pinned'),directions=directions,backend='torch',mib=mib,iters=iters,warmup=warmup,repeats=repeats,cpu_node=config.get('cpu_node'),memory_node=config.get('memory_node'),event_timing=event)
    summary=dict(type='summary',case_id=case_id,verified=True,cards=cards,card_GBs=rates,total_GBs=total,group_trial_GBs=totals,measurement_kind='historical_replay')
    from .benchmark import timing_profile
    summary['timing_profile']=timing_profile([r for r in records if r.get('type')=='sample'])
    return case,summary



def validate_synthetic(item):
    """Verify invented arithmetic only; never claim a hardware/content check."""
    from .benchmark import normalize_case,timing_profile
    if not isinstance(item,dict) or not isinstance(item.get('samples'),list):
        raise ValueError('Synthetic item needs a case and samples')
    case=normalize_case(item['case']);samples=item['samples']
    expected={(rank,repeat) for rank in case['cards'] for repeat in range(case['repeats'])}
    pairs=[(row.get('rank'),row.get('repeat')) for row in samples]
    if len(pairs)!=len(expected) or set(pairs)!=expected:raise ValueError('Synthetic sample coverage incomplete or duplicated')
    for row in samples:
        if row.get('type')!='sample' or row.get('measurement_kind')!='synthetic_fixture':
            raise ValueError('Synthetic samples must retain their origin label')
        direction=case['directions'][str(row['rank'])]
        size=case['mib']*2**20*case['iters']*(2 if direction=='HD' else 1)
        values=[row.get(k) for k in ('start_s','end_s','wall_s','GBs')]
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in values):raise ValueError('Nonfinite synthetic timing')
        duration=row['end_s']-row['start_s']
        if (row.get('direction')!=direction or row.get('bytes')!=size or duration<=0
                or not math.isclose(duration,row['wall_s'],rel_tol=1e-8)
                or not math.isclose(size/duration/1e9,row['GBs'],rel_tol=1e-8)):
            raise ValueError('Synthetic bytes/timing/bandwidth do not reconcile')
        for first,last,total in (('enqueue_wall_s','final_sync_wall_s','wall_s'),('enqueue_cpu_s','final_sync_cpu_s','process_cpu_s')):
            if all(row.get(k) is not None for k in (first,last,total)):
                if any(not math.isfinite(row[k]) or row[k]<0 for k in (first,last,total)) or not math.isclose(row[first]+row[last],row[total],rel_tol=1e-8):
                    raise ValueError('Synthetic phase arithmetic inconsistent')
    totals=[]
    for repeat in range(case['repeats']):
        rows=[row for row in samples if row['repeat']==repeat]
        totals.append(sum(row['bytes'] for row in rows)/(max(row['end_s'] for row in rows)-min(row['start_s'] for row in rows))/1e9)
    summary=dict(type='summary',case_id=case['id'],verified=False,hardware_verified=False,arithmetic_verified=True,
        measurement_kind='synthetic_fixture',cards=case['cards'],
        card_GBs={str(rank):statistics.median(row['GBs'] for row in samples if row['rank']==rank) for rank in case['cards']},
        total_GBs=statistics.median(totals),group_trial_GBs=totals,timing_profile=timing_profile(samples))
    return case,summary


def validate_synthetic_records(records):
    if (not records or records[0].get('type')!='meta' or records[-1].get('type')!='summary'
            or records[0].get('measurement_kind')!='synthetic_fixture' or records[0].get('data_origin')!='synthetic'):
        raise ValueError('Synthetic framing/origin label missing')
    case,summary=validate_synthetic(dict(case=records[0]['case'],samples=records[1:-1]))
    from .benchmark import _match
    _match(records[-1],summary,'synthetic summary')
    return case,summary


def replay(input_file,out):
    input_file=Path(input_file);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    data=json.loads(input_file.read_text(encoding='utf-8'))
    synthetic=data.get('format')=='ascend-dma-synthetic-v1'
    if not synthetic and data.get('data_origin')=='synthetic':
        raise ValueError('Synthetic origin cannot be relabeled as historical measurements')
    if not synthetic and data.get('format')!='ascend-dma-legacy-redacted-v0':
        raise ValueError('Unsupported replay format; use an explicit versioned importer')
    if synthetic and data.get('data_origin')!='synthetic':raise ValueError('Synthetic origin declaration missing')
    topology=copy.deepcopy(data['topology']);provenance=topology.setdefault('provenance',{})
    provenance['replay_is_new_measurement']=False;provenance['replay_source_sha256']=digest(input_file)
    if synthetic:
        provenance.update(data_origin='synthetic',real_machine_derived=False)
        topology.setdefault('warnings',[]).append('SYNTHETIC: invented topology and timings; no hardware measurement or physical connection evidence.')
    else:
        topology.setdefault('warnings',[]).append('Private historical import; not a new hardware measurement.')
    atomic_json(out/'topology.json',topology);results=[]
    (out/'results').mkdir(exist_ok=True);(out/'cases').mkdir(exist_ok=True);(out/'receipts').mkdir(exist_ok=True)
    for item in data['cases']:
        if synthetic:
            case,summary=validate_synthetic(item)
            meta=dict(type='meta',measurement_kind='synthetic_fixture',data_origin='synthetic',case=case,
                      notice='Invented arithmetic demonstration; no runtime mapping or hardware validation.')
            records=[meta]+copy.deepcopy(item['samples'])+[summary]
        else:
            records=item['records'];case,summary=validate_legacy(records)
        raw=out/'results'/(case['id']+'.jsonl')
        if raw.exists():raise FileExistsError(raw)
        raw.write_text(''.join(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n' for row in records),encoding='utf-8')
        atomic_json(out/'cases'/(case['id']+'.json'),case)
        receipt=out/'receipts'/(case['id']+'.json')
        kind='synthetic_fixture' if synthetic else 'historical_replay'
        status='synthetic' if synthetic else 'complete'
        atomic_json(receipt,dict(case_id=case['id'],status=status,measurement_kind=kind,raw_sha256=digest(raw),
            source_sha256=digest(input_file),hardware_verified=False if synthetic else None,
            arithmetic_verified=True if synthetic else None,
            validation='Invented sample arithmetic only; no hardware or content validation.' if synthetic else
                'Private historical samples and recorded validation reconciled; not a live execution receipt'))
        results.append(dict(case=case,status=status,summary=summary,raw_path=relative(raw,out),
            receipt_path=relative(receipt,out),host=topology.get('host'),measurement_kind=kind,
            software_context=dict(status='synthetic',fingerprint=None) if synthetic else software_context(records)))
    atomic_json(out/'results.json',results);atomic_json(out/'replay-source.json',data)
    return topology,results
