#!/usr/bin/env python3
"""Generate an invented demo; takes no machine capture or historical data input.

All nodes, connections and sample durations below are hand-written test values.
This is not a transformation or anonymization of a real topology or measurement.
"""
import argparse
import json
from pathlib import Path


def build():
    devices={}
    def node(bdf,parent=None,kind='bridge',role='bridge',root='fefe:40',numa=5):
        devices[bdf]=dict(bdf=bdf,parent_bdf=parent,root_bus=root,cpu_socket=7,numa_node=numa,
            kind=kind,role=role,name='FICTIONAL '+kind.upper(),vendor_id='0xffff',device_id='0xffff',dsn=None,
            link=dict(current_speed_gt_s=8,current_width=8,max_speed_gt_s=8,max_width=8),
            evidence_refs=['synthetic:handwritten-example'])
    node('fefe:40:00.0',kind='host',role='host')
    node('fefe:40:01.0',role='root_port')
    node('fefe:41:00.0','fefe:40:01.0',role='switch_upstream')
    node('fefe:42:02.0','fefe:41:00.0',role='switch_downstream')
    node('fefe:47:00.0','fefe:42:02.0',kind='npu',role='endpoint')
    node('fefe:42:04.0','fefe:41:00.0',role='switch_downstream')
    node('fefe:43:07.0','fefe:42:04.0')
    node('fefe:48:00.0','fefe:43:07.0',kind='npu',role='endpoint')
    node('fefe:40:03.0',role='root_port')
    node('fefe:49:00.0','fefe:40:03.0',kind='nic',role='endpoint')
    node('fefe:a0:02.0',role='root_port',root='fefe:a0',numa=9)
    node('fefe:a7:00.0','fefe:a0:02.0',kind='npu',role='endpoint',root='fefe:a0',numa=9)
    node('fefe:a0:06.0',role='root_port',root='fefe:a0',numa=9)
    node('fefe:ac:00.0','fefe:a0:06.0',kind='nvme',role='endpoint',root='fefe:a0',numa=9)
    node('fefe:40:1f.0',kind='other',role='other')
    npus=['fefe:47:00.0','fefe:48:00.0','fefe:a7:00.0']
    topology=dict(schema_version='1.0',host='FICTIONAL-DEMO-NOT-A-MACHINE',
        collected_at=None,cpu=dict(vendor='FICTIONAL',family=0,model=0,model_name='FICTIONAL CPU FOR DEMO',
                                  architecture='fictional',sockets=1,socket_ids=[7]),
        numa_nodes=[dict(id=5,socket=7,cpus=[10,11],memory_total_kib=1048576),
                    dict(id=9,socket=7,cpus=[12,13],memory_total_kib=1048576)],
        roots=[dict(root_bus='fefe:40',cpu_socket=7,numa_node=5),dict(root_bus='fefe:a0',cpu_socket=7,numa_node=9)],
        devices=devices,npu_devices=[dict(logical_id=i,physical_id=i,bdf=bdf,mapping_verified=False,
                                        mapping_source='synthetic_not_runtime_discovery') for i,bdf in enumerate(npus)],
        io_mapping=[],commands=[],warnings=['SYNTHETIC: invented nodes, edges and timings; no real system was captured.'],
        provenance=dict(data_origin='synthetic',replay_is_new_measurement=False,
                        generator='tests/make_synthetic_demo.py',real_machine_derived=False))
    cases=[]
    def case(name,cards,directions,duration,event=False):
        cfg=dict(id=name,cards=cards,mode='solo' if len(cards)==1 else 'concurrent',purpose='synthetic-demo',
                 memory='pinned',backend='torch',mib=8,iters=4,warmup=1,repeats=3,cpu_node=None,
                 memory_node=None,event_timing=event,directions=dict(zip(map(str,cards),directions)))
        samples=[]
        for repeat,factor in enumerate((1.0,1.02,.98)):
            for index,rank in enumerate(cards):
                direction=cfg['directions'][str(rank)]
                start=100.0+repeat*2+index*.0001;end=start+duration*factor;wall=end-start
                size=(8<<20)*4*(2 if direction=='HD' else 1)
                enqueue=.00025
                samples.append(dict(type='sample',measurement_kind='synthetic_fixture',rank=rank,bdf=npus[rank],
                    direction=direction,repeat=repeat,bytes=size,start_s=start,end_s=end,wall_s=wall,GBs=size/wall/1e9,
                    enqueue_wall_s=enqueue,final_sync_wall_s=wall-enqueue,process_cpu_s=wall*.1,
                    enqueue_cpu_s=wall*.02,final_sync_cpu_s=wall*.08,
                    h2d_event_ms=wall*400 if event and direction in ('H2D','HD') else None,
                    d2h_event_ms=wall*900 if event and direction in ('D2H','HD') else None))
        cases.append(dict(case=cfg,samples=samples))
    case('demo-solo-in',[0],['H2D'],.006)
    case('demo-solo-out',[0],['D2H'],.005)
    case('demo-solo-duplex',[0],['HD'],.009,True)
    case('demo-common-in',[0,1],['H2D','H2D'],.009)
    case('demo-common-out',[0,1],['D2H','D2H'],.009)
    case('demo-common-duplex',[0,1],['HD','HD'],.015,True)
    case('demo-separate-in',[0,2],['H2D','H2D'],.006)
    case('demo-separate-out',[0,2],['D2H','D2H'],.005)
    case('demo-separate-duplex',[0,2],['HD','HD'],.009,True)
    case('demo-opposed-a',[0,1],['H2D','D2H'],.006,True)
    case('demo-opposed-b',[0,1],['D2H','H2D'],.006,True)
    return dict(format='ascend-dma-synthetic-v1',data_origin='synthetic',
        notice='Invented example only. No host, topology, device mapping, time or bandwidth comes from a real machine.',
        topology=topology,cases=cases)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,help='Write the entirely invented JSON demo')
    args=parser.parse_args();out=Path(args.out)
    if out.exists():raise FileExistsError('Choose a new output; existing data is preserved')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(build(),ensure_ascii=False,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
