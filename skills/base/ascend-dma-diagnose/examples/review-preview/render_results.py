#!/usr/bin/env python3
"""Render the public, rounded input CSV only; never reads machine evidence.

Optional figure-generation dependency: matplotlib. Not used by the DMA runner.
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
with (out/'normalized-results.csv').open(newline='',encoding='utf-8') as stream:
    rows=list(csv.DictReader(stream))
directions=['H2D','D2H','H2D+D2H']; memories=['pinned','pageable']
values={(r['memory'],r['direction']):float(r['relative_bandwidth']) for r in rows}
assert set(values)=={(m,d) for m in memories for d in directions}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(11.2,6.2)); fig.patch.set_facecolor('#f5f8fc');ax.set_facecolor('#f5f8fc')
colors=['#087f8c','#eea247'];positions=list(range(3));width=.30
for index,memory in enumerate(memories):
    rates=[values[memory,d] for d in directions]
    bars=ax.bar([x+(index-.5)*width for x in positions],rates,width=width,label=memory,color=colors[index],zorder=3)
    for bar,value in zip(bars,rates):
        ax.text(bar.get_x()+bar.get_width()/2,value+.035,f'{value:.2f}x',ha='center',fontweight='bold',color='#20344b')
ax.axhline(1,color='#64748b',linestyle='--',linewidth=1.3,label='paired solo baseline = 1.00')
ax.set_xticks(positions,directions);ax.set_ylim(0,1.18);ax.set_ylabel('Relative per-device bandwidth')
ax.grid(axis='y',color='#d9e3ed',linewidth=.8,zorder=0);ax.legend(loc='upper right',frameon=True,facecolor='#f5f8fc',edgecolor='none',framealpha=1,fontsize=10)
fig.suptitle('Real measurement | normalized disclosure',x=.105,ha='left',fontsize=20,fontweight='bold',color='#19374c')
ax.set_title('Median of paired per-device concurrent / solo ratios',loc='left',fontsize=12,color='#52677e',pad=20)
fig.text(.105,.08,'One controlled snapshot; rounded to 2 decimals. No machine identity, device count or topology disclosed.',fontsize=10,color='#52677e')
fig.text(.105,.045,'H2D+D2H: both numerator and denominator use combined bidirectional throughput. Not a hardware-limit claim.',fontsize=9.5,color='#52677e')
fig.subplots_adjust(top=.79,bottom=.20,left=.105,right=.96)
fig.savefig(out/'normalized-results.png',dpi=180,metadata={'Software':'matplotlib','Description':'Real measurement, normalized and aggregated; no topology'})
fig.savefig(out/'normalized-results.svg',metadata={'Date':None,'Creator':'matplotlib','Title':'Real measurement | normalized disclosure','Description':'Rounded aggregate per-device concurrent/paired-solo ratios; no hardware topology'})
plt.close(fig)
