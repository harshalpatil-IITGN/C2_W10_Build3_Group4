"""Regenerate the validation threshold trade-off chart with one command."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'results/val/tradeoff_data.json').read_text())
x=[r['threshold'] for r in data]
fig,axes=plt.subplots(2,3,figsize=(15,8))
plots=[('cost','Cost per 1,000 messages (Rs)',None),
       ('auto_share','Auto-routed share',None),
       ('fraud_missed_rate','Fraud wrong-queue rate',4/240),
       ('oos_auto_rate','Out-of-scope auto-route rate',.10),
       ('misroute_rate','Misroutes among auto-routed',.03)]
for ax,(key,label,limit) in zip(axes.flat,plots):
    ax.plot(x,[r[key] for r in data],marker='o',linewidth=1.8)
    if limit is not None:
        ax.axhline(limit,linestyle='--',linewidth=1.5,label=f'client limit = {limit:.2%}')
        ax.legend()
    if key == 'auto_share': ax.set_title('Client minimum: 70% (no dashed line)')
    ax.set_xlabel('Global queue-probability cut-off')
    ax.set_ylabel(label)
    ax.grid(True,alpha=.3)
axes.flat[-1].axis('off')
fig.suptitle('Validation-only threshold trade-off — TF-IDF + Logistic Regression')
fig.tight_layout()
out=ROOT/'results/val/threshold_tradeoff.png'
fig.savefig(out,dpi=180,bbox_inches='tight')
print(f'Saved {out}')
