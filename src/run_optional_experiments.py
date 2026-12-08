"""Optional Tuesday stretch experiments: character grams and OOS as class 78."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import run_tuesday as base

ROOT=base.ROOT
tr,va,mapping=base.read_data()
texts=tr.text.astype(str).tolist(); y=tr.intent.astype(str).tolist()
vtexts=va.text.astype(str).tolist(); ids=va.id.astype(str).tolist()
config=json.loads((ROOT/'config/thresholds.json').read_text())
t=float(config['global_threshold'])
# Character 3-to-5 grams; optional because the brief says droppable if behind.
print('Training character 3-5 gram model...',flush=True)
cvec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),sublinear_tf=True,min_df=2,max_features=250000)
cX=cvec.fit_transform(texts)
cm=LogisticRegression(max_iter=500,solver='saga',tol=1e-3,C=4.0)
with threadpool_limits(limits=1): cm.fit(cX,y)
cp=cm.predict_proba(cvec.transform(vtexts)); cqp=np.zeros((len(va),len(base.QUEUES)))
for j,label in enumerate(cm.classes_): cqp[:,base.QUEUES.index(mapping[label])]+=cp[:,j]
cf=ROOT/'results/val/ablation_char_3_5.csv';base.make_predictions(ids,cqp,cf,threshold=t)
base.score(cf,'ablation_char_3_5',{'experiment':'character n-grams 3-5','threshold_reused_for_comparison':t})
# OOS as 78th class: probability of OUT_OF_SCOPE >= best queue probability => HUMAN.
print('Training 78-class model with OUT_OF_SCOPE...',flush=True)
oos=pd.read_csv(ROOT/'data/oos_train.csv').fillna('')
tr78=pd.concat([tr[['text','intent']],oos.assign(intent='OUT_OF_SCOPE')[['text','intent']]],ignore_index=True)
ov,om=base.model_fit(tr78.text.astype(str).tolist(),tr78.intent.astype(str).tolist())
oq,op=base.queue_probabilities(om,ov,vtexts,mapping,has_oos=True)
of=ROOT/'results/val/ablation_oos_78th_class.csv';base.make_predictions(ids,oq,of,threshold=t,oos_prob=op)
base.score(of,'ablation_oos_78th_class',{'experiment':'77 intents + OUT_OF_SCOPE as 78th class','oos_rule':'HUMAN when P(OOS) >= maximum queue probability','threshold_reused_for_comparison':t})
print('Optional experiments complete.')
