"""Tuesday baseline and validation-only experiments for Build 3."""
from __future__ import annotations
import json, subprocess, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from nltk.stem import PorterStemmer
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / 'client' / 'accept.py'
TRAIN = ROOT / 'data' / 'splits' / 'train.csv'
VAL = ROOT / 'data' / 'splits' / 'val.csv'
OOS_TRAIN = ROOT / 'data' / 'oos_train.csv'
INTENT_MAP_FILE = ROOT / 'client' / 'intent_to_queue.csv'
QUEUES = ['FRAUD','CARDS','CHARGES','TRANSFERS','TOPUPS','ACCOUNT','CASH']


def read_data():
    tr, va = pd.read_csv(TRAIN).fillna(''), pd.read_csv(VAL).fillna('')
    mapping_df = pd.read_csv(INTENT_MAP_FILE)
    mapping = dict(zip(mapping_df.intent.astype(str), mapping_df.queue.astype(str)))
    if tr.intent.nunique() != 77:
        raise ValueError(f'Expected 77 training intents; found {tr.intent.nunique()}')
    if not set(tr.intent).issubset(mapping):
        raise ValueError('Training file contains intents missing from client/intent_to_queue.csv')
    return tr, va, mapping


def queue_probabilities(model, vectorizer, texts, mapping, has_oos=False):
    X = vectorizer.transform(texts)
    probs = model.predict_proba(X)
    classes = list(model.classes_)
    qprobs = np.zeros((len(texts), len(QUEUES)), dtype=float)
    oos_prob = np.zeros(len(texts), dtype=float)
    for j, label in enumerate(classes):
        if label == 'OUT_OF_SCOPE':
            oos_prob += probs[:, j]
        else:
            q = mapping[label]
            qprobs[:, QUEUES.index(q)] += probs[:, j]
    return qprobs, oos_prob


def make_predictions(ids, qprobs, out_path, threshold=0.0, queue_thresholds=None,
                     fraud_low=None, fraud_high=None, oos_prob=None):
    best_idx = qprobs.argmax(axis=1)
    best_q = np.array(QUEUES, dtype=object)[best_idx]
    best_p = qprobs.max(axis=1)
    pred = []
    for i, q in enumerate(best_q):
        if oos_prob is not None and oos_prob[i] >= best_p[i]:
            pred.append('HUMAN'); continue
        if fraud_low is not None:
            fp = qprobs[i, QUEUES.index('FRAUD')]
            if fp >= fraud_high:
                pred.append('FRAUD'); continue
            if fp >= fraud_low:
                pred.append('HUMAN'); continue
        cut = queue_thresholds[q] if queue_thresholds else threshold
        pred.append(q if best_p[i] >= cut else 'HUMAN')
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'id': ids, 'queue': pred}).to_csv(out_path, index=False)
    return pred


def score(pred_path, name, extra=None):
    # Import the supplied, unmodified client scorer and call its exact scoring functions.
    # This is the same logic as `python client/accept.py score`, without spawning
    # a new interpreter for every threshold candidate.
    import importlib.util
    spec = importlib.util.spec_from_file_location("client_accept", CLIENT)
    accept = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(accept)
    gold = accept.load_gold(VAL)
    pred = accept.load_pred(pred_path, gold)
    metrics = accept.metrics(gold, pred)
    accept.show(f"Scored {pred_path} against {VAL}", metrics)
    out = ROOT / 'results' / 'val' / f'{name}.json'
    data = accept.summary(metrics, gold=str(VAL), pred=str(pred_path),
                          scoring_source='client/accept.py')
    if extra:
        data.update(extra)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + '\n')
    print(f'Saved {out}', flush=True)
    return data


def model_fit(train_text, train_y, balanced=False, vectorizer=None):
    if vectorizer is None:
        vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words=None,
                                     lowercase=True, strip_accents='unicode',
                                     sublinear_tf=True, min_df=1)
    X = vectorizer.fit_transform(train_text)
    model = LogisticRegression(max_iter=2000, solver='lbfgs', C=4.0,
                               class_weight='balanced' if balanced else None)
    with threadpool_limits(limits=1):
        model.fit(X, train_y)
    return vectorizer, model


def basic_metrics(gold, pred):
    n=len(gold); auto=[i for i in range(n) if pred[i]!='HUMAN']
    mis=[i for i in auto if pred[i]!=gold[i]]
    fraud=[i for i in range(n) if gold[i]=='FRAUD']
    fraud_missed=[i for i in fraud if pred[i] not in ('FRAUD','HUMAN')]
    oos=[i for i in range(n) if gold[i]=='OUT_OF_SCOPE']
    oos_auto=[i for i in oos if pred[i]!='HUMAN']
    humans=n-len(auto)
    cost=(40*len(mis)+12*humans+2000*len(fraud_missed))/n*1000
    return {'n':n,'auto':len(auto),'mis':len(mis),'fraud':len(fraud),'fraud_missed':len(fraud_missed),
            'oos':len(oos),'oos_auto':len(oos_auto),'humans':humans,'cost':cost,
            'auto_share':len(auto)/n,'misroute_rate':len(mis)/len(auto) if auto else 0,
            'fraud_missed_rate':len(fraud_missed)/len(fraud) if fraud else 0,
            'oos_auto_rate':len(oos_auto)/len(oos) if oos else 0}


def run():
    tr, va, mapping = read_data()
    texts=tr.text.astype(str).tolist(); y=tr.intent.astype(str).tolist()
    vtexts=va.text.astype(str).tolist(); ids=va.id.astype(str).tolist(); gold=va.queue.astype(str).tolist()
    print(f'Training rows={len(tr)}, validation rows={len(va)}, intents={tr.intent.nunique()}')
    print('Main model input: raw_text copied to data/splits/*.csv; no stop-word list; word uni/bi-grams.')

    # T1: unweighted and balanced 77-intent logistic regression.
    comparisons={}
    fitted={}
    for balanced, tag in [(False,'unbalanced'),(True,'balanced')]:
        vec, clf=model_fit(texts,y,balanced=balanced)
        qp, _=queue_probabilities(clf,vec,vtexts,mapping)
        predfile=ROOT/'results'/'val'/f'{tag}_argmax.csv'
        make_predictions(ids,qp,predfile,threshold=0.0)
        result=score(predfile,f'{tag}_argmax',{'class_weight':'balanced' if balanced else None,
                                                'training_class_count':int(len(clf.classes_))})
        comparisons[tag]=result
        fitted[tag]=(vec,clf,qp)
    (ROOT/'results'/'val'/'class_weight_comparison.json').write_text(json.dumps(comparisons,indent=2)+'\n')

    # Select unweighted as the reference baseline; retain balanced numbers above.
    vec, clf, qp=fitted['unbalanced']
    basefile=ROOT/'results'/'val'/'baseline.csv'
    make_predictions(ids,qp,basefile,threshold=0.0)
    baseline=score(basefile,'baseline',{'model':'77-intent TF-IDF + LogisticRegression',
        'tfidf':{'ngram_range':[1,2],'stop_words':None},'class_weight':None,'decision_threshold':0.0})

    # Global threshold sweep. Every point is scored by the unchanged client accept.py.
    sweep=[]
    for t in np.round(np.arange(0.05,1.00,0.05),2):
        pf=ROOT/'results'/'val'/f'threshold_{t:.2f}.csv'
        print(f'Scoring global threshold {t:.2f}', flush=True)
        make_predictions(ids,qp,pf,threshold=float(t))
        r=score(pf,f'threshold_{t:.2f}',{'threshold':float(t)})
        sweep.append({'threshold':float(t),**basic_metrics(gold,pd.read_csv(pf).queue.tolist()),
                      'result_file':f'results/val/threshold_{t:.2f}.json'})
    pd.DataFrame(sweep).to_csv(ROOT/'results'/'val'/'threshold_sweep.csv',index=False)
    # Lowest client cost among candidates; tie-break toward higher automation.
    feasible=[x for x in sweep if x['fraud_missed_rate'] <= 4/240 and x['oos_auto_rate'] <= .10 and x['misroute_rate'] <= .03 and x['auto_share'] >= .70]
    chosen=min(feasible,key=lambda x:(x['cost'],-x['auto_share'])) if feasible else min(sweep,key=lambda x:(x['cost'],-x['auto_share']))
    threshold=float(chosen['threshold'])
    print('Chosen global threshold:',threshold,'validation metrics:',{k:chosen[k] for k in ['cost','auto_share','fraud_missed_rate','oos_auto_rate','misroute_rate']})

    # Two-cutoff fraud policy: >= high routes FRAUD; [low, high) goes HUMAN; below low uses normal queue decision.
    fraud_candidates=[]
    for low in np.arange(.05,.56,.05):
        for high in np.arange(low+.05,1.001,.05):
            pf=ROOT/'results'/'val'/'_fraud_candidate.csv'
            pred=make_predictions(ids,qp,pf,threshold=threshold,fraud_low=float(low),fraud_high=float(high))
            m=basic_metrics(gold,pred)
            fraud_candidates.append({'fraud_guard':round(float(low),2),'fraud_auto':round(float(high),2),**m})
    feasible_f=[x for x in fraud_candidates if x['fraud_missed_rate']<=4/240 and x['oos_auto_rate']<=.10 and x['misroute_rate']<=.03 and x['auto_share']>=.70]
    best_f=min(feasible_f,key=lambda x:(x['cost'],-x['auto_share'])) if feasible_f else min(fraud_candidates,key=lambda x:(x['cost'],-x['auto_share']))
    fraud_file=ROOT/'results'/'val'/'fraud_two_cutoffs.csv'
    make_predictions(ids,qp,fraud_file,threshold=threshold,fraud_low=best_f['fraud_guard'],fraud_high=best_f['fraud_auto'])
    score(fraud_file,'fraud_two_cutoffs',{'global_threshold':threshold,'fraud_guard_cutoff':best_f['fraud_guard'],'fraud_auto_cutoff':best_f['fraud_auto']})
    (ROOT/'results'/'val'/'fraud_cutoff_search.json').write_text(json.dumps({'selected':best_f,'candidates':fraud_candidates},indent=2)+'\n')

    # Per-queue thresholds, coordinate search on validation. The seven queue cut-offs are explicit.
    qcuts={q:threshold for q in QUEUES}
    candidates=np.round(np.arange(.05,1.00,.05),2)
    for _ in range(2):
        for q in QUEUES:
            best=None
            for t in candidates:
                trial=dict(qcuts);trial[q]=float(t)
                pp=[]
                for i,top in enumerate(qp.argmax(axis=1)):
                    topq=QUEUES[top];pp.append(topq if qp[i,top]>=trial[topq] else 'HUMAN')
                m=basic_metrics(gold,pp)
                key=(m['cost'],-m['auto_share'])
                if best is None or key<best[0]:best=(key,float(t))
            qcuts[q]=best[1]
    perqfile=ROOT/'results'/'val'/'per_queue_thresholds.csv'
    make_predictions(ids,qp,perqfile,queue_thresholds=qcuts)
    score(perqfile,'per_queue_thresholds',{'queue_thresholds':qcuts})
    (ROOT/'config'/'thresholds.json').write_text(json.dumps({'global_threshold':threshold,
        'fraud_guard_cutoff':best_f['fraud_guard'],'fraud_auto_cutoff':best_f['fraud_auto'],
        'per_queue_thresholds':qcuts},indent=2)+'\n')

    # Save vectorizer + estimator + mapping + operating cut-off together.
    bundle={'vectorizer':vec,'model':clf,'intent_to_queue':mapping,'queues':QUEUES,
            'threshold':threshold,'fraud_guard_cutoff':best_f['fraud_guard'],
            'fraud_auto_cutoff':best_f['fraud_auto'],'per_queue_thresholds':qcuts,
            'text_source':'raw_text from with_sl_train/val; original unprocessed message text'}
    joblib.dump(bundle,ROOT/'models'/'tfidf_logreg_bundle.joblib')

    # Ablation 1: sklearn English stop-word removal + stemming. This intentionally removes negators.
    stemmer=PorterStemmer(); stop=set(ENGLISH_STOP_WORDS)
    def stem_preprocessor(doc):
        toks=[w.lower() for w in __import__('re').findall(r"(?u)\b\w\w+\b",doc)]
        return ' '.join(stemmer.stem(w) for w in toks if w not in stop)
    stem_vec=TfidfVectorizer(preprocessor=stem_preprocessor,token_pattern=r"(?u)\b\w\w+\b",ngram_range=(1,2),sublinear_tf=True)
    av,am=model_fit(texts,y,vectorizer=stem_vec)
    aq,_=queue_probabilities(am,av,vtexts,mapping)
    af=ROOT/'results'/'val'/'ablation_stopwords_stemming.csv';make_predictions(ids,aq,af,threshold=threshold)
    score(af,'ablation_stopwords_stemming',{'experiment':'stop-word removal + Porter stemming','threshold_reused_for_comparison':threshold})

    # Ablation 2: direct seven-queue model.
    qvec=TfidfVectorizer(ngram_range=(1,2),stop_words=None,sublinear_tf=True,min_df=1)
    qX=qvec.fit_transform(texts); qm=LogisticRegression(max_iter=2000,C=4.0).fit(qX,tr.queue.astype(str))
    qprobs=qm.predict_proba(qvec.transform(vtexts)); direct=make_direct_probs(qm,qprobs)
    df=ROOT/'results'/'val'/'ablation_direct_7_queues.csv';make_predictions(ids,direct,df,threshold=threshold)
    score(df,'ablation_direct_7_queues',{'experiment':'train directly on 7 queue labels','threshold_reused_for_comparison':threshold})

    # Persist chart data after the global threshold sweep. Optional stretch experiments
    # (character n-grams and OOS 78th class) live in run_optional_experiments.py.
    chartdata=[]
    for x in sweep:
        chartdata.append({k:x[k] for k in ['threshold','cost','auto_share','fraud_missed_rate','oos_auto_rate','misroute_rate']})
    (ROOT/'results'/'val'/'tradeoff_data.json').write_text(json.dumps(chartdata,indent=2)+'\n')

    print('\nDONE. Validation-only experiments completed. No frozen-test run was made.')
    print('Saved model bundle:',ROOT/'models'/'tfidf_logreg_bundle.joblib')
    print('Saved selected thresholds:',ROOT/'config'/'thresholds.json')


def make_direct_probs(model, probs):
    out=np.zeros((probs.shape[0],len(QUEUES)))
    for j,q in enumerate(model.classes_):out[:,QUEUES.index(q)]=probs[:,j]
    return out

if __name__=='__main__':
    warnings.filterwarnings('ignore', category=FutureWarning)
    run()
