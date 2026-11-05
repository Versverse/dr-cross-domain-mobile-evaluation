"""Portable recheck of saved logits and fixed decisions; no inference required."""
from pathlib import Path
import os as _package_os
from collections import defaultdict
import csv,json,math,hashlib
ROOT=Path(('\\\\?\\' if _package_os.name == 'nt' and not str(Path(__file__).resolve().parent).startswith('\\\\?\\') else '') + str(Path(__file__).resolve().parent))
DATA=ROOT/'10_offline_fidelity/completed_csv'
OUT=ROOT/'10_offline_fidelity/recomputed'
OUT.mkdir(parents=True,exist_ok=True)
def softmax(x):
    m=max(x);e=[math.exp(v-m) for v in x];s=sum(e)
    return [v/s for v in e]
summary=[];boundaries=[];total=0;top_matches=0
for key,expected in [('efficientnet_lite0',2477),('mobilenetv3_large',2477),('mobilevit_s',218),('resnet50',218)]:
    path=DATA/(key+'_paired.csv')
    with path.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==expected and len({(r['dataset'],r['image_id']) for r in rows})==expected
    groups=defaultdict(list)
    for r in rows:
        pt=[float(r['pytorch_logit_'+str(k)]) for k in range(5)]
        lt=[float(r['tflite_logit_'+str(k)]) for k in range(5)]
        pp,lp=softmax(pt),softmax(lt)
        assert max(abs(pp[k]-float(r['pytorch_prob_'+str(k)])) for k in range(5))<1e-12
        assert max(abs(lp[k]-float(r['tflite_prob_'+str(k)])) for k in range(5))<1e-12
        ptop=max(range(5),key=pt.__getitem__);ltop=max(range(5),key=lt.__getitem__)
        assert ptop==int(r['pytorch_top1']) and ltop==int(r['tflite_top1'])
        total+=1;top_matches+=ptop==ltop
        d={'logit':max(abs(x-y) for x,y in zip(pt,lt)),'prob':max(abs(x-y) for x,y in zip(pp,lp)),'same':ptop==ltop,'changes':[]}
        for t in [90,95,98,99]:
            rule='source_sens_'+str(t);threshold=float(r[rule+'_threshold'])
            a,b=sum(pp[2:])>=threshold,sum(lp[2:])>=threshold
            assert a==bool(int(r[rule+'_pytorch_decision'])) and b==bool(int(r[rule+'_tflite_decision']))
            d['changes'].append(int(a!=b))
            if a!=b:boundaries.append({'model':key,'dataset':r['dataset'],'image_id':r['image_id'],'rule':rule,'threshold':threshold})
        groups[r['dataset']].append(d)
    for ds,rr in groups.items():
        summary.append({'model':key,'dataset':ds,'N':len(rr),'top1_matches':sum(r['same'] for r in rr),
          'maximum_absolute_logit_difference':max(r['logit'] for r in rr),
          'maximum_absolute_probability_difference':max(r['prob'] for r in rr),
          'decision_changes_90_95_98_99':[sum(r['changes'][i] for r in rr) for i in range(4)]})
assert total==top_matches==5390 and len(boundaries)==2
assert all(r['dataset']=='APTOS' and r['image_id']=='e03e70bc8bba.png' and r['rule']=='source_sens_98' for r in boundaries)
result={'status':'PASS','model_image_pairs':total,'top1_matches':top_matches,'conversion_boundary_records':boundaries,'summary':summary}
(OUT/'saved_fidelity_check.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps({'status':'PASS','model_image_pairs':total,'top1_matches':top_matches,'conversion_boundary_records':len(boundaries)}))
