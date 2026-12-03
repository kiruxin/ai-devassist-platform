"""Повторює оцінювання ПР-7 з незмінених комірок ноутбука ПР-6.

Запуск з будь-якого каталогу: python3 evaluation/evaluate.py --check
Увага: виконуйте тільки довірений notebook, оскільки тут використовується exec.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Відтворити синтетичні тести ПР-7")
parser.add_argument("--check", action="store_true", help="Порівняти збережені результати з перерахованими")
args = parser.parse_args()
nb = json.loads((ROOT / 'prototype/PR6_AI_DevAssist.ipynb').read_text(encoding='utf-8'))
g = {}
for i in (2,4,5):
    exec(''.join(nb['cells'][i]['source']), g)
train, old, make_case, model, predict = (g[k] for k in ('train','test','make_case','model','predict_pr'))
new = [make_case(i, i % 2) for i in range(120, 140)]
def cases(rows):
    result=[]
    for x in rows:
        p=predict(x,model)
        result.append({'id':x['commit_id'], 'date':x['timestamp'], 'lines':len(x['diff_code_changes']), 'complexity':x['code_complexity'], 'coverage':x['test_coverage_pct'], 'vulnerability':int(x['vulnerability_flag']), 'expected':x['defect_label'], 'predicted':p['predicted_class'], 'score':p['risk_score'], 'correct':p['predicted_class']==x['defect_label'], 'action':p['action']})
    return result
previous, extra=cases(old), cases(new)
def metrics(c):
    tp=sum(x['expected']==1 and x['predicted']==1 for x in c)
    tn=sum(x['expected']==0 and x['predicted']==0 for x in c)
    fp=sum(x['expected']==0 and x['predicted']==1 for x in c)
    fn=sum(x['expected']==1 and x['predicted']==0 for x in c)
    return {'n':len(c),'tp':tp,'tn':tn,'fp':fp,'fn':fn,'accuracy':(tp+tn)/len(c),'recall':tp/(tp+fn),'precision':tp/(tp+fp) if tp+fp else None}
missing=dict(new[0], test_coverage_pct=None)
invalid=dict(new[1], test_coverage_pct=101)
tests={'missing':predict(missing,model),'invalid':predict(invalid,model),'unavailable':predict(new[2],None)}
try: g['train_model'](train[:50]); tests['insufficient_history']='unexpected success'
except ValueError as e: tests['insufficient_history']=str(e)
result={'method':'Notebook PR6 unmodified: original 100 train, original 20 held out + 20 newly generated later examples; same random stream, same synthetic generator, no retraining. Labels originate from simulated generator not model.', 'original_metrics':metrics(previous),'additional_metrics':metrics(extra),'combined_metrics':metrics(previous+extra),'original_examples':previous,'new_examples':extra,'stress_tests':tests}
assert result['original_metrics']=={'n':20,'tp':5,'tn':8,'fp':2,'fn':5,'accuracy':0.65,'recall':0.5,'precision':5/7}
assert all(tests[k]['status']=='невідомо' for k in ('missing','invalid','unavailable'))
assert 'недостатньо' in tests['insufficient_history']
if args.check:
    recorded = json.loads((ROOT / 'evaluation/results.json').read_text(encoding='utf-8'))
    if result != recorded:
        raise AssertionError("Результати відрізняються від evaluation/results.json")
    print("Перевірка: усі результати збігаються зі збереженими.")
print(json.dumps({k:v for k,v in result.items() if k not in ('original_examples','new_examples')},ensure_ascii=False,indent=2))
for r in previous+extra:
    if not r['correct'] or r['score']>=.8:
        print(r)
