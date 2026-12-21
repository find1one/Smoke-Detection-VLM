import csv
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parents[1]
def rows(path):
    with (root/path).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)

def keyed(data, qwen=False):
    result = {}
    for row in data:
        key = (row['video'], int(row['frame'])-1) if qwen else (row['video_id'], int(row['frame_idx']))
        if key in result or row.get('status','ok') != 'ok':
            raise ValueError(key)
        result[key] = row
    return result

gt = keyed(rows('01_dataset/annotations/gt_dense_draft.csv'))
if Counter(row['smoke'] for row in gt.values()) != {'1':28580, '0':6801, 'U':185}:
    raise ValueError('unexpected labels')
print('model,TP,FP,FN,TN,precision,recall,F1,FPR')
for name,path in [('Qwen_v2-A','qwen_dense/predictions.csv'),('YOLOv8n_0.25','yolo_baseline/results/yolo_dense_predictions.csv')]:
    q = name.startswith('Qwen')
    pred = keyed(rows('02_model_comparison/'+path),q)
    if pred.keys()!=gt.keys():
        raise ValueError('frame mismatch')
    counts = Counter()
    for k,row in pred.items():
        truth = gt[k]['smoke']
        if q and row['pred_smoke'] not in ('0','1'):
            raise ValueError(k)
        if truth!='U':
            yes = row['pred_smoke']=='1' if q else float(row['smoke_max_conf'])>=0.25
            counts[truth,yes]+=1
    tp,fp,fn,tn = [counts[key] for key in [('1',True),('0',True),('1',False),('0',False)]]
    print(name,tp,fp,fn,tn,*[round(x,8) for x in (tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn),fp/(fp+tn))],sep=',')
