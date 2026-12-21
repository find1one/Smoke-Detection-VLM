from pathlib import Path
import shutil,sys
root = Path(__file__).resolve().parents[1]
out = root/'work'/(sys.argv[1] if len(sys.argv)>1 else 'experiment')
if out.resolve().parent != root/'work':
    raise ValueError('Use one new directory name')
out.mkdir(parents=True,exist_ok=False)
for parent in ('02_model_comparison','03_motion_filter/*','04_evaluation'):
    for d in root.glob(parent+'/*'):
        if d.is_dir() and (d.name.startswith(('motion_','eval_','prompt_')) or d.name in ('qwen_dense','yolo_baseline','rtdetr_baseline','dark_channel','local_decay')):
            shutil.copytree(d,out/d.name)
shutil.copytree(root/'01_dataset/annotations',out/'dense_labeling')
shutil.copyfile(root/'common/video_timing_audit.json',out/'video_timing_audit.json')
# Legacy readers require this filename. Always use the corrected subset.
shutil.copyfile(out/'eval_from_dense_v6/gt_v6_from_dense.csv',out/'eval_frozen_v5/gt_v5.csv')
print(out)
