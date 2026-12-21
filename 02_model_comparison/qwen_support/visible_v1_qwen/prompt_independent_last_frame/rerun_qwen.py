from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import argparse
import csv
import gc
import json
import platform
import sys
import time

import torch
from qwen_vl_utils import process_vision_info

ROOT = Path.cwd()
PROJECT = ROOT/'Qwen3-VL_fire_baseline_all14.2'/'Qwen3-VL_fire_baseline_all14'/'qwen_fire_baseline'
REFERENCE = PROJECT/'union14_full'
EXCLUDED = {'fire18','fire21','fire25'}
sys.path.insert(0, str(PROJECT))
import benchmark
from benchmark import build_video_messages, infer, load_model, parse_answer

RUN_DIR = Path(__file__).resolve().parent
PROMPT = (RUN_DIR / 'prompt.txt').read_text(encoding='utf-8')
benchmark.PROMPT = PROMPT

FIELDS = ['video','frame','time_s','pred_smoke','pred_fire','pred_union','status','evidence','raw']

def build_windows(video, info, clip_frames):
    stride=info['stride_frames']
    history=[]
    for frame in range(1,info['frame_count']+1,stride):
        image=REFERENCE/'sampled_frames'/video/f'{frame:08d}.jpg'
        if not image.is_file():
            raise FileNotFoundError(image)
        history.append(image)
        clip=history[-clip_frames:]
        clip=[clip[0]]*(clip_frames-len(clip))+clip
        yield (video,frame,round((frame-1)/info['fps'],6),clip)

def infer_batch(model, processor, windows, fps):
    messages=[build_video_messages(window[3],fps) for window in windows]
    texts=[processor.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
    images,videos,kwargs=process_vision_info(messages,image_patch_size=16,
                                            return_video_kwargs=True,return_video_metadata=True)
    videos,metadata=zip(*videos)
    inputs=processor(text=texts,images=images,videos=list(videos),video_metadata=list(metadata),
                     return_tensors='pt',padding=True,do_resize=False,**kwargs).to(model.device)
    with torch.inference_mode():
        output=model.generate(**inputs,max_new_tokens=96,do_sample=False)
    prompt_width=inputs.input_ids.shape[1]
    return processor.batch_decode(output[:,prompt_width:],skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)

def answers_with_retry(model, processor, windows, fps):
    if len(windows)==1:
        return [infer(model,processor,windows[0][3],fps)[0]]
    try:
        return infer_batch(model,processor,windows,fps)
    except torch.OutOfMemoryError:
        print(f'GPU memory exceeded at batch {len(windows)}; retrying smaller batches.',flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    middle=len(windows)//2
    return (answers_with_retry(model,processor,windows[:middle],fps)
            + answers_with_retry(model,processor,windows[middle:],fps))

def make_row(window, raw):
    video,frame,seconds,_=window
    row={'video':video,'frame':frame,'time_s':seconds,'raw':raw}
    try:
        smoke,flame,evidence=parse_answer(raw)
    except ValueError as exc:
        row.update(status='invalid_response',evidence=str(exc))
    else:
        row.update(pred_smoke=smoke,pred_fire=flame,pred_union=int(bool(smoke or flame)),
                   status='ok',evidence=evidence)
    return row

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--model',type=Path,required=True)
    cli.add_argument('--batch',type=int,default=8)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    if args.batch < 1 or not torch.cuda.is_available():
        cli.error('A positive batch size and CUDA are required.')
    reference=json.loads((REFERENCE/'run_config.json').read_text('utf-8'))
    if args.model.name != '89644892e4d85e24eaac8bacfd4f463576704203':
        raise RuntimeError('Unexpected model revision.')
    dest = RUN_DIR / 'pilot' if args.pilot else RUN_DIR
    dest.mkdir(parents=True,exist_ok=True)
    tasks={name:list(build_windows(name,info,reference['clip_frames']))
           for name,info in reference['video_metadata'].items() if name not in EXCLUDED}
    if args.pilot:
        tasks={name:tasks[name][i:i+8] for name,i in [('Fire5',0),('Fire8',10),('fire20',45),('fire23',237)]}
    goal=sum(map(len,tasks.values()))
    if not args.pilot and (len(tasks), goal) != (11, 2547):
        raise RuntimeError(f'Expected 11 videos and 2547 windows, got {len(tasks)} and {goal}.')
    expected={(v,f) for task in tasks.values() for v,f,_,_ in task}
    completed={}
    csv_path=dest/'predictions.csv'
    if csv_path.exists():
        with csv_path.open(encoding='utf-8-sig',newline='') as handle:
            for row in csv.DictReader(handle):
                key=(row['video'],int(row['frame']))
                if key not in expected or key in completed or not row['raw'] or any(row.get(field) is None for field in FIELDS):
                    raise RuntimeError(f'Invalid or duplicate resume row: {key}')
                completed[key]=row['status']
    config={'model':reference['model'],'model_commit':args.model.name,'prompt':PROMPT,
            'prompt_sha256':sha256(PROMPT.encode()).hexdigest(),'clip_frames':reference['clip_frames'],
            'interval_s':reference['interval_s'],'jpeg_quality':reference['jpeg_quality'],
            'batch_size':args.batch,'python':platform.python_version(),'torch':str(torch.__version__),
            'transformers':version('transformers'),'qwen_vl_utils':version('qwen-vl-utils'),
            'destination':str(dest),'video_names':list(tasks),'excluded':sorted(EXCLUDED),
            'pilot':args.pilot,'expected_windows':goal}
    config_path=dest/'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text('utf-8'))!=config:
        raise RuntimeError('Current configuration differs from existing run.')
    config_path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(f'Preparing to generate {goal} predictions (already completed: {len(completed)})',flush=True)
    model,processor,load_s=load_model(str(args.model))
    processor.tokenizer.padding_side='left'
    gpu=torch.cuda.get_device_name(0)
    print(f'Loaded model in {load_s:.2f} s on {gpu}',flush=True)
    if args.pilot and args.batch>1:
        for name,windows in tasks.items():
            fps=reference['video_metadata'][name]['fps']/reference['video_metadata'][name]['stride_frames']
            to_check=windows[:2]
            batch_raw=answers_with_retry(model,processor,to_check,fps)
            for win,raw in zip(to_check,batch_raw,strict=True):
                one=infer(model,processor,win[3],fps)[0]
                print('Pilot parity',name,win[1],parse_answer(raw)[:2],parse_answer(one)[:2],flush=True)
    started=time.perf_counter()
    mode='a' if completed else 'w'
    encoding='utf-8' if completed else 'utf-8-sig'
    with csv_path.open(mode,encoding=encoding,newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=FIELDS)
        if mode=='w':
            writer.writeheader()
        for name,windows in tasks.items():
            pending=[w for w in windows if (name,w[1]) not in completed]
            fps=reference['video_metadata'][name]['fps']/reference['video_metadata'][name]['stride_frames']
            for offset in range(0,len(pending),args.batch):
                batch=pending[offset:offset+args.batch]
                raw=answers_with_retry(model,processor,batch,fps)
                for window,value in zip(batch,raw,strict=True):
                    row=make_row(window,value)
                    writer.writerow(row)
                    completed[(name,window[1])]=row['status']
                handle.flush()
                if len(completed)%64 < len(batch) or offset+len(batch)==len(pending):
                    elapsed=time.perf_counter()-started
                    print(f'{len(completed)}/{goal} complete | {name} | elapsed {elapsed:.1f}s',flush=True)
    if set(completed)!=expected:
        raise RuntimeError('The run ended without all expected predictions.')
    result={'expected_windows':goal,'completed_windows':len(completed),'failed_or_invalid':sum(s!='ok' for s in completed.values()),
            'inference_time_this_process_s':round(time.perf_counter()-started,3),'model_load_s':load_s,'gpu':gpu}
    (dest/'completion.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    main()
