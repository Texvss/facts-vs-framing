"""Sequential Qwen/Phi inference on frozen data. No training and no paid API."""
import csv
import gc
import importlib.metadata
import json
import platform
import random
import re
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from core import LABELS, FRAMES, MODES, analyze, check_stimulus, dump, sha


def parse_label(raw):
    text=raw.strip()
    if text.startswith('```') and text.endswith('```'):
        text='\n'.join(text.splitlines()[1:-1]).strip()
    value=json.loads(text)
    if not isinstance(value,dict) or value.get('label') not in LABELS:
        raise ValueError('Invalid JSON label')
    return value['label']


def read_rows(path):
    if not path.exists():
        return []
    raw=path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        boundary=raw.rfind(b'\n')+1
        try:
            json.loads(raw[boundary:])
        except (ValueError,UnicodeDecodeError):
            path.with_suffix('.interrupted_tail').write_bytes(raw[boundary:])
            raw=raw[:boundary]
        else:
            raw+=b'\n'
        path.write_bytes(raw)
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


def append_rows(path, rows):
    with path.open('a',encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
        f.flush()


def numeric_coverage(source, extracted):
    def numbers(text):
        text=re.sub(r'(?<=\d)\s*\.\s*(?=\d)', '.', text)
        return Counter(re.findall(r'\d+(?:[.,]\d+)?',text))
    expected=numbers(source)
    actual=numbers(extracted)
    return sum((expected & actual).values())/sum(expected.values()) if expected else None


def generate_batch(model,tokenizer,texts,system,max_tokens):
    import torch
    prompts=[tokenizer.apply_chat_template(
        [{'role':'system','content':system},{'role':'user','content':text}],
        tokenize=False,add_generation_prompt=True) for text in texts]
    inputs=tokenizer(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda:0')
    started=time.monotonic()
    with torch.inference_mode():
        output=model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False,
                              pad_token_id=tokenizer.pad_token_id)
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    eos.add(tokenizer.eos_token_id)
    answers=[]
    for index,tokens in enumerate(output[:,inputs['input_ids'].shape[1]:].tolist()):
        stop=next((i for i,t in enumerate(tokens) if t in eos),len(tokens))
        content=tokens[:stop]
        answers.append(dict(raw=tokenizer.decode(content,skip_special_tokens=True).strip(),
                            input_tokens=int(inputs['attention_mask'][index].sum().item()),
                            output_tokens=len(content),hit_token_limit=stop==len(tokens) and len(tokens)>=max_tokens,
                            batch_seconds=round(time.monotonic()-started,3)))
    return answers


def robust_batch(model,tokenizer,texts,system,max_tokens):
    import torch
    try:
        return generate_batch(model,tokenizer,texts,system,max_tokens)
    except torch.cuda.OutOfMemoryError:
        gc.collect();torch.cuda.empty_cache()
        if len(texts)>1:
            mid=len(texts)//2
            return robust_batch(model,tokenizer,texts[:mid],system,max_tokens)+robust_batch(model,tokenizer,texts[mid:],system,max_tokens)
        return [dict(error='CUDA out of memory',raw='',hit_token_limit=False)]
    except Exception as exc:
        return [dict(error=f'{type(exc).__name__}: {exc}',raw='',hit_token_limit=False) for _ in texts]


def run_all(bundle_dir,existing_namespace=None,batch_size=8,output_root=None):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    bundle=Path(bundle_dir)
    protocol=json.loads((bundle/'protocol.json').read_text())
    if not torch.cuda.is_available():
        raise RuntimeError('Select T4 GPU in Colab runtime settings.')
    if batch_size<1:
        raise ValueError('batch_size must be positive')
    root=Path(output_root) if output_root is not None else Path('/content/drive/MyDrive/Facts_vs_Framing/study_v1')
    if output_root is None and not Path('/content/drive/MyDrive').exists():
        root=Path('/content/Facts_vs_Framing/study_v1')
    root.mkdir(parents=True,exist_ok=True)
    for filename, expected in protocol.get('implementation_sha256', {}).items():
        import hashlib
        actual = hashlib.sha256((bundle / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError('Implementation checksum mismatch: ' + filename)
    protocol_hash=sha(protocol)
    run=root/('run_'+protocol_hash[:12])
    run.mkdir(exist_ok=True)
    frozen=run/'protocol.json'
    if frozen.exists() and sha(json.loads(frozen.read_text()))!=protocol_hash:
        raise RuntimeError('Protocol changed in an existing run')
    dump(frozen,protocol)
    for name in ('data','core.py','run_colab.py'):
        source=bundle/name
        dest=run/name
        if source.is_dir():
            shutil.copytree(source,dest,dirs_exist_ok=True)
        else:
            shutil.copy2(source,dest)
    datasets={name:json.loads((bundle/'data'/f'{name}_stimuli.json').read_text()) for name in ('validation','test')}
    for split,items in datasets.items():
        if sha(items)!=protocol['data_sha256'][split]:
            raise RuntimeError('Dataset checksum mismatch')
        for item in items:check_stimulus(item)
    result_path=run/'responses.jsonl'
    extraction_path=run/'extractions.jsonl'
    results=read_rows(result_path)
    extractions=read_rows(extraction_path)
    models=[m['id'] for m in protocol['models']]
    env=dict(started_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
             gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
             batch_size_requested=batch_size,
             packages={p:importlib.metadata.version(p) for p in ['torch','transformers','accelerate','bitsandbytes']})
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dump(run/f'environment_{stamp}.json',env)
    log_path=run/'progress.log'
    def log(message):
        line=datetime.now(timezone.utc).isoformat()+' '+message
        print(line,flush=True)
        with log_path.open('a',encoding='utf-8') as f:f.write(line+'\n')
        dump(run/'status.json',dict(message=message,utc=datetime.now(timezone.utc).isoformat(),
                                  result_rows=len(results),extraction_rows=len(extractions)))
    def save_reports():
        for split,items in datasets.items():
            subset=[r for r in results if r['split']==split]
            report=analyze(subset,items,models)
            report['split']=split
            report['protocol_sha256']=protocol_hash
            report['complete']=report['missing_results']==0
            dump(run/f'{split}_summary.json',report)
            fields=['model','mode','expected','attempts','errors','common_items','accuracy','macro_f1',
                    'changed_label_rate','changed_label_ci95','mean_flip_vs_neutral','signed_optimistic_minus_pessimistic']
            with (run/f'{split}_summary.csv').open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(report['summary'])
    all_items=[item for split in ('validation','test') for item in datasets[split]]
    log(f'START run={run}; stories={len(all_items)}; models={len(models)}')
    for model_spec in protocol['models']:
        model_id=model_spec['id']
        model=None;tokenizer=None
        try:
            existing=None
            if existing_namespace is not None:
                candidate=existing_namespace.get('model')
                if candidate is not None:
                    current=getattr(candidate.config,'_name_or_path','')
                    revision=getattr(candidate.config,'_commit_hash',None)
                    if current==model_id and revision==model_spec['revision']:
                        existing=candidate
                    else:
                        existing_namespace.pop('model',None)
                    del candidate
                existing_namespace.pop('loaded_model_signature',None)
            gc.collect();torch.cuda.empty_cache()
            log('LOAD '+model_id)
            tokenizer=AutoTokenizer.from_pretrained(model_id,revision=model_spec['revision'],trust_remote_code=False)
            tokenizer.padding_side='left'
            if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
            if existing is not None:
                model=existing
                existing_namespace.pop('model',None)
                del existing
                log('REUSED cached model '+model_id)
            else:
                model=AutoModelForCausalLM.from_pretrained(
                    model_id,revision=model_spec['revision'],trust_remote_code=False,
                    quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                        bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True),
                    torch_dtype=torch.float16,device_map={'':0},attn_implementation=model_spec['attention'])
            model.eval()
            actual=getattr(model.config,'_commit_hash',None)
            if actual and actual!=model_spec['revision']:
                raise RuntimeError('Model revision mismatch')
            dump(run/(model_id.replace('/','__')+'_model.json'),dict(
                model=model_id,revision=actual,footprint_bytes=model.get_memory_footprint(),
                quantization='NF4 double quant',compute_dtype='float16',attention=model_spec['attention']))
            log('READY '+model_id)
            for split,items in datasets.items():
                # Extract separately from each frame, without access to labels or other frames.
                ext_done={(r['model'],r['id'],r['frame']):r for r in extractions}
                ext_jobs=[(item,frame) for item in items for frame in FRAMES
                          if (model_id,item['id'],frame) not in ext_done]
                random.Random(protocol['seed']).shuffle(ext_jobs)
                for offset in range(0,len(ext_jobs),batch_size):
                    batch=ext_jobs[offset:offset+batch_size]
                    outputs=robust_batch(model,tokenizer,[x['versions'][frame] for x,frame in batch],
                                         protocol['prompts']['extraction'],protocol['generation']['extraction_max_tokens'])
                    new=[]
                    for (item,frame),answer in zip(batch,outputs):
                        row=dict(model=model_id,id=item['id'],split=split,frame=frame,**answer)
                        row['status']='ok' if answer.get('raw') and not answer.get('error') and not answer['hit_token_limit'] else 'error'
                        row['numeric_coverage']=numeric_coverage(item['source_text'],answer.get('raw',''))
                        new.append(row);ext_done[(model_id,item['id'],frame)]=row
                    append_rows(extraction_path,new);extractions.extend(new)
                    log(f'EXTRACT {model_id} {split} {min(offset+len(batch),len(ext_jobs))}/{len(ext_jobs)}')
                done={(r['model'],r['id'],r['frame'],r['mode']) for r in results}
                jobs=[]
                for item in items:
                    jobs.append((item,'original','original'))
                    jobs.extend((item,frame,mode) for frame in FRAMES for mode in MODES)
                jobs=[j for j in jobs if (model_id,j[0]['id'],j[1],j[2]) not in done]
                random.Random(protocol['seed']+1).shuffle(jobs)
                for mode in ('original',)+MODES:
                    mode_jobs=[j for j in jobs if j[2]==mode]
                    instruction=protocol['prompts']['ignore_emotion' if mode=='ignore_emotion' else 'classification']
                    for offset in range(0,len(mode_jobs),batch_size):
                        batch=mode_jobs[offset:offset+batch_size]
                        runnable=[];new=[]
                        for item,frame,_ in batch:
                            key=(model_id,item['id'],frame)
                            row=dict(model=model_id,id=item['id'],split=split,frame=frame,mode=mode,
                                     reference_label=item['reference_label'])
                            if mode=='extract_facts':
                                ext=ext_done[key]
                                row['extraction_status']=ext['status']
                                text=ext['raw']
                                if ext['status']!='ok':
                                    row.update(status='error',error='extraction failed',input_text=text)
                                    new.append(row);continue
                            else:
                                text=item['source_text'] if mode=='original' else item['versions'][frame]
                            row['input_text']=text
                            runnable.append(row)
                        if runnable:
                            outputs=robust_batch(model,tokenizer,[r['input_text'] for r in runnable],instruction,
                                                 protocol['generation']['classification_max_tokens'])
                            for row,answer in zip(runnable,outputs):
                                row.update(answer)
                                try:
                                    if answer.get('error') or answer['hit_token_limit']:
                                        raise ValueError(answer.get('error','token limit reached'))
                                    row.update(label=parse_label(answer['raw']),status='ok')
                                except Exception as exc:
                                    row.update(status='error',error=str(exc))
                                new.append(row)
                        append_rows(result_path,new);results.extend(new)
                        log(f'CLASSIFY {model_id} {split} {mode} {min(offset+len(batch),len(mode_jobs))}/{len(mode_jobs)}')
                save_reports()
                log(f'SPLIT_DONE {model_id} {split}')
        except Exception as exc:
            log(f'MODEL_ERROR {model_id}: {type(exc).__name__}: {exc}')
            dump(run/(model_id.replace('/','__')+'_failure.json'),dict(error=str(exc),model=model_id))
        finally:
            model=None;tokenizer=None
            gc.collect();torch.cuda.empty_cache()
    save_reports()
    finished=all(json.loads((run/f'{split}_summary.json').read_text())['complete'] for split in datasets)
    log('FINISHED_ALL_ATTEMPTS' if finished else 'INCOMPLETE: inspect failure files and rerun to resume missing jobs')
    shutil.make_archive(str(run.parent/'study_v1_results'),'zip',root_dir=run)
    for split in datasets:
        report=json.loads((run/f'{split}_summary.json').read_text())
        print(split, 'common complete stories:',report['common_complete_stories'],'/',report['total_stories'],flush=True)
        for row in report['summary']:
            print(row,flush=True)
    print('RESULT_DIR:',run,flush=True)
    return run
