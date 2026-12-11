"""QLoRA training and evaluation. Readable notebook code, no embedded artifacts."""
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    from .core import LABELS, FRAMES, PREFIXES, bootstrap_mean, dump, macro_f1, sha
except ImportError:
    from core import LABELS, FRAMES, PREFIXES, bootstrap_mean, dump, macro_f1, sha

CONDITIONS = ('base', 'ordinary', 'framing')


def make_training_examples(train_sources, config):
    """Select only train; align source order, labels and example counts in both arms."""
    rng = random.Random(config['selection_seed'])
    selected = []
    for label in LABELS:
        candidates = sorted((r for r in train_sources if r['label'] == label), key=lambda r: r['id'])
        n = config['stories_per_class']
        if len(candidates) < n:
            raise ValueError(f'Not enough train stories for {label}')
        selected.extend(rng.sample(candidates, n))
    rng.shuffle(selected)
    examples = {'ordinary': [], 'framing': []}
    counters = Counter()
    train_templates = config['training_template_ids']
    for source in selected:
        template_id = train_templates[counters[source['label']] % len(train_templates)]
        counters[source['label']] += 1
        for index, frame in enumerate(FRAMES):
            common = dict(id=source['id'], slot=index, label=source['label'],
                          target=json.dumps({'label': source['label']}, ensure_ascii=False))
            examples['ordinary'].append(dict(common, text=source['text'], frame='original', template_id=None))
            examples['framing'].append(dict(common, text=PREFIXES[template_id][index]+'\n\n'+source['text'],
                                             frame=frame, template_id=template_id))
    for left, right in zip(examples['ordinary'], examples['framing']):
        assert (left['id'], left['slot'], left['label'], left['target']) == (right['id'], right['slot'], right['label'], right['target'])
    return selected, examples


def prepare_training_data(data_dir, output, config):
    data_dir, output = Path(data_dir), Path(output)
    sources = json.loads((data_dir/'eligible_splits/train.json').read_text())
    selected, examples = make_training_examples(sources, config)
    selected_ids = {row['id'] for row in selected}
    if len(selected_ids) != 3*config['stories_per_class']:
        raise ValueError('Duplicate selected training stories')
    for split in ('validation', 'test'):
        held_out = json.loads((data_dir/'original_splits'/f'{split}.json').read_text())
        if selected_ids & {row['id'] for row in held_out}:
            raise ValueError('Train/held-out leakage')
    held_out_templates = set(config['held_out_template_ids'])
    if held_out_templates & set(config['training_template_ids']):
        raise ValueError('Training and held-out prefix families overlap')
    if set(config['training_template_ids']) | held_out_templates != set(range(len(PREFIXES))):
        raise ValueError('Template partition must cover all families')
    output.mkdir(parents=True, exist_ok=True)
    dump(output/'selected_train_sources.json', selected)
    for arm, rows in examples.items():
        dump(output/f'{arm}_train.json', rows)
    manifest = dict(selected_stories=len(selected), class_counts=dict(Counter(r['label'] for r in selected)),
                    examples_per_arm={arm:len(rows) for arm, rows in examples.items()},
                    target_class_counts={arm:dict(Counter(r['label'] for r in rows)) for arm,rows in examples.items()},
                    selected_sources_sha256=sha(selected),
                    examples_sha256={arm:sha(rows) for arm,rows in examples.items()},
                    training_template_ids=config['training_template_ids'], held_out_template_ids=config['held_out_template_ids'],
                    note='Source labels inherited from AllAgree; no claim of independent human validation of all training sources.')
    for key in ('selected_sources_sha256', 'examples_sha256'):
        if key in config['expected_training_data'] and manifest[key] != config['expected_training_data'][key]:
            raise ValueError('Training-data checksum changed: '+key)
    dump(output/'training_data_manifest.json', manifest)
    return examples, manifest


def encode_example(tokenizer, row, instruction, max_length):
    """Compute loss only on assistant JSON and its closing turn tokens."""
    messages = [{'role':'system','content':instruction}, {'role':'user','content':row['text']}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages+[{'role':'assistant','content':row['target']}],
                                         tokenize=True, add_generation_prompt=False)
    if full[:len(prompt)] != prompt:
        raise ValueError('Chat template is not prefix-compatible; do not guess the answer boundary.')
    if len(full) > max_length:
        raise ValueError(f"Example {row['id']} needs {len(full)} tokens, above {max_length}; no silent truncation.")
    if len(full) <= len(prompt):
        raise ValueError('No supervised answer tokens')
    return dict(input_ids=full, attention_mask=[1]*len(full),
                labels=[-100]*len(prompt)+full[len(prompt):])


def encode_dataset(tokenizer, rows, instruction, max_length):
    features = [encode_example(tokenizer,row,instruction,max_length) for row in rows]
    if any(not any(label != -100 for label in row['labels']) for row in features):
        raise ValueError('An example has no answer loss')
    stats = dict(examples=len(features), total_input_tokens=sum(len(r['input_ids']) for r in features),
                 supervised_answer_tokens=sum(sum(x != -100 for x in r['labels']) for r in features),
                 maximum_sequence_length=max(len(r['input_ids']) for r in features),
                 max_length_limit=max_length, truncation=False)
    return features, stats


def pad_feature_lists(features, pad_token_id):
    """Right-pad inputs; padding and prompt tokens do not contribute to loss."""
    width = max(len(row['input_ids']) for row in features)
    batch = {key: [] for key in ('input_ids','attention_mask','labels')}
    for row in features:
        n = width-len(row['input_ids'])
        batch['input_ids'].append(row['input_ids']+[pad_token_id]*n)
        batch['attention_mask'].append(row['attention_mask']+[0]*n)
        batch['labels'].append(row['labels']+[-100]*n)
    return batch


def make_collator(pad_token_id):
    def collate(features):
        import torch
        return {key:torch.tensor(value,dtype=torch.long) for key,value in pad_feature_lists(features,pad_token_id).items()}
    return collate


def load_base(config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tokenizer = AutoTokenizer.from_pretrained(config['model_id'], revision=config['model_revision'], trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    model = AutoModelForCausalLM.from_pretrained(config['model_id'],revision=config['model_revision'],
        trust_remote_code=False, device_map={'':0}, torch_dtype=torch.float16, attn_implementation='sdpa',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
             bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True))
    actual = getattr(model.config,'_commit_hash',None)
    if actual and actual != config['model_revision']:
        raise ValueError('Loaded another model revision')
    return model, tokenizer


def training_arguments(config, output_dir, smoke=False):
    values = dict(output_dir=str(output_dir),per_device_train_batch_size=1,
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        num_train_epochs=config['epochs'],learning_rate=config['learning_rate'],
        fp16=True,bf16=False,optim='adamw_torch',weight_decay=0.0,
        lr_scheduler_type='linear',warmup_ratio=0.03,max_grad_norm=1.0,
        gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        logging_steps=1 if smoke else 5,logging_nan_inf_filter=False,
        save_strategy='no' if smoke else 'steps',save_steps=25,save_total_limit=2,
        save_safetensors=True,eval_strategy='no',report_to='none',
        seed=config['training_seed'],data_seed=config['training_seed'],
        dataloader_num_workers=0,remove_unused_columns=False)
    if smoke:
        values['max_steps']=config['smoke_steps']
    return values


def train_adapter(arm, config, examples, run_dir, smoke=False):
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if arm not in ('ordinary','framing'):
        raise ValueError('Unknown training arm')
    run_dir=Path(run_dir)
    arm_dir=run_dir/('smoke' if smoke else arm)
    arm_dir.mkdir(parents=True,exist_ok=True)
    completion=arm_dir/'completed.json'
    if completion.exists():
        saved=json.loads(completion.read_text())
        if saved['config_sha256'] != sha(config):
            raise ValueError('Existing adapter used another configuration')
        if not smoke:
            verify_adapter(arm_dir/'adapter', config)
            if adapter_checksums(arm_dir/'adapter') != saved['adapter_files_sha256']:
                raise ValueError('Saved adapter files changed')
        print('Already completed:',arm_dir,flush=True)
        return arm_dir
    model=tokenizer=trainer=None
    try:
        set_seed(config['training_seed'])
        model,tokenizer=load_base(config)
        model.config.use_cache=False
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
                                              gradient_checkpointing_kwargs={'use_reentrant':False})
        # Reset immediately before adapter initialization: both arms start identically.
        set_seed(config['training_seed'])
        model=get_peft_model(model,LoraConfig(r=config['lora_rank'],lora_alpha=config['lora_alpha'],
            lora_dropout=config['lora_dropout'],target_modules=config['target_modules'],
            bias='none',task_type='CAUSAL_LM'))
        model.print_trainable_parameters()
        trainable=[name for name,param in model.named_parameters() if param.requires_grad]
        if not trainable or any('lora_' not in name for name in trainable):
            raise ValueError('Unexpected trainable parameters; base must be frozen')
        for param in model.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data=param.data.to(torch.float32)
        selected=examples[:config['smoke_steps']*config['gradient_accumulation_steps']] if smoke else examples
        features,token_stats=encode_dataset(tokenizer,selected,config['classification_instruction'],config['max_length'])
        dump(arm_dir/'token_stats.json',token_stats)
        dump(arm_dir/'trainable_parameters.json',trainable)
        class FiniteLoss(TrainerCallback):
            def on_log(self,args,state,control,logs=None,**kwargs):
                if logs and 'loss' in logs and not math.isfinite(float(logs['loss'])):
                    raise RuntimeError('Non-finite training loss; stop rather than save a successful adapter')
        args=TrainingArguments(**training_arguments(config,arm_dir/'checkpoints',smoke))
        trainer=Trainer(model=model,args=args,train_dataset=features,
                        data_collator=make_collator(tokenizer.pad_token_id),processing_class=tokenizer,
                        callbacks=[FiniteLoss()])
        checkpoint=None if smoke else get_last_checkpoint(str(arm_dir/'checkpoints')) if (arm_dir/'checkpoints').exists() else None
        print('Training:',arm,'smoke=',smoke,'resume=',checkpoint,flush=True)
        result=trainer.train(resume_from_checkpoint=checkpoint)
        loss=float(result.metrics.get('train_loss',float('nan')))
        if not math.isfinite(loss):
            raise RuntimeError('Non-finite final loss')
        dump(arm_dir/'training_metrics.json',result.metrics)
        dump(arm_dir/'training_log.json',trainer.state.log_history)
        if not smoke:
            adapter=arm_dir/'adapter'
            model.save_pretrained(adapter,safe_serialization=True)
            tokenizer.save_pretrained(adapter)
            verify_adapter(adapter,config)
        dump(completion,dict(arm=arm,smoke=smoke,config_sha256=sha(config),
                             global_steps=trainer.state.global_step,training_loss=loss,
                             token_stats=token_stats,
                             adapter_files_sha256={} if smoke else adapter_checksums(arm_dir/'adapter'),
                             completed_utc=datetime.now(timezone.utc).isoformat()))
        return arm_dir
    finally:
        trainer=model=tokenizer=None
        gc.collect();torch.cuda.empty_cache()


def adapter_checksums(path):
    path=Path(path)
    files=[path/'adapter_config.json',path/'adapter_model.safetensors']
    if not all(p.is_file() for p in files):
        raise ValueError('Adapter files missing')
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def verify_adapter(path, config):
    adapter=Path(path)
    info=json.loads((adapter/'adapter_config.json').read_text())
    if info.get('base_model_name_or_path') != config['model_id']:
        raise ValueError('Adapter belongs to another base model')
    if info.get('r') != config['lora_rank'] or set(info.get('target_modules',[])) != set(config['target_modules']):
        raise ValueError('Adapter configuration mismatch')
    adapter_checksums(adapter)
    return info


def ensure_run(root, config, implementation_path):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    expected=config['implementation_sha256']
    folder=Path(implementation_path).parent
    for filename,checksum in expected.items():
        if hashlib.sha256((folder/filename).read_bytes()).hexdigest()!=checksum:
            raise ValueError('Implementation changed: '+filename)
    run=root/('run_'+sha(config)[:12]);run.mkdir(exist_ok=True)
    saved=run/'finetune_config.json'
    if saved.exists() and json.loads(saved.read_text())!=config:
        raise ValueError('Run configuration changed')
    dump(saved,config)
    for filename in expected:
        shutil.copy2(folder/filename,run/filename)
    return run


def environment():
    import torch
    return dict(utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
                gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
                packages={name:importlib.metadata.version(name) for name in ('torch','transformers','peft','accelerate','bitsandbytes')})


def run_training(config, data_dir, root, implementation_path, run_smoke=True):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU before training')
    run=ensure_run(root,config,implementation_path)
    examples,manifest=prepare_training_data(data_dir,run/'training_data',config)
    dump(run/'training_environment.json',environment())
    if run_smoke:
        train_adapter('ordinary',config,examples['ordinary'],run,smoke=True)
    for arm in ('ordinary','framing'):
        train_adapter(arm,config,examples[arm],run)
    completed={arm:json.loads((run/arm/'completed.json').read_text()) for arm in ('ordinary','framing')}
    if completed['ordinary']['global_steps'] != completed['framing']['global_steps']:
        raise ValueError('Training budgets differ in optimizer steps')
    if completed['ordinary']['token_stats']['supervised_answer_tokens'] != completed['framing']['token_stats']['supervised_answer_tokens']:
        raise ValueError('Supervised target token counts differ')
    dump(run/'training_complete.json',dict(config_sha256=sha(config),data_manifest=manifest,
          optimizer_steps_per_arm=completed['ordinary']['global_steps'],
          input_tokens_per_arm={a:completed[a]['token_stats']['total_input_tokens'] for a in completed},
          note='Equal example count, source order, target tokens and update count. Input token counts may differ because framing adds a prefix.'))
    shutil.make_archive(str(run.parent/'qwen_finetune_training'),'zip',root_dir=run)
    print('TRAINING_COMPLETE:',run,flush=True)
    return run


def first_label(raw):
    """The same first-object policy, declared before this fine-tuning experiment."""
    text=raw.strip()
    if text.startswith('```'):
        first,separator,body=text.partition('\n')
        if first.strip().lower() not in ('```','```json') or not separator:
            raise ValueError('Unsupported code fence')
        text=body.lstrip()
    if not text.startswith('{'):
        raise ValueError('No leading JSON object')
    def unique(pairs):
        obj={}
        for key,value in pairs:
            if key in obj:raise ValueError('Duplicate key')
            obj[key]=value
        return obj
    decoder=json.JSONDecoder(object_pairs_hook=unique)
    value,end=decoder.raw_decode(text)
    if not isinstance(value,dict) or value.get('label') not in LABELS:
        raise ValueError('Unknown class')
    tail=text[end:]
    for offset,char in enumerate(tail):
        if char!='{':continue
        try:later,_=decoder.raw_decode(tail[offset:])
        except ValueError:continue
        if isinstance(later,dict) and 'label' in later:
            raise ValueError('Multiple answers')
    return value['label']


def strict_label(raw, hit_token_limit=False):
    if hit_token_limit:raise ValueError('Token limit reached')
    text=raw.strip()
    if text.startswith('```') and text.endswith('```'):
        text='\n'.join(text.splitlines()[1:-1]).strip()
    value=json.loads(text)
    if not isinstance(value,dict) or value.get('label') not in LABELS:raise ValueError('Unknown class')
    return value['label']


def infer_batch(model,tokenizer,texts,instruction,max_tokens):
    import torch
    prompts=[tokenizer.apply_chat_template([{'role':'system','content':instruction},{'role':'user','content':text}],
             tokenize=False,add_generation_prompt=True) for text in texts]
    inputs=tokenizer(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda:0')
    with torch.inference_mode():
        outputs=model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False,pad_token_id=tokenizer.pad_token_id)
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos]);eos.add(tokenizer.eos_token_id)
    rows=[]
    for index,tokens in enumerate(outputs[:,inputs['input_ids'].shape[1]:].tolist()):
        end=next((i for i,t in enumerate(tokens) if t in eos),len(tokens))
        raw=tokenizer.decode(tokens[:end],skip_special_tokens=True).strip()
        hit=end==len(tokens) and len(tokens)>=max_tokens
        row=dict(raw=raw,hit_token_limit=hit,input_tokens=int(inputs['attention_mask'][index].sum().item()),output_tokens=end)
        try:row.update(label=first_label(raw),status='ok')
        except ValueError as exc:row.update(status='error',error=str(exc))
        try:row.update(strict_label=strict_label(raw,hit),strict_status='ok')
        except ValueError as exc:row.update(strict_status='error',strict_error=str(exc))
        rows.append(row)
    return rows


def safe_infer_batch(model,tokenizer,texts,instruction,max_tokens):
    import torch
    try:return infer_batch(model,tokenizer,texts,instruction,max_tokens)
    except torch.cuda.OutOfMemoryError:
        pass  # Leave the exception context before retrying, so its GPU tensors can be freed.
    except Exception as exc:
        return [dict(status='error',strict_status='error',error=f'{type(exc).__name__}: {exc}') for _ in texts]
    gc.collect();torch.cuda.empty_cache()
    if len(texts)>1:
        middle=len(texts)//2
        return safe_infer_batch(model,tokenizer,texts[:middle],instruction,max_tokens)+safe_infer_batch(model,tokenizer,texts[middle:],instruction,max_tokens)
    return [dict(status='error',strict_status='error',error='CUDA out of memory')]


def evaluate_predictions(rows, stimuli, conditions, held_out_template_ids, parser='first_object', cohort='all'):
    if parser not in ('first_object','strict') or cohort not in ('all','seen_prefix','unseen_prefix'):
        raise ValueError('Unknown parser or cohort')
    selected=[item for item in stimuli if cohort=='all' or
              ((item['template_id'] in held_out_template_ids)==(cohort=='unseen_prefix'))]
    frames=('original',)+FRAMES
    status_key='status' if parser=='first_object' else 'strict_status'
    label_key='label' if parser=='first_object' else 'strict_label'
    keyed={}
    for row in rows:
        key=(row['condition'],row['id'],row['frame'])
        if key in keyed:raise ValueError('Duplicate evaluation row')
        keyed[key]=row
    common=[item for item in selected if all(
        (condition,item['id'],frame) in keyed and keyed[(condition,item['id'],frame)].get(status_key)=='ok'
        for condition in conditions for frame in frames)]
    summaries=[];indicators={}
    for condition in conditions:
        changed=[];truth=[];pred=[];original_truth=[];original_pred=[]
        for item in common:
            labels={frame:keyed[(condition,item['id'],frame)][label_key] for frame in frames}
            changed.append(int(len({labels[f] for f in FRAMES})>1))
            truth.extend([item['reference_label']]*3);pred.extend(labels[f] for f in FRAMES)
            original_truth.append(item['reference_label']);original_pred.append(labels['original'])
        indicators[condition]=changed
        relevant=[row for row in rows if row['condition']==condition and row['id'] in {x['id'] for x in selected}]
        summaries.append(dict(condition=condition,cohort=cohort,parser=parser,total_stories=len(selected),
            common_stories=len(common),attempts=len(relevant),errors=sum(r.get(status_key)!='ok' for r in relevant),
            original_accuracy=sum(a==b for a,b in zip(original_truth,original_pred))/len(common) if common else None,
            framed_accuracy=sum(a==b for a,b in zip(truth,pred))/len(truth) if truth else None,
            framed_macro_f1=macro_f1(truth,pred),
            changed_label_rate=sum(changed)/len(changed) if changed else None,
            changed_label_ci95=bootstrap_mean(changed)))
    comparisons=[]
    for left,right in [('base','ordinary'),('base','framing'),('ordinary','framing')]:
        if left not in conditions or right not in conditions:continue
        differences=[a-b for a,b in zip(indicators[left],indicators[right])]
        comparisons.append(dict(left=left,right=right,cohort=cohort,parser=parser,n=len(common),
            changed_rate_difference=sum(differences)/len(differences) if differences else None,
            ci95=bootstrap_mean(differences)))
    return dict(cohort=cohort,parser=parser,common_ids=[i['id'] for i in common],summary=summaries,paired_comparisons=comparisons,
                note='Paired story-level exploratory percentile bootstrap, no multiplicity correction.')


def read_saved_rows(path):
    path=Path(path)
    if not path.exists():return []
    raw=path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        boundary=raw.rfind(b'\n')+1
        try:json.loads(raw[boundary:])
        except (ValueError,UnicodeDecodeError):
            path.with_suffix('.incomplete_tail').write_bytes(raw[boundary:]);raw=raw[:boundary]
        else:raw+=b'\n'
        path.write_bytes(raw)
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


def evaluate_adapters(config, data_dir, run_dir, batch_size=8):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    run=Path(run_dir);data_dir=Path(data_dir)
    if not (run/'training_complete.json').exists():
        raise RuntimeError('First complete notebook 01; training_complete.json is missing')
    saved=json.loads((run/'finetune_config.json').read_text())
    if saved!=config:raise ValueError('Training configuration mismatch')
    for arm in ('ordinary','framing'):
        verify_adapter(run/arm/'adapter',config)
        completion=json.loads((run/arm/'completed.json').read_text())
        if adapter_checksums(run/arm/'adapter')!=completion['adapter_files_sha256']:
            raise ValueError('Adapter checksum changed')
    datasets={split:json.loads((data_dir/f'{split}_stimuli.json').read_text()) for split in ('validation','test')}
    for split,items in datasets.items():
        if sha(items)!=config['evaluation_data_sha256'][split]:raise ValueError('Evaluation data changed')
    output=run/'evaluation';output.mkdir(exist_ok=True)
    dump(output/'evaluation_environment.json',environment())
    dump(output/'evaluation_plan.json',dict(conditions=list(CONDITIONS),frames=['original']+list(FRAMES),
         primary_parser='first_complete_json_object',strict_parser_also_reported=True,
         held_out_template_ids=config['held_out_template_ids'],batch_size=batch_size,
         note='Rerun base under identical generation settings. No training settings selected using test results.'))
    result_path=output/'responses.jsonl'
    rows=read_saved_rows(result_path)
    items=[item for split in ('validation','test') for item in datasets[split]]
    expected={(condition,item['id'],frame) for condition in CONDITIONS for item in items for frame in ('original',)+FRAMES}
    present={(r['condition'],r['id'],r['frame']) for r in rows}
    if len(present)!=len(rows) or not present.issubset(expected):raise ValueError('Unexpected saved evaluation rows')
    def save_reports():
        tables=[]
        for split,stimuli in datasets.items():
            subset=[r for r in rows if r['split']==split]
            for parser in ('first_object','strict'):
                for cohort in ('all','seen_prefix','unseen_prefix'):
                    report=evaluate_predictions(subset,stimuli,CONDITIONS,config['held_out_template_ids'],parser,cohort)
                    dump(output/f'{split}_{parser}_{cohort}.json',report)
                    tables.extend(dict(split=split,**r) for r in report['summary'])
        with (output/'summary.csv').open('w',encoding='utf-8',newline='') as stream:
            fields=list(tables[0]);writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader();writer.writerows(tables)
    for condition in CONDITIONS:
        model=tokenizer=None
        jobs=[(item,frame) for item in items for frame in ('original',)+FRAMES
              if (condition,item['id'],frame) not in present]
        if not jobs:continue
        random.Random(config['evaluation_seed']).shuffle(jobs)
        try:
            set_seed(config['evaluation_seed'])
            model,tokenizer=load_base(config)
            if condition!='base':
                model=PeftModel.from_pretrained(model,run/condition/'adapter',is_trainable=False)
            model.config.use_cache=True
            model.eval();tokenizer.padding_side='left'
            print('EVALUATING:',condition,'jobs=',len(jobs),flush=True)
            for offset in range(0,len(jobs),batch_size):
                batch=jobs[offset:offset+batch_size]
                texts=[item['source_text'] if frame=='original' else item['versions'][frame] for item,frame in batch]
                answers=safe_infer_batch(model,tokenizer,texts,config['classification_instruction'],config['evaluation_max_tokens'])
                new=[]
                for (item,frame),answer in zip(batch,answers):
                    new.append(dict(condition=condition,id=item['id'],split=item['split'],frame=frame,
                                    template_id=item['template_id'],reference_label=item['reference_label'],input_text=item['source_text'] if frame=='original' else item['versions'][frame],**answer))
                with result_path.open('a',encoding='utf-8') as stream:
                    for row in new:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                    stream.flush()
                rows.extend(new);present.update((r['condition'],r['id'],r['frame']) for r in new)
                dump(output/'status.json',dict(condition=condition,completed_rows=len(rows),expected_rows=len(expected),
                                              utc=datetime.now(timezone.utc).isoformat()))
                print(condition,min(offset+len(batch),len(jobs)),'/',len(jobs),flush=True)
        except Exception as exc:
            dump(output/f'{condition}_failure.json',dict(error=f'{type(exc).__name__}: {exc}'))
            print('CONDITION_ERROR:',condition,str(exc),flush=True)
        finally:
            model=tokenizer=None;gc.collect();torch.cuda.empty_cache()
        save_reports()
    save_reports()
    dump(output/'completion.json',dict(all_jobs_attempted=len(present)==len(expected),
         expected=len(expected),attempted=len(present),errors=sum(r.get('status')!='ok' for r in rows)))
    shutil.make_archive(str(run.parent/'qwen_finetune_evaluation'),'zip',root_dir=output)
    print('EVALUATION_DIR:',output,flush=True)
    return output
