"""Frozen single-GPU HF replay workers; no Ray cluster, server, optimizer or skill generation."""
import argparse,copy,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
ASSETS=Path('/data/fd/donghaosen/Self-Distillation-AgentRL')
MODEL=ASSETS/'models/Qwen3.5-4B'
MANIFEST=ASSETS/'data/saved_skill_replay/three_conditions_14bcd_20261112/cases.jsonl'

def read(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.open() if line.strip() and line.endswith('\n')]

def worker(args):
    import numpy as np
    import torch
    from transformers import AutoModelForImageTextToText,AutoTokenizer
    from omegaconf import OmegaConf
    from agent_system.environments.env_package.alfworld.envs import AlfworldWorker,load_config_file,get_environment
    from agent_system.environments.env_package.alfworld.projection import alfworld_projection
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager
    from agent_system.memory import SimpleMemory
    from verl.trainer.ppo.reskill_grpo import condition_observation
    cfg=load_config_file(str(ROOT/'agent_system/environments/env_package/alfworld/configs/config_tw.yaml'))
    base=get_environment(cfg['env']['type'])(cfg,train_eval='train')
    manifest=MANIFEST if args.limit else MANIFEST.with_name('resolved-cases.jsonl')
    cases=read(manifest)
    if not cases:raise RuntimeError('Resolved replay manifest is required')
    # Reconstruct historical native game iterator for each original training group.
    iterators={}
    for group in sorted({c['group_index'] for c in cases if not c.get('gamefile')}):
        w=AlfworldWorker(cfg,group,copy.copy(base))
        try:iterators[group]=[next(w.env._gamefiles_iterator) for _ in range(103)]
        finally:w.env.close()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,
             dtype=torch.bfloat16,attn_implementation='flash_attention_2').cuda().eval()
    model.requires_grad_(False)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert not __import__('ray').is_initialized()
    verification={'model':str(MODEL),'training':False,'trainable_parameters':0,
                  'ray_initialized':False,'skill_generation':False,'skill_rewrite':False,
                  'manifest':str(manifest),'shard':args.shard}
    (Path(args.output)/f'verification-{args.shard}.json').write_text(json.dumps(verification,indent=2))
    outfile=Path(args.output)/f'results-{args.shard}.jsonl'
    finished={r['case_id'] for r in read(outfile)}
    selected=[(i,c) for i,c in enumerate(cases) if i%args.shards==args.shard]
    if args.limit:selected=selected[:args.limit]
    for case_id,case in selected:
        if case_id in finished:continue
        record=dict(case_id=case_id,source_step=case['source_step'],condition=case['condition'],
                    paired_case=case['paired_case'],task=case['task'],skill=case['skill'])
        if case['skill'] is None:
            record.update(status='missing_source_skill',success=None)
            with outfile.open('a') as f:f.write(json.dumps(record)+'\n')
            continue
        # Original workers use seed=group and one reset per training collection.
        # Validate exact historical observation; never silently pick another task.
        path=case.get('gamefile');w=None
        if path is None:
            candidates=[iterators[case['group_index']][case['source_step']-1]]
            path=candidates[0]
        w=AlfworldWorker(cfg,case.get('group_index',0),copy.copy(base),path)
        try:
            obs,info=w.reset();actual_task=obs[0].split('Your task is to: ',1)[-1].strip()
            if actual_task!=case['task']:raise ValueError(f'Task mismatch for case {case_id}: {actual_task}')
            if case.get('original_observations') and obs[0]!=case['original_observations'][0]:
                raise ValueError(f'Historical initial observation mismatch for case {case_id}, file {path}')
            manager=AlfWorldEnvironmentManager.__new__(AlfWorldEnvironmentManager)
            manager.config=OmegaConf.create({'env':{'history_length':2,'disable_thinking':True}})
            manager.memory=SimpleMemory();manager.memory.reset(1);manager.tasks=[case['task']]
            trajectory=[];won=False
            # Same case seed across initial/refined; per-turn seeds protect pairing from length changes.
            seed=int.from_bytes(hashlib.sha256(case['paired_case'].encode()).digest()[:4],'big')%(2**31-1)
            for turn in range(30):
                prompt=manager.build_text_obs(obs,info['admissible_commands'],init=turn==0)[0]
                if case['skill']:prompt=condition_observation(prompt,case['skill'],'alfworld/AlfredTWEnv')
                ids=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,
                          add_generation_prompt=True,enable_thinking=False,return_tensors='pt',return_dict=False)
                # Preserve native left-truncation budget for action prompts.
                ids=ids[:,-2048:].cuda()
                torch.manual_seed(seed+turn);torch.cuda.manual_seed_all(seed+turn)
                with torch.inference_mode():
                    generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                             max_new_tokens=512,do_sample=True,temperature=0.4,top_p=1.0,top_k=0,
                             pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
                response=tokenizer.decode(generated[0,ids.shape[1]:],skip_special_tokens=True)
                actions,valid=alfworld_projection([response],info['admissible_commands'],require_thinking=False)
                previous=obs;obs,reward,done,info=w.step(actions[0])
                manager.memory.store({'text_obs':previous,'action':actions})
                won=bool(info.get('won',[False])[0])
                trajectory.append(dict(turn=turn,response=response,action=actions[0],valid=valid[0],
                                       observation=previous[0],next_observation=obs[0],reward=float(reward[0])))
                if done[0]:break
            record.update(status='completed',success=won,gamefile=str(path),episode_steps=len(trajectory),
                          trajectory=trajectory,seed=seed)
            with outfile.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
            print(json.dumps({k:record[k] for k in ['case_id','source_step','condition','success','episode_steps']}),flush=True)
        finally:w.env.close()

def supervise(args):
    import wandb,re
    destination=Path(args.output);destination.mkdir(parents=True,exist_ok=True)
    if not args.limit and not MANIFEST.with_name('resolved-cases.jsonl').is_file():
        raise RuntimeError('Task-instance resolution must pass before full replay')
    if not os.environ.get('WANDB_API_KEY'):
        rules=(ROOT.parent/'AGENTS.md').read_text()
        match=re.search(r'wandb_v1_[A-Za-z0-9_-]+',rules)
        if not match:raise RuntimeError('W&B API key unavailable')
        os.environ['WANDB_API_KEY']=match.group()
    run=wandb.init(project='reskill-skill-quality',name=destination.name,mode='online',
         dir=str(ASSETS/'wandb'),config={'model':str(MODEL),'frozen':True,'source_steps':list(range(5,101,5)),
         'conditions':['initial','refined','validation'],'history_length':2,'max_env_steps':30,
         'temperature':0.4,'max_prompt_tokens':2048,'max_response_tokens':512,'optimizer':None,
         'backend':'transformers-bf16-flash_attention_2','manifest':str(MANIFEST if args.limit else MANIFEST.with_name('resolved-cases.jsonl')),
         'missing_skill_policy':'skip_and_report','generation_and_rewrite':False})
    (destination/'run.json').write_text(json.dumps({'wandb_url':run.url,'run_id':run.id,'frozen_model':str(MODEL),'stage':'running','tmux_session':os.environ.get('SKILL_REPLAY_SESSION'), 'output':str(destination)},indent=2))
    run.define_metric('source_step')
    for name in ['initial','refined','validation','paired']:
        run.define_metric(name+'/*',step_metric='source_step')
    print('WANDB_RUN_URL '+str(run.url),flush=True)
    children=[];logs=[]
    try:
        for shard in range(args.shards):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(shard))
            log=(destination/f'worker-{shard}.log').open('a');logs.append(log)
            command=[sys.executable,__file__,'--worker','--output',str(destination),'--shard',str(shard),'--shards',str(args.shards)]
            if args.limit:command+=['--limit',str(args.limit)]
            children.append(subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT))
        last=-1;logged_steps=set()
        while True:
            rows=[r for s in range(args.shards) for r in read(destination/f'results-{s}.jsonl')]
            if len(rows)!=last:
                payload={'progress/completed':sum(r['status']=='completed' for r in rows),'progress/skipped':sum(r['status']!='completed' for r in rows)}
                summary=[]
                for step in range(5,101,5):
                    for condition in ['initial','refined','validation']:
                        group=[r for r in rows if r['source_step']==step and r['condition']==condition and r['status']=='completed']
                        if group:
                            rate=sum(r['success'] for r in group)/len(group)
                            payload[f'{condition}/source_step_{step}/success_rate']=rate
                            summary.append(dict(source_step=step,condition=condition,n=len(group),success_rate=rate))
                run.log(payload);(destination/'summary.json').write_text(json.dumps(summary,indent=2))
                for step in range(5,101,5):
                    batch=[r for r in rows if r['source_step']==step]
                    if len(batch)==160 and step not in logged_steps:
                        metrics={'source_step':step}
                        for condition in ['initial','refined','validation']:
                            valid=[r for r in batch if r['condition']==condition and r['status']=='completed']
                            metrics[condition+'/success_rate']=sum(r['success'] for r in valid)/max(len(valid),1)
                            metrics[condition+'/evaluated']=len(valid)
                        pairs={}
                        for row in batch:
                            if row['condition'] in ['initial','refined'] and row['status']=='completed':
                                pairs.setdefault(row['paired_case'],{})[row['condition']]=row['success']
                        complete=[pair for pair in pairs.values() if len(pair)==2]
                        metrics['paired/refined_minus_initial']=sum(int(v['refined'])-int(v['initial']) for v in complete)/max(len(complete),1)
                        metrics['paired/evaluated']=len(complete)
                        run.log(metrics);logged_steps.add(step)
                print(json.dumps(payload),flush=True);last=len(rows)
            statuses=[p.poll() for p in children]
            if any(s is not None and s!=0 for s in statuses):raise RuntimeError(f'Replay worker failed: {statuses}')
            if all(s is not None for s in statuses):break
            time.sleep(10)
        run.finish();stage='completed'
    except BaseException:
        for p in children:
            if p.poll() is None:p.terminate()
        run.finish(exit_code=1);stage='failed'
        raise
    finally:
        for log in logs:log.close()
        if 'stage' in locals():
            (destination/'stage.json').write_text(json.dumps({'stage':stage}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--worker',action='store_true');parser.add_argument('--output',required=True)
    parser.add_argument('--shards',type=int,default=4);parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    (worker if args.worker else supervise)(args)
