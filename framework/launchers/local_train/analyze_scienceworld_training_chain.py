"""Offline, CPU-only causal-path audit of saved ScienceWorld trajectories."""
import collections
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import numpy as np
import torch
from omegaconf import OmegaConf
from verl import DataProto
from agent_system.multi_turn_rollout.utils import adjust_batch
from agent_system.scienceworld_protocol import resolve_item
from agent_system.environments.env_package.scienceworld.envs import scienceworld_projection
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from verl.trainer.ppo.ray_trainer import apply_invalid_action_penalty
from agent_system.reward_manager.episode import EpisodeRewardManager

ROOT=Path(__file__).resolve().parents[2]
ASSETS=Path('/data/fd/donghaosen/Self-Distillation-AgentRL')

class Tokenizer:
    def decode(self,*args,**kwargs):return 'audit'


def main():
    update_path=Path(json.loads((ROOT/'local_assets/setup/latest-scienceworld-9b-update-repair.json').read_text())['plan'])
    record=json.loads(update_path.read_text())['run']
    base=ASSETS/'training/checkpoints/reskill_grpo/scienceworld'/record['name']
    cutoff=record['completed_steps']
    previous_cfg=Path(json.loads((ROOT/'local_assets/setup/latest-scienceworld-9b-repair.json').read_text())['plan']).parent/'resolved-config.yaml'
    text=previous_cfg.read_text();cfg=OmegaConf.create(text[text.index('data:\n'):])
    stage=ASSETS/'training/analyses'/record['name']/('chain-audit-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    stage.mkdir(parents=True);(ROOT/'local_assets/setup/latest-scienceworld-chain-audit.json').write_text(json.dumps({'directory':str(stage)},indent=2)+'\n')
    errors=collections.Counter();bins={};per_step=[];examples={};replay=[]
    all_rewards=[]
    for step in range(1,cutoff+1):
        file=base/'skill_refinement'/f'step-{step}.jsonl'
        if not file.exists():continue
        groups=[g for line in file.read_text().splitlines() for g in json.loads(line)['groups']]
        row_rewards=[];row_groups=[];row_traj=[];row_valid=[];row_episode_length=[];row_actions=[]
        stat=collections.Counter(groups=len(groups));action_counts=collections.Counter();category_stats=collections.defaultdict(collections.Counter)
        for group_index,g in enumerate(groups):
            meta=resolve_item(g['task_id']);category=meta['category'];traces=g['trajectories']
            if len(traces)!=8:errors['group_size']+=1
            scores=np.array([t['native_score']/100 for t in traces]);shaped=np.array([t['reward'] for t in traces])
            stat['accepted_groups']+=bool(g['accepted']);stat['constant_outcome_groups']+=bool(np.ptp(scores)<1e-7)
            stat['full_success_groups']+=bool(np.any(scores>=1));stat['positive_groups']+=bool(np.any(scores>0))
            for trajectory_index,t in enumerate(traces):
                turns=t['steps'];native=t['native_score'];reward=t['reward'];total=sum(x['reward'] for x in turns)
                errors['reward_sum']+=abs(total-reward)>1e-6;errors['reward_scale']+=abs(reward-native/100)>1e-6
                errors['terminal_score']+=abs(turns[-1]['native_score']-native)>1e-6
                errors['nonterminal_rewards']+=any(abs(x['reward'])>1e-7 for x in turns[:-1])
                errors['task_response_horizon']+=len(turns)>20
                stat['trajectories']+=1;stat['horizon_trajectories']+=len(turns)>=20
                stat['successful_trajectories']+=native>=100;category_stats[category]['trajectories']+=1
                category_stats[category]['successful']+=native>=100;category_stats[category]['horizon']+=len(turns)>=20
                last_score=0.;last_action=None
                for turn in turns:
                    action,valid=scienceworld_projection(turn['response']);score=turn['native_score'];isvalid=turn['valid_action']
                    if not valid and isvalid:errors['projection_invalid_marked_valid']+=1
                    stat['turns']+=1;stat['invalid_turns']+=not isvalid;stat['adjacent_repeats']+=action==last_action
                    action_counts[action.lower()]+=1;stat['observation_only_turns']+=action.lower() in ('look around','task','inventory')
                    stat['flat_score_turns']+=score==last_score;last_score=score;last_action=action
                    row_rewards.append(reward);row_groups.append(str(group_index));row_traj.append(str(group_index)+'-'+str(trajectory_index));row_valid.append(isvalid);row_episode_length.append(len(turns));row_actions.append(action.lower())
                if category not in examples and 0<native<100 and len(turns)==20:
                    examples[category]={'step':step,'task_id':g['task_id'],'task':g['task'],'skill':g['initial_skill'],'score':native,'actions':[{'action':scienceworld_projection(x['response'])[0],'score':x['native_score'],'observation':x['next_observation'][:400]} for x in turns]}
                # Native probes cover one completed and several partially completed categories.
                label='success' if native>=100 else ('partial' if 0<native<100 else 'failure')
                if (category,label) not in {(x['category'],x['label']) for x in replay}:
                    replay.append({'category':category,'label':label,'task':meta,'task_description':g['task'],'expected_final_score':native,'expected_total_reward':reward,'trace':turns,'source_step':step})
        n=len(row_rewards)
        batch=DataProto.from_dict(tensors={'input_ids':torch.ones((n,2),dtype=torch.long),'prompts':torch.ones((n,1),dtype=torch.long),'responses':torch.ones((n,1),dtype=torch.long),'attention_mask':torch.ones((n,2),dtype=torch.long)},non_tensors={'episode_rewards':np.asarray(row_rewards),'episode_lengths':np.asarray(row_episode_length),'is_action_valid':np.asarray(row_valid,dtype=np.bool_),'data_source':np.asarray(['audit']*n,dtype=object),'uid':np.asarray(row_groups,dtype=object),'traj_uid':np.asarray(row_traj,dtype=object)})
        result=EpisodeRewardManager(Tokenizer(),0)(batch,return_dict=True)
        batch.batch['token_level_scores']=result['reward_tensor']
        apply_invalid_action_penalty(batch,.1)
        expected=torch.tensor(np.array(row_rewards)-.1*(1-np.array(row_valid,dtype=float)),dtype=torch.float32)
        errors['reward_pipeline']+=not torch.allclose(batch.batch['token_level_scores'][:,0],expected,atol=1e-6)
        baseline_adv,_=compute_grpo_outcome_advantage(batch.batch['token_level_scores'],torch.ones((n,1)),batch.non_tensor_batch['uid'],batch.non_tensor_batch['traj_uid'])
        baseline_adv=baseline_adv[:,0]
        stat['zero_advantage_turns']=int((baseline_adv.abs()<1e-7).sum())
        stat['positive_advantage_turns']=int((baseline_adv>1e-7).sum())
        stat['positive_advantage_observation_only']=sum(v>1e-7 and a in ('look around','task','inventory') for v,a in zip(baseline_adv.tolist(),row_actions))
        np.random.seed(step)
        padded=adjust_batch(cfg,batch)
        n_padded=len(padded)
        stat['added_training_rows']=n_padded-n;stat['padded_training_rows']=n_padded
        stat['short_ppo_minibatch_present']=n_padded%int(cfg.actor_rollout_ref.actor.ppo_mini_batch_size)!=0
        padded_adv,_=compute_grpo_outcome_advantage(padded.batch['token_level_scores'],torch.ones((n_padded,1)),padded.non_tensor_batch['uid'],padded.non_tensor_batch['traj_uid'])
        delta=(padded_adv[:n,0]-baseline_adv).abs()
        stat['padding_advantage_sign_changes']=int(((baseline_adv*padded_adv[:n,0])<0).sum())
        details={'step':step,**dict(stat),'score_mean':float(np.mean(row_rewards)),'added_rows_fraction':(n_padded-n)/n,'padding_seed_for_audit_only':step,'padding_adv_abs_delta_mean':float(delta.mean()),'padding_adv_abs_delta_max':float(delta.max()),'common_actions':action_counts.most_common(8),'category_stats':dict(category_stats)}
        per_step.append(details)
        key='early_1_10' if step<=10 else ('middle_11_30' if step<=30 else 'late_31_plus')
        if key not in bins:bins[key]=collections.Counter()
        bins[key].update(stat)
        if step%10==0:print(json.dumps({'audited_step':step,'native_rows':n,'duplicated_rows':n_padded-n}),flush=True)
    report={'source_run':record['name'],'cutoff_step':cutoff,'current_run_unchanged':True,'errors':dict(errors),'period_counts':{k:dict(v) for k,v in bins.items()},'per_step':per_step,'examples':examples,'padding_advantage_comparison_note':'Counts are reconstructed exactly from saved active turns; duplicate selection uses explicit audit seeds, not unknown original RNG state. It demonstrates sensitivity rather than replaying the original duplicate indices.'}
    (stage/'offline-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    # Keep native replay small and do not start a model or change training settings.
    selection=[]
    for category in ('test_conductivity','find','lifespan','measure'):
        for label in ('partial','success'):
            chosen=next((x for x in replay if x['category']==category and x['label']==label),None)
            if chosen:selection.append(chosen)
    (stage/'native-replay-input.json').write_text(json.dumps(selection,indent=2)+'\n')
    print(json.dumps({'directory':str(stage),'errors':dict(errors),'period_counts':report['period_counts'],'replay_cases':len(selection)},indent=2),flush=True)

if __name__=='__main__':main()
