"""Native SearchQA/ReSkill integration with mocked retrieval, no listener/GPU."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from verl import DataProto
from test_reskill_grpo import config,trainer,FakeActor,artifact_directory
from verl.trainer.ppo.reskill_grpo import GRPOSkillRefinement,condition_observation
from agent_system.environments.env_package.search.envs import SearchMultiProcessEnv


class Actor(FakeActor):
    def __init__(self,tokenizer):
        super().__init__(tokenizer)
        self.action_turn=0

    def generate_sequences(self,batch):
        self.requests.append(batch)
        special=batch.meta_info.get('skill_refinement_generation',False)
        if special:
            prompt=self.tokenizer.decode(batch.batch['input_ids'][0])
            text=('<skill>Distinguish the requested entity from similar names using returned passages.</skill>'
                  if '"trajectories"' in prompt else
                  '<skill>Identify the requested fact and use observed evidence to resolve it.</skill>')
            texts=[text]*len(batch)
        else:
            self.action_turn+=1
            texts=(['<search>France capital</search>']*len(batch) if self.action_turn==1 else
                   ['<answer>Paris</answer>' if i==0 else '<answer>London</answer>' for i in range(len(batch))])
        rows=[self.tokenizer.encode(text)+[1] for text in texts]
        responses=torch.zeros(len(rows),512,dtype=torch.long)
        for i,row in enumerate(rows):responses[i,:len(row)]=torch.tensor(row)
        inputs=torch.cat((batch.batch['input_ids'],responses),-1)
        mask=torch.cat((batch.batch['attention_mask'],responses.ne(0).long()),-1)
        return DataProto.from_dict(tensors={'prompts':batch.batch['input_ids'],'responses':responses,
             'input_ids':inputs,'attention_mask':mask,'position_ids':(mask.cumsum(-1)-1).clamp_min(0)})


class SearchSkillTests(unittest.TestCase):
    def controller(self):
        cfg=config();cfg.env.env_name='search';cfg.env.max_steps=4;cfg.env.history_length=4
        cfg.data.max_prompt_length=4096
        cfg.env.search=OmegaConf.create({'search_url':'http://127.0.0.1:19080/retrieve',
                                        'topk':3,'timeout':60,'log_requests':False})
        t=trainer(cfg)
        return t,GRPOSkillRefinement(t)

    def test_question_identity_never_contains_or_depends_on_gold_answer(self):
        row={'question':'Which city?','data_source':'nq','ground_truth':{'target':['HIDDEN_GOLD']}}
        env=SimpleNamespace(reset=lambda extras:None)
        question,info=SearchMultiProcessEnv._sync_reset(SimpleNamespace(max_steps=4),env,row)
        other={**row,'ground_truth':{'target':['DIFFERENT_GOLD']}}
        _,info2=SearchMultiProcessEnv._sync_reset(SimpleNamespace(max_steps=4),env,other)
        self.assertEqual(question,row['question'])
        self.assertEqual(info['eval_task_id'],info2['eval_task_id'])
        self.assertNotIn('HIDDEN_GOLD',json.dumps(info))
        self.assertNotIn('ground_truth',info)

    def test_multiline_question_and_native_action_instructions_are_preserved(self):
        text="You are an agent.\nYour question: First line?\nSecond line.\n\nNow it's your turn to respond.\nUse search or answer."
        result=condition_observation(text,'A task-specific procedure.')
        self.assertIn('Your question: First line?\nSecond line.',result)
        self.assertLess(result.index('Second line.'),result.index('Episode-Level Skill'))
        self.assertTrue(result.endswith('Use search or answer.'))

    def test_quality_replay_remains_disabled(self):
        t,_=self.controller();t.config.algorithm.reskill_grpo.rewrite_quality.enable=True
        with self.assertRaisesRegex(ValueError,'SearchQA paired'):GRPOSkillRefinement(t)

    def test_short_validation_batch_can_reach_horizon_without_dummy_reward_crash(self):
        t,_=self.controller();t.config.env.max_steps=2
        native=SearchMultiProcessEnv(env_num=4,group_n=1,env_config=t.config.env)
        row={'question':'Which city?','data_source':'nq','ground_truth':{'target':['Paris']}}
        response={'result':[[{'document':{'contents':'A passage.'},'score':.9}]]}
        try:
            obs,_=native.reset([row]);self.assertEqual(len(obs),1)
            with patch('agent_system.environments.env_package.search.third_party.skyrl_gym.tools.search.call_search_api',
                       return_value=(response,None)):
                native.step(['<search>city</search>'])
                obs,rewards,dones,_=native.step(['<answer>Paris</answer>'])
            self.assertEqual(len(obs),1)
            self.assertEqual(rewards,[1.])
            self.assertEqual(dones,[True])
        finally:native.close()

    def test_mixed_question_ids_are_rejected_before_model_generation(self):
        t,c=self.controller()
        with patch.object(c,'_generate') as generate:
            with self.assertRaisesRegex(ValueError,'same task ID'):
                c.begin_rollout({'text':['obs']*2,'anchor':['same']*2},
                                SimpleNamespace(tasks=['same']*2),None,'train',task_ids=['q1','q2'])
            generate.assert_not_called()

    def test_validation_preserves_native_rewards_and_records_full_success(self):
        with artifact_directory() as temp:
            t,c=self.controller();c.root=Path(temp)/'skill_refinement'
            context={'tasks':['question1','question2'],'skills':['plan1','plan2'],
                     'raw_skills':['<skill>plan1</skill>','<skill>plan2</skill>'],
                     'episode_skills':['plan1','plan2'],'group_size':1,'initial_task_ids':['q1','q2']}
            episodes=[[{'active_masks':True}],[{'active_masks':True}]]
            c.finish_rollout(context,episodes,[0.,1.],None,'validate')
            rows=[json.loads(l) for l in (Path(temp)/'validation_skills/step-1.jsonl').read_text().splitlines()]
            self.assertEqual([x['episode_reward'] for x in rows],[0.,1.])
            self.assertEqual([x['success'] for x in rows],[False,True])
            self.assertEqual([x['task_id'] for x in rows],['q1','q2'])

    def test_native_query_answer_rollout_rewrite_and_sft_use_only_observed_evidence(self):
        from agent_system.environments.env_manager import SearchEnvironmentManager
        from agent_system.environments.env_package.search.projection import search_projection
        from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
        with artifact_directory() as temp:
            t,_=self.controller();t.traj_collector=TrajectoryCollector(t.config,t.tokenizer)
            c=GRPOSkillRefinement(t);c.root=Path(temp)/'skill_refinement'
            native=SearchMultiProcessEnv(env_num=1,group_n=2,env_config=t.config.env)
            manager=SearchEnvironmentManager(native,search_projection,t.config)
            row={'question':'What is the capital of France?','data_source':'nq','ground_truth':{'target':['Paris']}}
            batch=DataProto.from_dict(tensors={'input_ids':torch.zeros(1,1,dtype=torch.long)},
                  non_tensors={'raw_prompt':np.asarray([[]],dtype=object),
                               'env_kwargs':np.asarray([row],dtype=object),'data_source':np.asarray(['nq'],dtype=object)},
                  meta_info={'eos_token_id':1,'pad_token_id':0,'validate':False})
            response={'result':[[{'document':{'contents':'France has Paris as its capital.'},'score':.9}]]}
            actor=Actor(t.tokenizer)
            try:
                with patch('agent_system.environments.env_package.search.third_party.skyrl_gym.tools.search.call_search_api',
                           return_value=(response,None)) as api:
                    output=t.traj_collector.multi_turn_loop(batch,actor,manager)
                self.assertEqual(api.call_count,2)
                self.assertIn('unverified working plan',t.tokenizer.decode(actor.requests[1].batch['input_ids'][0]))
                output=c.prepare_actor_batch(output,{})
                record=json.loads((c.root/'step-1.jsonl').read_text())['groups'][0]
                self.assertEqual([x['reward'] for x in record['trajectories']],[1.,0.])
                self.assertEqual([x['success'] for x in record['trajectories']],[True,False])
                self.assertTrue(record['accepted'])
                evidence=json.loads(record['rewrite_prompt'][record['rewrite_prompt'].index('{'):])
                self.assertIn('France has Paris',evidence['trajectories'][0]['steps'][0]['next_observation'])
                self.assertNotIn('Your question:',evidence['trajectories'][0]['steps'][0]['next_observation'])
                self.assertEqual(evidence['trajectories'][0]['action_sequence'][0]['action'],
                                 '<search>France capital</search>')
                self.assertNotIn('ground_truth',record['rewrite_prompt'])
                self.assertNotIn('"target"',record['rewrite_prompt'])
                self.assertIn('skill_refinement',output.meta_info)
                payload=output.meta_info['skill_refinement'];width=payload['responses'].shape[1]
                initial=t.tokenizer.decode(actor.requests[0].batch['input_ids'][0])
                self.assertEqual(t.tokenizer.decode(payload['input_ids'][0,:-width]),initial)
            finally:
                native.close()


if __name__=='__main__':unittest.main()
