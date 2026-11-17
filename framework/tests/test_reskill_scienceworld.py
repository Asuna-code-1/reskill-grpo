"""ScienceWorld ReSkill contracts; no JVM, Ray cluster, sockets, or model forward."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from verl import DataProto
from test_reskill_grpo import config, trainer, FakeActor, artifact_directory
from verl.trainer.ppo.reskill_grpo import GRPOSkillRefinement, condition_observation, refinement_metrics
from agent_system.environments.env_package.scienceworld.envs import (
    ScienceWorldMultiProcessEnv, ScienceWorldWorker, scienceworld_java_options,
)


class ScienceWorldSkillTests(unittest.TestCase):
    def controller(self):
        cfg=config();cfg.env.env_name='scienceworld';cfg.data.max_prompt_length=4096
        cfg.data.apply_chat_template_kwargs={'enable_thinking':False}
        t=trainer(cfg)
        return t, GRPOSkillRefinement(t)

    def episodes(self,t,scores):
        return [[{'active_masks':True,'anchor_obs':'A cabinet contains a thermometer.',
                  'responses':t.tokenizer.encode('<action>look around</action>'),
                  'skill_refinement_next_obs':'You see the thermometer.',
                  'rewards':score/100.,'scienceworld_score':score,'is_action_valid':True}]
                for score in scores]

    def context(self):
        return {'tasks':['Measure the water temperature.'],'skills':['Find and use the thermometer.'],
                'raw_skills':['<skill>Find and use the thermometer.</skill>'],'group_size':2,
                'initial_task_ids':['sciworld_120']*2}

    def test_partial_progress_is_not_success_and_grpo_rewards_are_preserved(self):
        for scores,accepted in [([20.,50.],False),([50.,100.],True)]:
            with self.subTest(scores=scores),artifact_directory() as tmp:
                t,c=self.controller();c.root=Path(tmp)/'skill_refinement'
                episodes=self.episodes(t,scores);rewards=[s/100 for s in scores]
                with patch.object(c,'_generate',return_value=['<skill>Use the observed thermometer on the water, then read its measurement.</skill>']):
                    c.finish_rollout(self.context(),episodes,rewards,None,'train')
                group=json.loads((c.root/'step-1.jsonl').read_text())['groups'][0]
                self.assertEqual(group['accepted'],accepted)
                self.assertEqual([r['reward'] for r in group['trajectories']],rewards)
                self.assertEqual([r['success'] for r in group['trajectories']],[s>=100 for s in scores])
                self.assertEqual(group['task_id'],'sciworld_120')
                self.assertEqual(c.pending_metrics['skill_refinement/task_success_rate'],sum(s>=100 for s in scores)/2)
                packed=json.loads(group['rewrite_prompt'])
                self.assertEqual(packed['trajectories'][0]['native_score'],scores[0])
                self.assertEqual(packed['trajectories'][0]['action_sequence'][0]['action'],'look around')
                self.assertNotIn('purchase_feedback',packed['trajectories'][0])

    def test_validation_records_final_native_score_and_all_actual_skills(self):
        with artifact_directory() as tmp:
            t,c=self.controller();c.root=Path(tmp)/'skill_refinement'
            context=self.context();context['group_size']=1;context['tasks']*=2
            context['skills']*=2;context['raw_skills']*=2
            context['episode_skills']=list(context['skills'])
            c.finish_rollout(context,self.episodes(t,[40.,100.]),[.4,1.],None,'validate')
            rows=list(map(json.loads,(Path(tmp)/'validation_skills/step-1.jsonl').read_text().splitlines()))
            self.assertEqual([r['success'] for r in rows],[False,True])
            self.assertEqual([r['native_score'] for r in rows],[40.,100.])
            self.assertEqual([r['episode_reward'] for r in rows],[.4,1.])
            self.assertTrue(all(r['task_id']=='sciworld_120' for r in rows))

    def test_quality_replay_guard_and_missing_score_fail_loudly(self):
        t,c=self.controller();t.config.algorithm.reskill_grpo.rewrite_quality.enable=True
        with self.assertRaisesRegex(ValueError,'ScienceWorld paired'):GRPOSkillRefinement(t)
        t.config.algorithm.reskill_grpo.rewrite_quality.enable=False
        episodes=self.episodes(t,[50.,100.]);episodes[0][0].pop('scienceworld_score')
        with self.assertRaisesRegex(ValueError,'final native score'):
            c.finish_rollout(self.context(),episodes,[.5,1.],None,'train')

    def test_multiline_task_and_final_native_action_instruction_are_preserved(self):
        native='Action help.\nTask: Measure the water.\nRecord its temperature.\n\nRecent interaction history:\n(none)\n\nCurrent observation:\nA laboratory.\n\nYour next action:'
        conditioned=condition_observation(native,'Locate and use the thermometer.')
        self.assertIn('Task: Measure the water.\nRecord its temperature.',conditioned)
        self.assertLess(conditioned.index('Episode-Level Skill'),conditioned.index('Recent interaction history:'))
        self.assertTrue(conditioned.endswith('Your next action:'))

    def test_native_identity_allows_observation_variants_without_changing_inputs(self):
        with artifact_directory() as tmp:
            t,c=self.controller();c.root=Path(tmp)/'skill_refinement'
            anchors=['A room.\n\ta table\n\ta cupboard\n',
                     'A room.\n\ta cupboard\n\ta table\n']
            obs={'text':list(anchors),'anchor':list(anchors)}
            envs=SimpleNamespace(tasks=['Measure the water temperature.']*2)
            with patch.object(c,'_generate',return_value=['<skill>Use the thermometer.</skill>']) as generate:
                context=c.begin_rollout(obs,envs,None,'train',task_ids=['sciworld_120']*2)
            generate.assert_called_once()
            self.assertEqual(context['group_size'],2)
            self.assertEqual(obs,{'text':anchors,'anchor':anchors})
            self.assertEqual(c.pending_metrics['skill_refinement/initial_observation_variant_groups'],1)
            path=Path(tmp)/'environment_diagnostics/initial-observations-step-1-train.jsonl'
            record=json.loads(path.read_text())
            self.assertEqual(record['task_id'],'sciworld_120')
            self.assertEqual(record['initial_observations'],anchors)

    def test_native_grouping_still_requires_matching_ids_and_task_descriptions(self):
        for task_ids,tasks,message in [
            (None,['task']*2,'native task IDs'),
            (['sciworld_120','sciworld_121'],['task']*2,'same task ID'),
            (['sciworld_120']*2,['task','other task'],'same task'),
        ]:
            with self.subTest(task_ids=task_ids,tasks=tasks):
                t,c=self.controller()
                with patch.object(c,'_generate') as generate:
                    with self.assertRaisesRegex(ValueError,message):
                        c.begin_rollout({'text':['obs']*2,'anchor':['obs']*2},
                                        SimpleNamespace(tasks=tasks),None,'train',task_ids=task_ids)
                    generate.assert_not_called()

    def test_worker_runtime_is_scoped_and_does_not_start_simulator(self):
        runtime={}
        factory=SimpleNamespace(options=lambda **kw:runtime.update(kw) or SimpleNamespace())
        cfg=SimpleNamespace(max_steps=20,get=lambda key,default:default)
        with patch('ray.remote',return_value=lambda cls:factory),patch.dict(os.environ,{'SCIENCEWORLD_WORKER_PYTHON':os.sys.executable}):
            env=ScienceWorldMultiProcessEnv(16,8,cfg,{'num_cpus':.1})
        self.assertEqual(runtime['runtime_env']['py_executable'],os.sys.executable)
        self.assertEqual(runtime['runtime_env']['env_vars']['CUDA_VISIBLE_DEVICES'],'')
        self.assertIn('/lib/jvm/bin:',runtime['runtime_env']['env_vars']['PATH'])
        self.assertEqual(runtime['runtime_env']['env_vars']['JAVA_TOOL_OPTIONS'],
                         '-Xmx512m -XX:-UsePerfData')
        self.assertEqual(env.workers,[])

    def test_perf_guard_preserves_other_options_and_overrides_inherited_enable(self):
        options='-Xmx512m -Dlabel="a b" -XX:+UsePerfData'
        result=scienceworld_java_options(options)
        self.assertEqual(result,options+' -XX:-UsePerfData')
        self.assertEqual(scienceworld_java_options(result),result)
        self.assertEqual(scienceworld_java_options(''),'-XX:-UsePerfData')

    def test_direct_native_workers_also_disable_shared_perf_files(self):
        with patch('agent_system.environments.env_package.scienceworld.envs.version',return_value='1.2.3'), \
             patch.dict(os.environ,{'JAVA_TOOL_OPTIONS':'-Xmx256m -XX:+UsePerfData'}):
            worker=ScienceWorldWorker(20,'score')
            self.assertEqual(os.environ['JAVA_TOOL_OPTIONS'],
                             '-Xmx256m -XX:+UsePerfData -XX:-UsePerfData')
            self.assertEqual(worker.max_steps,20)
            self.assertEqual(worker.reward_mode,'score')
            self.assertIsNone(worker.env)

    def test_real_execution_prompt_keeps_native_feedback_skill_and_history(self):
        from agent_system.environments.env_package.scienceworld.manager import ScienceWorldEnvironmentManager
        t,_=self.controller()
        manager=ScienceWorldEnvironmentManager.__new__(ScienceWorldEnvironmentManager)
        manager.config=t.config
        manager.envs=SimpleNamespace(
            reset=lambda tasks:(['A closed door to the kitchen.'],
                                [{'task_description':'Find the thermometer.\nMeasure water.'}]),
            step_at=lambda indices,actions:(['The door is now open.'],[0.],[False],[{}]))
        obs,_=manager.reset([{}])
        conditioned=condition_observation(obs['text'][0],'Open the door and find the thermometer.')
        self.assertEqual(obs['anchor'],['A closed door to the kitchen.'])
        self.assertIn('Task: Find the thermometer.\nMeasure water.',conditioned)
        self.assertEqual(conditioned.count('Episode-Level Skill'),1)
        self.assertLess(conditioned.index('Episode-Level Skill'),conditioned.index('Recent interaction history:'))
        self.assertTrue(conditioned.endswith('Your next action:'))
        advanced,reward,done,_=manager.step_at([0],['<action>open door to kitchen</action>'])
        self.assertEqual(advanced['anchor'],['The door is now open.'])
        self.assertIn('Observation: A closed door to the kitchen.\nAction: <action>open door to kitchen</action>',
                      advanced['text'][0])
        self.assertIn('Current observation:\nThe door is now open.',advanced['text'][0])
        self.assertTrue(advanced['text'][0].endswith('Your next action:'))
        self.assertEqual(reward.tolist(),[0.])
        self.assertEqual(done.tolist(),[False])

    def test_collector_rejects_mixed_task_ids_in_a_group(self):
        from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
        t,c=self.controller();collector=TrajectoryCollector(t.config,t.tokenizer);collector.skill_refinement=c
        class Envs:
            def reset(self,kwargs):
                return {'text':['obs']*2,'anchor':['same']*2,'image':None},[{'eval_task_id':'sciworld_120'},{'eval_task_id':'sciworld_121'}]
        batch=DataProto.from_dict(tensors={'input_ids':torch.zeros(2,1,dtype=torch.long)},
                                 non_tensors={'raw_prompt':np.asarray([[],[]],dtype=object),
                                              'data_source':np.asarray(['scienceworld/measure']*2,dtype=object)})
        with self.assertRaisesRegex(ValueError,'different task IDs'):
            collector.vanilla_multi_turn_loop(batch,None,Envs())

    def test_collector_transfers_native_scores_and_keeps_task_to_skill_sft(self):
        from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
        with artifact_directory() as tmp:
            t,_=self.controller();t.traj_collector=TrajectoryCollector(t.config,t.tokenizer)
            c=GRPOSkillRefinement(t);c.root=Path(tmp)/'skill_refinement'
            class Envs:
                tasks=['Measure the water temperature.']*2
                def obs(self):return {'text':['Task: Measure water.\n\nRecent interaction history:\n(none)\n\nCurrent observation:\nA thermometer.\n\nYour next action:']*2,'anchor':['A thermometer.']*2,'image':None}
                def infos(self,scores):return [{'eval_task_id':'sciworld_120','task_score':s,'won':s>=100,'is_action_valid':True,'category':'measure'} for s in scores]
                def reset(self,**kwargs):return self.obs(),self.infos([0,0])
                def step(self,actions):return self.obs(),np.asarray([.4,1.]),np.asarray([True,True]),self.infos([40,100])
                def success_evaluator(self,**kwargs):return {'success_rate':np.asarray([False,True])}
            batch=DataProto.from_dict(tensors={'input_ids':torch.zeros(1,1,dtype=torch.long)},
                non_tensors={'raw_prompt':np.asarray([[]],dtype=object),'data_source':np.asarray(['scienceworld/measure'],dtype=object)},
                meta_info={'eos_token_id':1,'pad_token_id':0,'validate':False})
            actor=FakeActor(t.tokenizer)
            output=t.traj_collector.multi_turn_loop(batch,actor,Envs())
            self.assertEqual(sorted(output.non_tensor_batch['scienceworld_score'].tolist()),[40.,100.])
            output=c.prepare_actor_batch(output,{})
            self.assertIn('skill_refinement',output.meta_info)
            group=json.loads((c.root/'step-1.jsonl').read_text())['groups'][0]
            self.assertEqual([tr['success'] for tr in group['trajectories']],[False,True])
            self.assertTrue(group['accepted'])
            generation=t.tokenizer.decode(actor.requests[0].batch['input_ids'][0])
            self.assertIn('ScienceWorld',generation)
            payload=output.meta_info['skill_refinement'];width=payload['responses'].shape[1]
            self.assertEqual(t.tokenizer.decode(payload['input_ids'][0,:-width]),generation)


if __name__=='__main__':unittest.main()
