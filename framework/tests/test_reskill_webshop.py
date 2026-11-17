"""WebShop ReSkill integration checks without Ray clusters or model loading."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json,os,unittest
import numpy as np
import torch
from verl import DataProto
from test_reskill_grpo import config,trainer,FakeActor,FakeEnvs,artifact_directory
from verl.trainer.ppo.reskill_grpo import GRPOSkillRefinement,condition_observation,skill_prompt,canonical_skill_content
from agent_system.environments.env_manager import WebshopEnvironmentManager,make_envs
from agent_system.environments.env_package.webshop.projection import webshop_projection
from agent_system.environments.env_package.webshop.envs import WebshopWorker,WebshopMultiProcessEnv

class WebshopSkillTests(unittest.TestCase):
    def cfg(self):
        cfg=config();cfg.env.env_name='Webshop';cfg.env.disable_thinking=True
        return cfg

    def test_webshop_controller_and_quality_guard(self):
        t=trainer(self.cfg());c=GRPOSkillRefinement(t);self.assertTrue(c.is_webshop)
        t.config.algorithm.reskill_grpo.rewrite_quality.enable=True
        with self.assertRaisesRegex(ValueError,'not implemented'):GRPOSkillRefinement(t)

    def test_rewrite_keeps_option_actions_when_page_excerpts_drop_middle_steps(self):
        c=GRPOSkillRefinement(trainer(self.cfg()))
        steps=[]
        for i,action in enumerate(('search[tongue cleaner]','click[item]','click[yellow]','click[buy now]')):
            steps.append({'step':i,'observation':'visible page','response':f'<action>{action}</action>',
                          'next_observation':('Purchased [SEP] options [SEP] {"color":"yellow"} [SEP] Target SECRET' if i==3 else 'visible page'),
                          'reward':10.0 if i==3 else 0.0,'valid_action':True})
        def budget(prompt):
            n=len(json.loads(prompt)['trajectories'][0]['steps'])
            return [0]*(int(c.cfg.rewrite_max_prompt_length)+1 if n>2 else 1)
        with patch.object(c,'_prompt_ids',side_effect=budget):
            payload=json.loads(c._rewrite_prompt('buy yellow cleaner','check color',[{'reward':10.0,'invalid_actions':0,'steps':steps}]))
        trace=payload['trajectories'][0]
        self.assertEqual([s['step'] for s in trace['steps']],[0,3])
        self.assertEqual([s['action'] for s in trace['action_sequence']],
                         ['search[tongue cleaner]','click[item]','click[yellow]','click[buy now]'])
        self.assertIn('yellow',trace['purchase_feedback'][0])
        self.assertNotIn('SECRET',trace['purchase_feedback'][0])
        self.assertTrue(trace['excerpts_truncated'])

    def test_action_only_prompt_and_projection_keep_legacy_default(self):
        cfg=self.cfg()
        class Raw:
            def reset(self):return ['WebShop [SEP] Instruction: [SEP] buy a mug [SEP] Search'],[{'available_actions':{'has_search_bar':True,'clickables':[]},'webshop_goal_id':500}]
        manager=WebshopEnvironmentManager(Raw(),webshop_projection,cfg);obs,info=manager.reset(None)
        text=obs['text'][0];self.assertNotIn('<think>',text);self.assertIn('Output only <action>',text)
        conditioned=condition_observation(text,'Search for the mug and check its options.')
        self.assertLess(conditioned.index('Episode-Level Skill'),conditioned.index('Your current observation'))
        self.assertEqual(manager.projection_f(['<action>search[mug]</action>'])[1],[1])
        self.assertEqual(webshop_projection(['<action>search[mug]</action>'])[1],[0])

    def test_noop_sft_filter_preserves_grpo_batch_and_accepts_content_changes(self):
        original='Search mug.\nIf empty, retry.'
        cases=[(original,False),('1. Search mug.\n2. If empty, retry.',False),
               ('Search mug.   If empty, retry.',False),
               ('Search mug.\nIf empty, revise keywords.',True)]
        for rewritten,accepted in cases:
            with self.subTest(rewritten=rewritten),artifact_directory() as tmp:
                t=trainer(self.cfg());t.config.algorithm.reskill_grpo.require_changed_rewrite=True
                c=GRPOSkillRefinement(t);c.root=Path(tmp)
                context={'tasks':['buy a mug'],'skills':[original],
                         'raw_skills':[f'<skill>{original}</skill>'],'group_size':2}
                episodes=[[{'active_masks':True,'anchor_obs':'Search',
                            'responses':t.tokenizer.encode('<action>search[mug]</action>'),
                            'skill_refinement_next_obs':'No results','rewards':reward}]
                          for reward in [10.,0.]]
                with patch.object(c,'_generate',return_value=[f'<skill>{rewritten}</skill>']):
                    c.finish_rollout(context,episodes,[10.,0.],None,'train')
                saved=json.loads((c.root/'step-1.jsonl').read_text())
                group=saved['groups'][0]
                self.assertEqual(group['accepted'],accepted)
                self.assertEqual([v['reward'] for v in group['trajectories']],[10.,0.])
                self.assertEqual(saved['metrics']['skill_refinement/rejected_unchanged_rewrite'],int(not accepted))
                batch=DataProto.from_dict(tensors={'advantages':torch.ones(2,2),
                                                 'response_mask':torch.ones(2,2),
                                                 'attention_mask':torch.ones(2,2)})
                before=batch.batch['advantages'].clone()
                output=c.prepare_actor_batch(batch,{})
                self.assertEqual(len(output),2)
                self.assertTrue(torch.equal(output.batch['advantages'],before))
                self.assertEqual('skill_refinement' in output.meta_info,accepted)
        self.assertNotEqual(canonical_skill_content('size 7'),canonical_skill_content('size 8'))

    def test_only_full_purchase_is_a_success(self):
        worker=WebshopWorker.__new__(WebshopWorker)
        for score,expected in [(.5,0.),(1.,10.)]:
            worker.env=SimpleNamespace(step=lambda action:('obs',score,True,{}),get_available_actions=lambda:{})
            _,reward,_,info=worker.step('click[buy now]')
            self.assertEqual(reward,expected);self.assertEqual(info['won'],score==1.);self.assertEqual(info['task_score'],score)

    def test_shared_catalog_seed_does_not_mutate_worker_arguments(self):
        import sys
        from types import ModuleType
        module=ModuleType('web_agent_site.envs');module.WebAgentTextEnv=object
        options={'goal_catalog_seed':0,'observation_mode':'text','num_products':1000}
        engine=ModuleType('web_agent_site.engine.engine');engine.generate_product_prices=lambda products:{}
        goals=ModuleType('web_agent_site.engine.goal');goals.get_goals=lambda *args:[{'weight':1.}]
        native=SimpleNamespace(unwrapped=SimpleNamespace(server=SimpleNamespace(
            all_products=[{}],search_engine=SimpleNamespace(num_docs=1))))
        with patch.dict(sys.modules,{'web_agent_site.envs':module,'web_agent_site.engine.engine':engine,'web_agent_site.engine.goal':goals}),patch('gym.make',return_value=native) as make:
            WebshopWorker(0,options);WebshopWorker(1000,options)
        self.assertEqual([c.kwargs['seed'] for c in make.call_args_list],[0,0])
        self.assertTrue(all('goal_catalog_seed' not in c.kwargs for c in make.call_args_list))
        self.assertEqual(options['goal_catalog_seed'],0)
        self.assertNotIn('seed',options)

    def test_small_catalog_selects_matching_native_index_for_train_and_eval(self):
        for small,expected in [(True,1000),(False,None)]:
            with self.subTest(use_small=small):
                cfg=self.cfg();cfg.env.webshop.use_small=small;cfg.data.val_batch_size=2
                with patch('agent_system.environments.env_package.webshop.build_webshop_envs',return_value=SimpleNamespace()) as build,patch('time.sleep'):
                    make_envs(cfg)
                self.assertEqual(build.call_count,2)
                for call in build.call_args_list:
                    self.assertEqual(call.kwargs['env_kwargs']['num_products'],expected)
                    self.assertEqual('1000.json' in call.kwargs['env_kwargs']['file_path'],small)

    def test_small_catalog_rejects_mismatched_search_index(self):
        import sys
        from types import ModuleType
        module=ModuleType('web_agent_site.envs');module.WebAgentTextEnv=object
        native=SimpleNamespace(unwrapped=SimpleNamespace(server=SimpleNamespace(
            all_products=[{},{}],search_engine=SimpleNamespace(num_docs=1000))))
        with patch.dict(sys.modules,{'web_agent_site.envs':module}),patch('gym.make',return_value=native):
            with self.assertRaisesRegex(ValueError,'catalog/search index mismatch'):
                WebshopWorker(0,{'observation_mode':'text','num_products':None})

    def test_worker_reset_preserves_goal_identity(self):
        worker=WebshopWorker.__new__(WebshopWorker);worker.env=SimpleNamespace(reset=lambda session:('obs',{}),get_available_actions=lambda:{})
        _,info=worker.reset(512);self.assertEqual(info['webshop_goal_id'],512);self.assertFalse(info['won'])

    def test_cpu_worker_runtime_is_explicit_and_does_not_start_ray(self):
        captured={}
        fake_worker=SimpleNamespace(get_goals=SimpleNamespace(remote=lambda:list(range(700))))
        worker_class=SimpleNamespace(remote=lambda *a:fake_worker)
        def remote(**kwargs):captured.update(kwargs);return lambda cls:worker_class
        executable=os.sys.executable
        with patch('ray.is_initialized',return_value=True),patch('ray.remote',side_effect=remote),patch('ray.get',side_effect=lambda x:x),patch.dict(os.environ,{'WEBSHOP_WORKER_PYTHON':executable}):
            env=WebshopMultiProcessEnv(0,1,2,{'num_cpus':.1},is_train=True)
        self.assertEqual(captured['runtime_env']['py_executable'],executable)
        self.assertEqual(captured['runtime_env']['env_vars']['CUDA_VISIBLE_DEVICES'],'')
        self.assertEqual(min(env.goal_idxs),500)
        env.close=lambda:None

    def test_rollout_checks_group_goal_and_saves_validation_identity(self):
        from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
        t=trainer(self.cfg());t.traj_collector=TrajectoryCollector(t.config,t.tokenizer);controller=GRPOSkillRefinement(t)
        class Envs(FakeEnvs):
            def reset(self,**kwargs):
                obs,infos=super().reset(**kwargs)
                return obs,[{**i,'webshop_goal_id':500} for i in infos]
        def batch(count,validate):return DataProto.from_dict(tensors={'input_ids':torch.zeros(count,1,dtype=torch.long)},non_tensors={'raw_prompt':np.asarray([[]]*count,dtype=object),'data_source':np.asarray(['text']*count,dtype=object)},meta_info={'validate':validate,'eos_token_id':1,'pad_token_id':0})
        with artifact_directory() as tmp:
            controller.root=Path(tmp)/'skill_refinement';actor=FakeActor(t.tokenizer)
            output=t.traj_collector.multi_turn_loop(batch(1,False),actor,Envs())
            output=controller.prepare_actor_batch(output,{})
            self.assertIn('skill_refinement',output.meta_info)
            generation=t.tokenizer.decode(actor.requests[0].batch['input_ids'][0])
            expected=skill_prompt('put the mug on the table','Webshop')
            self.assertIn(expected,generation)
            self.assertNotEqual(expected,skill_prompt('put the mug on the table'))
            payload=output.meta_info['skill_refinement']
            width=payload['responses'].shape[1]
            supervised=t.tokenizer.decode(payload['input_ids'][0,:-width])
            self.assertEqual(supervised,generation)
            self.assertNotIn('completed trajectories',supervised)
            saved=json.loads((controller.root/'step-1.jsonl').read_text().splitlines()[-1])
            feedback=saved['groups'][0]['trajectories'][0]['steps'][0]['next_observation']
            self.assertEqual(feedback,'room')  # Native page, not the formatted policy prompt.
            rewrite=saved['groups'][0]['rewrite_prompt']
            rewrite_data=json.loads(rewrite[rewrite.index('{'):])
            self.assertEqual(rewrite_data['trajectories'][0]['steps'][0]['next_observation'],'room')
            self.assertEqual(list(rewrite_data)[-1],'rewrite_instruction')
            self.assertEqual(list(rewrite_data)[-2],'task')
            self.assertEqual(rewrite_data['task'],'put the mug on the table')
            t.traj_collector.multi_turn_loop(batch(1,True),actor,Envs(1),is_train=False)
            row=json.loads((Path(tmp)/'validation_skills/step-1.jsonl').read_text().splitlines()[0]);self.assertEqual(row['task_id'],500)
            class Bad(Envs):
                def reset(self,**kwargs):
                    obs,infos=super().reset(**kwargs);infos[1]['webshop_goal_id']=501;return obs,infos
            with self.assertRaisesRegex(ValueError,'different goal IDs'):t.traj_collector.multi_turn_loop(batch(1,False),actor,Bad())

if __name__=='__main__':unittest.main()
