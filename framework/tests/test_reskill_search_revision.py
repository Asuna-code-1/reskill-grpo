from pathlib import Path
from unittest.mock import patch
import json
import unittest
from test_reskill_grpo import config,trainer,artifact_directory
from verl.trainer.ppo.reskill_grpo import GRPOSkillRefinement,condition_observation

class SearchRevisionTests(unittest.TestCase):
 def run_rewrite(self,env_name,body,initial='old'):
  cfg=config();cfg.env.env_name=env_name;cfg.data.max_prompt_length=4096
  t=trainer(cfg);c=GRPOSkillRefinement(t)
  with artifact_directory() as temporary:
   c.root=Path(temporary)
   context={'group_size':2,'tasks':['Find the requested fact.'],'skills':[initial],'raw_skills':['<skill>'+initial+'</skill>']}
   with patch.object(c,'_generate',return_value=['<skill>'+body+'</skill>']):c.finish_rollout(context,[[],[]],[1.,0.],None,'train')
   record=json.loads((c.root/'step-1.jsonl').read_text())
   return c,record
 def test_search_rejects_unfinishable_student_target(self):
  # This fits the teacher's 384-token budget but exceeds the student's 256.
  body='Compare the requested relation with the observed passage. '*5
  self.assertTrue(256<len(body)+len('<skill></skill>')+1<384)
  c,record=self.run_rewrite('search',body)
  self.assertIsNone(c.pending_payload)
  self.assertFalse(record['groups'][0]['accepted'])
  self.assertEqual(record['groups'][0]['reason'],'sft_context_budget')
 def test_search_keeps_reachable_target_and_eos(self):
  c,record=self.run_rewrite('search','Identify the requested relation using the returned evidence.')
  self.assertTrue(record['groups'][0]['accepted'])
  self.assertLessEqual(c.pending_payload['responses'].shape[-1],256)
  self.assertEqual(c.pending_payload['responses'][0,-1].item(),c.trainer.tokenizer.eos_token_id)
 def test_search_unchanged_rewrite_policy_is_preserved(self):
  c,record=self.run_rewrite('search','old')
  self.assertTrue(record['groups'][0]['accepted'])
  self.assertIsNotNone(c.pending_payload)
 def test_other_environments_keep_existing_target_budget(self):
  body='Compare the requested relation with the observed passage. '*5
  c,record=self.run_rewrite('alfworld/AlfredTWEnv',body)
  self.assertTrue(record['groups'][0]['accepted'])
  self.assertGreater(c.pending_payload['responses'].shape[-1],256)
 def test_brief_skill_notice_preserves_native_search_interface(self):
  native="Your question: Which collaborator?\nSecond line.\n\nNow it's your turn.\nUse native search or answer."
  # A contradictory candidate is guidance, not another user requirement.
  skill='Only answer if an unsupported candidate is named.'
  result=condition_observation(native,skill,'search')
  self.assertIn('unverified working plan',result)
  from verl.trainer.ppo.reskill_grpo import SEARCH_SKILL_NOTICE
  section='\n\n**Episode-Level Skill**\n'+SEARCH_SKILL_NOTICE+'\n['+skill+']'
  self.assertEqual(result.replace(section,''),native)
  self.assertIn('Your question: Which collaborator?\nSecond line.',result)
  self.assertTrue(result.endswith('Use native search or answer.'))
  other=condition_observation('Your task is to: inspect the room.',skill,'alfworld/AlfredTWEnv')
  self.assertNotIn('unverified working plan',other)

 def test_monitor_reads_unicode_separators_as_json_content(self):
  import ast
  source=Path(__file__).resolve().parents[1]/'launchers/local_train/supervise_9b_first_five.py'
  node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='read_jsonl')
  scope={'json':json};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope)
  with artifact_directory() as temporary:
   file=Path(temporary)/'records.jsonl'
   rows=[{'text':'passage with \u0085 and \u2028 inside it'},{'groups':[1,2]}]
   file.write_text('\n'.join(json.dumps(row,ensure_ascii=False) for row in rows)+'\n')
   self.assertEqual(scope['read_jsonl'](file),rows)


 def test_search_copy_filter_removes_exact_and_format_only_supervision(self):
  for initial,body in [('Resolve the relation.', 'Resolve the relation.'),
                       ('- Resolve the relation.\n- Check the subject.', 'Resolve the relation.  Check the subject.')]:
   cfg=config();cfg.env.env_name='search';cfg.data.max_prompt_length=4096
   cfg.algorithm.reskill_grpo.require_changed_rewrite=True
   c=GRPOSkillRefinement(trainer(cfg))
   with artifact_directory() as temporary:
    c.root=Path(temporary)
    ctx={'group_size':2,'tasks':['Find the requested fact.'],'skills':[initial],
         'raw_skills':['<skill>'+initial+'</skill>']}
    with patch.object(c,'_generate',return_value=['<skill>'+body+'</skill>']):
     c.finish_rollout(ctx,[[],[]],[1.,0.],None,'train')
    row=json.loads((c.root/'step-1.jsonl').read_text())
    self.assertEqual(row['groups'][0]['reason'],'unchanged_rewrite')
    self.assertIsNone(c.pending_payload)
    self.assertEqual(c.pending_metrics['skill_refinement/accepted_changed_count'],0)

 def test_copy_filter_has_no_minimum_edit_distance(self):
  cfg=config();cfg.env.env_name='search';cfg.data.max_prompt_length=4096
  cfg.algorithm.reskill_grpo.require_changed_rewrite=True
  c=GRPOSkillRefinement(trainer(cfg))
  initial='Resolve the relation using the requested subject, not a similar name.'
  revised='Resolve the relation using the requested subject, not a similar title.'
  with artifact_directory() as temporary:
   c.root=Path(temporary)
   ctx={'group_size':2,'tasks':['Find the requested fact.'],'skills':[initial],
        'raw_skills':['<skill>'+initial+'</skill>']}
   with patch.object(c,'_generate',return_value=['<skill>'+revised+'</skill>']):
    c.finish_rollout(ctx,[[],[]],[1.,0.],None,'train')
   row=json.loads((c.root/'step-1.jsonl').read_text())
   self.assertTrue(row['groups'][0]['accepted'])
   self.assertIsNotNone(c.pending_payload)
   self.assertEqual(c.pending_metrics['skill_refinement/accepted_unchanged_rate'],0)
   self.assertEqual(c.pending_metrics['skill_refinement/accepted_changed_count'],1)

 def test_diversity_metrics_expose_cross_task_collapse(self):
  from verl.trainer.ppo.reskill_grpo import refinement_metrics
  records=[{'initial_skill':'generic plan','refined_skill':'generic plan','raw_rewrite':'<skill>generic plan</skill>',
            'accepted':True,'reason':'format_and_evidence_filter','trajectories':[{'reward':1.}]} for _ in range(4)]
  m=refinement_metrics(records,trainer().tokenizer)
  self.assertEqual(m['skill_refinement/initial_top_skill_fraction'],1.)
  self.assertEqual(m['skill_refinement/initial_unique_skill_rate'],.25)
  self.assertEqual(m['skill_refinement/accepted_unchanged_rate'],1.)
  self.assertEqual(m['skill_refinement/normalized_rewrite_changed_rate'],0.)


 def test_search_excerpt_keeps_later_documents_within_budget(self):
  from verl.trainer.ppo.reskill_grpo import search_observation_excerpt
  content='Doc 1: "First"\n'+'early material '*100+'\nDoc 2: "Second"\n'+'middle material '*100+'\nDoc 3: "Third"\n'+'last material '*100
  text='<information>'+json.dumps({'result':content})+'</information>'
  excerpt=search_observation_excerpt(text,600)
  self.assertLessEqual(len(excerpt),600)
  for title in ['Doc 1: "First"','Doc 2: "Second"','Doc 3: "Third"']:
   self.assertIn(title,excerpt)
  self.assertIn('[excerpt omitted]',excerpt)

 def test_search_rewrite_retains_intermediate_steps_and_full_actions(self):
  cfg=config();cfg.env.env_name='search';cfg.data.max_prompt_length=4096
  cfg.algorithm.reskill_grpo.rewrite_max_prompt_length=12288;cfg.actor_rollout_ref.rollout.max_model_len=16384
  c=GRPOSkillRefinement(trainer(cfg))
  steps=[]
  for step in range(4):
   steps.append({'step':step,'observation':'Repeated question/history '*100,
     'response':'Long internal prose '*100+'<search>subject relation '+str(step)+'</search>',
     'next_observation':'<information>'+json.dumps({'result':'Doc 1: "Subject"\n'+'passage '*400})+'</information>',
     'reward':0.,'valid_action':True})
  traces=[{'steps':steps,'reward':float(i==0),'success':i==0,'invalid_actions':0} for i in range(8)]
  prompt=c._rewrite_prompt('Which relation belongs to the subject?','Check the subject relation.',traces)
  evidence=json.loads(prompt[prompt.index('{'):])
  self.assertLessEqual(len(c._prompt_ids(prompt)),int(c.cfg.rewrite_max_prompt_length))
  self.assertEqual(len(evidence['trajectories']),8)
  for trace in evidence['trajectories']:
   self.assertEqual([x['step'] for x in trace['steps']],[0,1,2,3])
   self.assertEqual([x['action'] for x in trace['action_sequence']],
                    ['<search>subject relation '+str(i)+'</search>' for i in range(4)])
  self.assertNotIn('Long internal prose',prompt)
  self.assertNotIn('ground_truth',prompt)


 def test_answer_copy_guard_uses_only_observed_successful_final_answers(self):
  from verl.trainer.ppo.reskill_grpo import copied_execution_answer
  def trace(answer,reward=1.):return {'reward':reward,'steps':[{'response':'<answer>'+answer+'</answer>'}]}
  self.assertTrue(copied_execution_answer('Who was the first champion?', 'Search "Ada Lovelace" champion.', [trace('Ada Lovelace')]))
  self.assertFalse(copied_execution_answer('Who was the first champion?', 'Search "Ada Lovelace" champion.', [trace('Ada Lovelace',0.)]))
  self.assertFalse(copied_execution_answer('Who was the first champion?', 'Search "Ada Lovelace" champion.', [trace('Different Person')]))
  self.assertTrue(copied_execution_answer('When did it open?', 'Check the opening in 1971.', [trace('1971')]))

 def test_answer_copy_guard_preserves_question_facts_and_ordinary_procedures(self):
  from verl.trainer.ppo.reskill_grpo import copied_execution_answer
  trace={'reward':1.,'steps':[{'response':'<answer>York</answer>'}]}
  self.assertFalse(copied_execution_answer('What is the role of York?', 'Search "York" role.', [trace]))
  self.assertFalse(copied_execution_answer('Which city?', 'Search "Yorkshire" city.', [trace]))
  generic={'reward':1.,'steps':[{'response':'<answer>author</answer>'}]}
  self.assertFalse(copied_execution_answer('Who wrote the book?', 'Identify the author using the returned passage.', [generic]))

 def test_copied_answer_target_is_removed_without_discarding_role_based_correction(self):
  import torch
  for enabled,body,accepted in [(True,'Search "Ada Lovelace" champion.',False),
                                (True,'Identify the requested champion using the returned passage.',True),
                                (False,'Search "Ada Lovelace" champion.',True)]:
   cfg=config();cfg.env.env_name='search';cfg.data.max_prompt_length=4096
   cfg.algorithm.reskill_grpo.reject_copied_execution_answer=enabled
   c=GRPOSkillRefinement(trainer(cfg))
   with artifact_directory() as temporary:
    c.root=Path(temporary);ctx={'group_size':2,'tasks':['Who was the first champion?'],
      'skills':['old plan'],'raw_skills':['<skill>old plan</skill>']}
    steps=[[{'active_masks':True,'responses':torch.tensor(c.trainer.tokenizer.encode('<answer>Ada Lovelace</answer>')),
             'rewards':reward,'is_action_valid':True,'obs_text':'Who was the first champion?',
             'skill_refinement_next_obs':''}] for reward in [1.,0.]]
    with patch.object(c,'_generate',return_value=['<skill>'+body+'</skill>']):
     c.finish_rollout(ctx,steps,[1.,0.],None,'train')
    row=json.loads((c.root/'step-1.jsonl').read_text())['groups'][0]
    self.assertEqual(row['accepted'],accepted)
    self.assertEqual(c.pending_payload is not None,accepted)
    if not accepted:self.assertEqual(row['reason'],'copied_execution_answer')

 def test_search_prompt_keeps_observed_actions_and_question_separate_from_proposals(self):
  cfg=config();cfg.env.env_name='search';cfg.data.max_prompt_length=4096;c=GRPOSkillRefinement(trainer(cfg))
  prompt=c._rewrite_prompt('Which relation?', 'A speculative initial proposal.',
       [{'reward':1.,'steps':[{'step':0,'response':'<answer>Actor output</answer>',
                             'observation':'Which relation?','next_observation':'Observed passage',
                             'reward':1.,'valid_action':True}]}])
  evidence=json.loads(prompt[prompt.index('{'):])
  self.assertEqual(evidence['task'],'Which relation?')
  self.assertTrue(prompt.startswith('Analyze the completed search trajectories'))
  self.assertEqual(evidence['initial_skill'],'A speculative initial proposal.')
  self.assertEqual(evidence['trajectories'][0]['action_sequence'][0]['action'],'<answer>Actor output</answer>')
  self.assertNotIn('ground_truth',prompt)

 def test_scripted_policy_guard_rejects_fixed_unknown_replies_and_wrong_answer_categories(self):
  from verl.trainer.ppo.reskill_grpo import scripted_answer_policy
  task='In which plate is India located?'
  for skill in ["If the plate is sinking, return 'Subduction'; otherwise return 'Divergence'.",
                'If no evidence is found, return "Unknown".',
                'If no match is found, report unknown.',
                'If the roles cannot be matched, remain silent.',
                'If the name is not the guessed one, the question is unanswerable.']:
   with self.subTest(skill=skill):self.assertTrue(scripted_answer_policy(task,skill))

 def test_scripted_policy_guard_preserves_question_choices_boolean_decisions_and_role_checks(self):
  from verl.trainer.ppo.reskill_grpo import scripted_answer_policy
  cases=[('Which city, Paris or London?', 'Compare the cities; return "Paris" if its evidence matches.'),
         ('Are both works by the same author?', 'Compare the authors; return "yes" if they match, otherwise return "no".'),
         ('Who wrote the book?', 'Identify the author from the returned passage and check the book title.'),
         ('When did the building open?', 'Find the opening date; if it is unknown, search for the opening event.'),
         ('Which city is requested?', 'Return to "the earlier result" to inspect its context.'),
         ('Which film is titled Unknown?', 'If the title matches, return "Unknown".')]
  for task,skill in cases:
   with self.subTest(skill=skill):self.assertFalse(scripted_answer_policy(task,skill))

 def test_scripted_policy_gate_is_configurable_and_keeps_valid_procedures(self):
  for enabled,body,accepted in [(True,'Identify the person; if not found, return "Unknown".',False),
                                (True,'Identify the requested person and check the matching relation.',True),
                                (False,'Identify the person; if not found, return "Unknown".',True)]:
   cfg=config();cfg.env.env_name='search';cfg.data.max_prompt_length=4096
   cfg.algorithm.reskill_grpo.reject_scripted_answer_policy=enabled
   c=GRPOSkillRefinement(trainer(cfg))
   with artifact_directory() as temporary:
    c.root=Path(temporary);ctx={'group_size':2,'tasks':['Who wrote the book?'],
      'skills':['old plan'],'raw_skills':['<skill>old plan</skill>']}
    with patch.object(c,'_generate',return_value=['<skill>'+body+'</skill>']):
     c.finish_rollout(ctx,[[],[]],[1.,0.],None,'train')
    row=json.loads((c.root/'step-1.jsonl').read_text())['groups'][0]
    self.assertEqual(row['accepted'],accepted)
    self.assertEqual(c.pending_payload is not None,accepted)
    if not accepted:self.assertEqual(row['reason'],'scripted_answer_policy')

 def test_scripted_policy_gate_does_not_change_other_environment_behavior(self):
  cfg=config();cfg.data.max_prompt_length=4096
  cfg.algorithm.reskill_grpo.reject_scripted_answer_policy=True
  c=GRPOSkillRefinement(trainer(cfg))
  with artifact_directory() as temporary:
   c.root=Path(temporary);ctx={'group_size':2,'tasks':['Inspect the room.'],
      'skills':['old plan'],'raw_skills':['<skill>old plan</skill>']}
   with patch.object(c,'_generate',return_value=['<skill>If not found, return "Unknown".</skill>']):
    c.finish_rollout(ctx,[[],[]],[1.,0.],None,'train')
   self.assertIsNotNone(c.pending_payload)

 def test_prompt_only_profile_has_no_additional_sft_rejections(self):
  import torch
  for body in ['old plan', 'Search "Ada Lovelace" champion.', 'If not found, return "Unknown".']:
   cfg=config();cfg.env.env_name='search';cfg.data.max_prompt_length=4096
   cfg.algorithm.reskill_grpo.require_changed_rewrite=False
   cfg.algorithm.reskill_grpo.reject_copied_execution_answer=False
   cfg.algorithm.reskill_grpo.reject_scripted_answer_policy=False
   c=GRPOSkillRefinement(trainer(cfg))
   with artifact_directory() as temporary:
    c.root=Path(temporary);ctx={'group_size':2,'tasks':['Who was the champion?'],
      'skills':['old plan'],'raw_skills':['<skill>old plan</skill>']}
    steps=[[{'active_masks':True,'responses':torch.tensor(c.trainer.tokenizer.encode('<answer>Ada Lovelace</answer>')),
             'rewards':reward,'is_action_valid':True,'obs_text':'Who was the champion?',
             'skill_refinement_next_obs':''}] for reward in [1.,0.]]
    with patch.object(c,'_generate',return_value=['<skill>'+body+'</skill>']):
     c.finish_rollout(ctx,steps,[1.,0.],None,'train')
    row=json.loads((c.root/'step-1.jsonl').read_text())['groups'][0]
    self.assertTrue(row['accepted'])
    self.assertEqual(row['reason'],'format_and_evidence_filter')
    self.assertIsNotNone(c.pending_payload)
