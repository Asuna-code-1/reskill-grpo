from collections import Counter
from types import SimpleNamespace as S
from unittest.mock import patch
import unittest
import numpy as np
import torch
from verl import DataProto
from agent_system.multi_turn_rollout.utils import adjust_batch

def cfg():
 return S(trainer=S(n_gpus_per_node=4,nnodes=1),algorithm=S(use_kl_in_reward=False),actor_rollout_ref=S(rollout=S(log_prob_micro_batch_size_per_gpu=256),ref=S(log_prob_micro_batch_size_per_gpu=256),actor=S(use_kl_loss=True,ppo_micro_batch_size_per_gpu=64,ppo_mini_batch_size=256)))
def data(n):
 return DataProto.from_dict(tensors={'input_ids':torch.arange(n).reshape(-1,1)},non_tensors={'uid':np.asarray([str(i) for i in range(n)],dtype=object)},meta_info={'skill_refinement':{'accepted':6}})
class Tests(unittest.TestCase):
 def test_real_293_row_failure_is_balanced_and_aligned(self):
  d=data(293);out=adjust_batch(cfg(),d);ids=out.batch['input_ids'].flatten().tolist()
  self.assertEqual(len(out),1024);self.assertEqual(ids[:293],list(range(293)))
  self.assertEqual(set(Counter(ids).values()),{3,4});self.assertEqual(out.non_tensor_batch['uid'].tolist(),list(map(str,ids)))
  self.assertEqual(out.meta_info,d.meta_info)
 def test_native_single_pass_sampling_is_unchanged(self):
  np.random.seed(79);expected=np.random.choice(600,424,replace=False)
  np.random.seed(79);out=adjust_batch(cfg(),data(600))
  self.assertEqual(out.batch['input_ids'][600:].flatten().tolist(),expected.tolist())
 def test_single_row_can_fill_divisor(self):
  out=adjust_batch(cfg(),data(1));self.assertEqual(len(out),1024);self.assertTrue(torch.all(out.batch['input_ids']==0))
 def test_aligned_input_is_returned_untouched(self):
  d=data(1024)
  with patch('numpy.random.choice',side_effect=AssertionError('must not sample')):self.assertIs(adjust_batch(cfg(),d),d)
