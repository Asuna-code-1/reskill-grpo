"""CPU regression for ScienceWorld PPO weighting; no simulator or GPU allocation."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import torch
from test_reskill_grpo import config, sft_payload, Tokenizer
from verl import DataProto
from verl.workers.actor.dp_actor import DataParallelPPOActor

class ScienceWorldUpdateWeightTests(unittest.TestCase):
    def gradient(self,lengths,advantages,partitions,reduction,configured_size=None,skill=False,normalize=True):
        cfg=config().actor_rollout_ref.actor
        cfg.use_kl_loss=False;cfg.entropy_coeff=0.;cfg.ppo_epochs=1
        cfg.use_dynamic_bsz=True;cfg.loss_agg_mode=reduction
        cfg.ppo_mini_batch_size=configured_size or len(lengths)
        cfg.ppo_micro_batch_size_per_gpu=1;cfg.normalize_partial_minibatches=normalize
        model=torch.nn.Linear(1,1,bias=False);model.weight.data.zero_()
        actor=DataParallelPPOActor(cfg,model,torch.optim.SGD(model.parameters(),lr=0.))
        captured=[]
        def forward(micro_batch,temperature,calculate_entropy):
            return None,model.weight.flatten()[0].expand(micro_batch['responses'].shape)
        def step():
            captured.append(model.weight.grad.item());return model.weight.grad.norm()
        actor._forward_micro_batch=forward;actor._optimizer_step=step
        n=len(lengths);width=max(lengths)
        mask=torch.arange(width)[None,:]<torch.tensor(lengths)[:,None]
        attention=torch.cat((torch.ones((n,2),dtype=torch.bool),mask),dim=1)
        data=DataProto.from_dict(tensors={
            'responses':torch.ones((n,width),dtype=torch.long),
            'input_ids':torch.ones((n,width+2),dtype=torch.long),
            'attention_mask':attention.long(),
            'position_ids':torch.arange(width+2).expand(n,-1),
            'old_log_probs':torch.zeros((n,width)),
            'advantages':torch.tensor(advantages)[:,None].expand(-1,width)},
            meta_info={'temperature':1.})
        if skill:
            payload=sft_payload(Tokenizer(),[('task','plan')],1024,128)
            payload.update(loss_coef=.1,micro_batch_size=1);data.meta_info['skill_refinement']=payload
        def split(batch,**kwargs):return [batch[indices] for indices in partitions],partitions
        with patch('verl.workers.actor.dp_actor.get_torch_device',return_value=SimpleNamespace(current_device=lambda:'cpu')), \
             patch('verl.utils.debug.performance._get_current_mem_info',return_value=(0,0,0,0)), \
             patch('verl.workers.actor.dp_actor.rearrange_micro_batches',side_effect=split):
            actor.update_policy(data)
        self.assertEqual(len(captured),1);return captured[0]

    def test_old_token_mean_depends_on_dynamic_partition(self):
        one=self.gradient([1,3,1,3],[1.,3.,2.,4.],[[0],[1],[2],[3]],'token-mean')
        packed=self.gradient([1,3,1,3],[1.,3.,2.,4.],[[0,1],[2,3]],'token-mean')
        self.assertAlmostEqual(one,-2.5,places=5);self.assertAlmostEqual(packed,-3.,places=5)

    def test_turn_mean_matches_fixed_size_one_under_different_partitions(self):
        for parts in ([[0],[1],[2],[3]],[[0,1],[2,3]],[[0,2],[1,3]]):
            with self.subTest(parts=parts):
                self.assertAlmostEqual(self.gradient([1,3,1,3],[1.,3.,2.,4.],parts,'seq-mean-token-mean'),-2.5,places=5)

    def test_partial_minibatch_retains_grpo_and_skill_relative_weight(self):
        value=self.gradient([1,3],[2.,4.],[[0],[1]],'seq-mean-token-mean',configured_size=4,skill=True)
        self.assertAlmostEqual(value,-3.1,places=5)

    def test_disabled_partial_correction_preserves_previous_training(self):
        value=self.gradient([1,3],[2.,4.],[[0],[1]],'token-mean',configured_size=4,skill=True,normalize=False)
        self.assertAlmostEqual(value,-1.6,places=5)

if __name__=='__main__':unittest.main()
