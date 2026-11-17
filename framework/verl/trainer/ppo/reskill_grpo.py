"""ReSkill-GRPO using this project's native veRL/Ray/FSDP training path.

Ported from the local SEED ReSkill implementation; no SEED runtime dependency.

One policy generates a skill, executes a group, and rewrites that skill. Only
task -> rewritten skill is supervised. This module never changes KL settings.
"""
import json
import os
import math
from pathlib import Path
import re
from difflib import SequenceMatcher
import time

import torch


SEARCH_SKILL_NOTICE = (
    'Use this unverified working plan as procedural guidance. '
    'Follow the original question and native action instructions.'
)


def condition_observation(observation, skill, env_name=None):
    """Place an episode skill after the task, preserving the action instructions."""
    text = str(observation).strip()
    section = ('**Episode-Level Skill**\nRefer to this episode-level skill when deciding '
               'what action to take in the current episode:\n[' + skill.strip() + ']')
    if str(env_name).lower() == 'search':
        section = '**Episode-Level Skill**\n' + SEARCH_SKILL_NOTICE + '\n[' + skill.strip() + ']'
    if 'Your question:' in text:
        for boundary in ('\n\nPrior to this step,', "\n\nNow it's your turn"):
            if boundary in text:
                before, after = text.split(boundary, 1)
                return before + '\n\n' + section + boundary + after
    # ScienceWorld's task can span several lines. Keep it intact and place the
    # skill before history, preserving the native final one-action instruction.
    marker = '\n\nRecent interaction history:'
    if marker in text and '\n\nYour next action:' in text:
        before, after = text.split(marker, 1)
        return before + '\n\n' + section + marker + after
    for pattern in (r'^.*\bYour task is to:\s*.*(?:\n|$)',
                    r'^.*\bYour current task is:\s*.*(?:\n|$)',
                    r'^.*\bYour task is:\s*.*(?:\n|$)',
                    r'^.*\bYour question:\s*.*(?:\n|$)',
                    r'^.*\bYour goal is(?: to)?\b[:\s].*(?:\n|$)'):
        match = re.search(pattern, text, flags=re.MULTILINE)
        if match:
            return '\n\n'.join(part for part in
                                (text[:match.end()].rstrip(), section, text[match.end():].lstrip()) if part)
    for anchor in ("Now it's your turn to", "Now it's your turn"):
        index = text.find(anchor)
        if index >= 0:
            return '\n\n'.join(part for part in (text[:index].rstrip(), section, text[index:].lstrip()) if part)
    return text + '\n\n' + section if text else section


def skill_prompt(task, env_name=None):
    if str(env_name).lower() == 'search':
        return (
            'Before solving the question, write a concise, task-specific procedural skill. '
            'The agent can search a fixed document corpus and read returned passages. '
            'Describe useful searches, pitfalls, and checks for this question; do not execute '
            'searches or give the answer. Use entities and constraints stated in the question. '
            'Keep unknown details conditional rather than guessing their values. Keep within 90 words. '
            'Do not output analysis, reasoning, or thinking tags. Output only your skill enclosed '
            'in <skill>...</skill>, with no text outside these tags.\n'
            'Task:\n' + task
        )
    if str(env_name).lower() == 'scienceworld':
        return (
            'Before solving the ScienceWorld task, write a concise, task-specific procedural skill. '
            'Draft a provisional procedure for the whole task using only the request below. '
            'Environment: a text-only interactive simulation; native text commands produce environment observations. '
            'Focus on decisions specific to this request: what conditions the task requires, what could be confused, '
            'and what observable evidence would justify proceeding or reconsidering. '
            'Keep uncertain environment-dependent details conditional. Do not assume that any room, object, '
            'state, or result has already been observed. '
            'Use a few short prose sentences describing a plan, pitfalls, and checks; do not replace the procedure '
            'with a universal ScienceWorld checklist, a single next action, executable commands, or a trajectory replay. '
            'Keep within 90 words, state each constraint once, and do not repeat the full request. '
            'Do not invent observations, object names, locations, results, actions, or task requirements. '
            'Do not output analysis, reasoning, or thinking tags. '
            'Output only your skill enclosed in <skill>...</skill>, with no text outside these tags. Close the tag.\n'
            'Task:\n' + task
        )
    if str(env_name).lower() == 'webshop':
        return (
            'Before solving the task, write a concise, task-specific procedural skill. '
            'Draft a provisional procedure for the whole task using only the request below. '
            'Environment: a text-only shopping interface, with search queries and clicks on currently visible '
            'product IDs, option labels, or navigation/purchase controls. There are no image-inspection, '
            'scrolling, or separate filter actions. '
            'Focus on decisions specific to this request: what would distinguish a matching candidate from a near miss, '
            'what is easy to confuse, and what visible evidence would justify proceeding or reconsidering. '
            'Keep uncertain environment-dependent details conditional. Do not assume that any page, product, '
            'option, or control has already been observed. '
            'Use a few short prose sentences describing a plan, pitfalls, and checks; do not replace the procedure '
            'with a universal shopping checklist, a single search query, executable commands, or a trajectory replay. '
            'Keep within 90 words, state each constraint once, and do not repeat the full request. '
            'Do not invent observations, product IDs, controls, or task requirements. '
            'Do not output analysis, reasoning, or thinking tags. '
            'Output only your skill enclosed in <skill>...</skill>, with no text outside these tags. Keep it concise and close the tag.\n'
            'Task:\n' + task
        )
    return (
        'Before solving the task, write a concise, task-specific procedural skill. '
        'Describe a plan, pitfalls, and checks; do not execute actions or invent observations. '
        'Do not output analysis, reasoning, or thinking tags. '
        'Output only your skill enclosed in <skill>...</skill>, with no text outside these tags.\n'
        'Task:\n' + task
    )


def parse_skill(text, max_chars):
    # Validate the wrapper separately from literal UI labels/comparisons in the
    # procedure. WebShop's "Next >" is ordinary content, not a markup tag.
    match = re.fullmatch(r'\s*<skill>\s*(.*?)\s*</skill>\s*', text, re.DOTALL)
    if match is None or not 0 < len(match[1].strip()) <= max_chars:
        raise ValueError('Expected one complete, nonempty <skill> block within the skill budget')
    skill = match[1].strip()
    if re.search(r'</?[A-Za-z][^>]*>', skill):
        raise ValueError('Nested markup is not allowed inside a skill')
    label = re.sub(r'[\W_]+', ' ', skill.casefold()).strip()
    if not label or label in {
        'skill', 'your skill', 'revised skill', 'rewritten skill', 'procedural skill',
        'your revised skill', 'your rewritten skill', 'insert skill here',
    }:
        raise ValueError('Placeholder text is not a task-specific skill')
    return skill


def canonical_skill_content(skill):
    """Ignore whitespace/list markers; preserve wording, values and rule order."""
    text = re.sub(r'(?m)^[ \t]*(?:[-*+]|\d+[.)])[ \t]+', '', str(skill))
    return ' '.join(text.split())


def search_observation_excerpt(text, max_chars):
    """Keep document coverage within a fixed excerpt budget, without answer labels.

    Native Search observations may wrap their result string in JSON. Budget the
    actual passages rather than escaped JSON, and share space across documents
    so a long first hit cannot hide every later hit. Mark omitted text explicitly.
    """
    text = str(text)
    match = re.fullmatch(r'\s*<information>(.*)</information>\s*', text, re.DOTALL)
    if match:
        try:
            decoded = json.loads(match[1])
        except (ValueError, TypeError):
            decoded = None
        if isinstance(decoded, dict) and isinstance(decoded.get('result'), str):
            text = decoded['result']
    if len(text) <= max_chars:
        return text
    documents = re.split(r'(?m)(?=^Doc \d+:)', text)
    documents = [part.strip() for part in documents if part.strip()]
    if not documents:
        return text[:max_chars]
    marker = ' [excerpt omitted] '
    available = max(0, max_chars - (len(documents) - 1))
    base, extra = divmod(available, len(documents))
    excerpts = []
    for i, document in enumerate(documents):
        budget = base + int(i < extra)
        if len(document) <= budget:
            excerpts.append(document)
        elif budget <= len(marker):
            excerpts.append(document[:budget])
        else:
            # Preserve the hit's heading/start and a tail segment; selection is
            # independent of reward, generated answers and hidden labels.
            content = budget - len(marker)
            head = (content * 2 + 2) // 3
            tail = content - head
            excerpts.append(document[:head] + marker + (document[-tail:] if tail else ''))
    return '\n'.join(excerpts)


def sft_payload(tokenizer, pairs, max_prompt_tokens, max_response_tokens, template_kwargs=None, env_name=None):
    """Left-pad prompts, right-pad labels; train only labels, including EOS.

    Retokenize the accepted rewrite under the ORIGINAL generation prompt. Never
    reuse the rewrite prompt or its continuation token IDs as the SFT input.
    """
    rows = []
    for task, skill in pairs:
        prompt = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': skill_prompt(task, env_name)}],
            tokenize=True, return_dict=False, add_generation_prompt=True, **(template_kwargs or {}),
        )
        response = tokenizer.encode(f'<skill>{skill}</skill>', add_special_tokens=False)
        if tokenizer.eos_token_id is None:
            raise ValueError('Skill SFT requires an EOS token')
        response.append(tokenizer.eos_token_id)
        if len(prompt) <= max_prompt_tokens and len(response) <= max_response_tokens:
            rows.append((prompt, response))
    if not rows:
        return None
    pwidth = max(len(p) for p, _ in rows)
    rwidth = max(len(r) for _, r in rows)
    ids = torch.full((len(rows), pwidth + rwidth), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, (prompt, response) in enumerate(rows):
        ids[i, pwidth-len(prompt):pwidth] = torch.tensor(prompt)
        ids[i, pwidth:pwidth+len(response)] = torch.tensor(response)
        mask[i, pwidth-len(prompt):pwidth+len(response)] = 1
    return {
        'input_ids': ids, 'responses': ids[:, pwidth:].clone(),
        'attention_mask': mask, 'position_ids': (mask.cumsum(-1) - 1).clamp_min(0),
    }


def sft_shard_indices(count, rank, world_size):
    """Every FSDP rank must run the same number of forwards/backwards.

    Duplicate rows have zero weight, so uneven/small batches do not hang ranks
    or bias the global example mean. No process group or ports are created.
    """
    if count < 1 or not 0 <= rank < world_size:
        raise ValueError('Invalid SFT shard')
    slots = math.ceil(count / world_size)
    raw = torch.arange(slots) * world_size + rank
    return raw.clamp_max(count - 1), (raw < count).float()


def trajectory_succeeded(trace):
    """ScienceWorld supplies explicit full-completion labels; legacy rewards are binary."""
    return bool(trace.get('success', trace['reward'] > 0))


def copied_execution_answer(task, skill, traces):
    """Detect conservative literal answer copying without hidden target labels.

    Only complete final answers from successful observed trajectories count.
    Question-supplied values are allowed. To avoid rejecting ordinary procedural
    words, require a quoted literal or a numerical answer used verbatim. This
    does not establish semantic quality or catch every unsupported assumption.
    """
    def normalized(text):
        return ' '.join(re.findall(r'\w+', str(text).casefold()))
    question = ' ' + normalized(task) + ' '
    target = ' ' + normalized(skill) + ' '
    # Lookahead permits adjacent/escaped quote pairs in model query scripts.
    quoted = [' ' + normalized(value) + ' ' for value in
              re.findall(r'(?=["“]([^"”\n]+)["”])', str(skill).replace('\\"', '"'))]
    for trace in traces:
        if not trajectory_succeeded(trace):
            continue
        answers = [value.strip() for step in trace['steps']
                   for value in re.findall(r'<answer>(.*?)</answer>', step['response'], re.DOTALL)]
        if not answers:
            continue
        answer = normalized(answers[-1])
        literal = ' ' + answer + ' '
        if len(answer) < 4 or literal in question:
            continue
        numerical = bool(re.fullmatch(r'[0-9 ]+', answer))
        if any(literal in value for value in quoted) or (numerical and literal in target):
            return True
    return False


def scripted_answer_policy(task, skill):
    """Conservatively flag fixed non-question replies, not procedural checks.

    No labels, semantic judge, or quality replay are used. Question-given
    literals and generic Boolean/role labels are allowed. Returning to a page
    or checking an unknown field is not an answer/refusal directive.
    """
    def normalized(text):
        return ' '.join(re.findall(r'\w+', str(text).casefold()))
    question = ' ' + normalized(task) + ' '
    generic = {'yes', 'no', 'true', 'false', 'answer', 'name', 'date', 'year', 'value',
               'the answer', 'the name', 'the date', 'the year', 'the value'}
    for match in re.finditer(
            r'\b(?:return|answer|respond|output|report)(?:\s+(?:with|as|only|just))*\s*["“‘\x27]([^"”’\x27\n]{1,120})["”’\x27]',
            str(skill), re.IGNORECASE):
        literal = normalized(match[1])
        if literal and literal not in generic and ' ' + literal + ' ' not in question:
            return True
    # These exact reply/refusal forms are narrower than an arbitrary mention
    # of "unknown", "not found", or an ordinary conditional verification step.
    pattern = (
        r'\b(?:return|answer|respond|output|report)(?:\s+(?:with|as|that))*\s*["“‘\x27]*'
        r'(?P<reply>unknown|i\s+(?:do\s+not|don.t)\s+know|not\s+found|unanswerable|n/a)\b'
        r'|(?P<refusal>\b(?:remain|stay)\s+silent\b'
        r'|\b(?:question|task)\s+is\s+unanswerable\b)')
    for match in re.finditer(pattern, str(skill), re.IGNORECASE):
        value = normalized(match['reply'] or match['refusal'])
        if ' ' + value + ' ' not in question:
            return True
    return False



def refinement_metrics(records, tokenizer):
    """Descriptive metrics from existing samples; no extra evaluation rollouts.

    Success refers to executions under the INITIAL skill. Edit distance and
    acceptance are not evidence that the rewritten skill improves task reward.
    """
    def mean(values):
        return sum(values) / max(len(values), 1)
    rewrites = [r for r in records if 'raw_rewrite' in r]
    valid = [r for r in rewrites if 'refined_skill' in r]
    accepted = [r for r in records if r['accepted']]
    successes = [[trajectory_succeeded(t) for t in r['trajectories']] for r in records]
    initial_tokens = [tokenizer.encode(r['initial_skill'], add_special_tokens=False)
                      for r in records if r['initial_skill']]
    refined_tokens = [tokenizer.encode(r['refined_skill'], add_special_tokens=False) for r in valid]
    metrics = {
        'groups': len(records), 'accepted': len(accepted),
        'invalid_initial': sum(not r['initial_skill'] for r in records),
        'initial_valid_rate': mean([bool(r['initial_skill']) for r in records]),
        'rewrite_attempt_rate': len(rewrites) / max(len(records), 1),
        'rewrite_valid_rate': len(valid) / max(len(rewrites), 1),
        'rewrite_execution_answer_copy_rate': mean([r.get('copied_execution_answer', False) for r in valid]),
        'rewrite_scripted_answer_policy_rate': mean([r.get('scripted_answer_policy', False) for r in valid]),
        'acceptance_rate': len(accepted) / max(len(records), 1),
        'initial_skill_tokens_mean': mean([len(ids) for ids in initial_tokens]),
        'refined_skill_tokens_mean': mean([len(ids) for ids in refined_tokens]),
        'task_success_rate': mean([s for group in successes for s in group]),
        'group_any_success_rate': mean([any(group) for group in successes]),
        'group_all_success_rate': mean([bool(group) and all(group) for group in successes]),
        'group_mixed_outcome_rate': mean([any(group) and not all(group) for group in successes]),
        'rewrite_changed_rate': mean([r['initial_skill'] != r['refined_skill'] for r in valid]),
        'rewrite_edit_ratio_mean': mean([
            1 - SequenceMatcher(None, r['initial_skill'], r['refined_skill'], autojunk=False).ratio()
            for r in valid]),
        'accepted_unique_skill_rate': len({r['refined_skill'] for r in accepted}) / max(len(accepted), 1),
        'initial_unique_skill_rate': len({r['initial_skill'] for r in records}) / max(len(records), 1),
        'initial_top_skill_fraction': max((sum(other['initial_skill'] == r['initial_skill']
                                               for other in records) for r in records), default=0) / max(len(records), 1),
        'normalized_rewrite_changed_rate': mean([
            canonical_skill_content(r['initial_skill']) != canonical_skill_content(r['refined_skill'])
            for r in valid]),
        'accepted_unchanged_rate': mean([
            canonical_skill_content(r['initial_skill']) == canonical_skill_content(r['refined_skill'])
            for r in accepted]),
        'accepted_changed_count': sum(
            canonical_skill_content(r['initial_skill']) != canonical_skill_content(r['refined_skill'])
            for r in accepted),
    }
    for reason in ('invalid_rewrite', 'no_successful_evidence', 'rewrite_context_budget', 'sft_context_budget',
                   'unchanged_rewrite', 'copied_execution_answer', 'scripted_answer_policy'):
        metrics['rejected_' + reason] = sum(r['reason'] == reason for r in records)
    return {'skill_refinement/' + key: value for key, value in metrics.items()}


def backward_refinement_sft(actor, payload):
    """Accumulate weighted SFT gradients; do not zero gradients or step Adam.

    FSDP averages gradients across ranks; world_size / N gives the exact global
    mean. SFT uses temperature 1 regardless of the rollout sampling temperature.
    """
    if actor.ulysses_sequence_parallel_size != 1:
        raise ValueError('Skill refinement currently requires actor SP=1')
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    world = torch.distributed.get_world_size() if distributed else 1
    count = len(payload['responses'])
    indices, valid = sft_shard_indices(count, rank, world)
    device = next(actor.actor_module.parameters()).device
    tensors = {key: torch.as_tensor(payload[key]).index_select(0, indices).to(device)
               for key in ('responses', 'input_ids', 'attention_mask', 'position_ids')}
    valid = valid.to(device)
    coef = float(payload['loss_coef'])
    micro = int(payload['micro_batch_size'])
    if not math.isfinite(coef) or coef < 0 or micro < 1:
        raise ValueError('Invalid skill refinement loss configuration')
    loss_sum = 0.0
    for start in range(0, len(indices), micro):
        batch = {key: value[start:start+micro] for key, value in tensors.items()}
        _, log_probs = actor._forward_micro_batch(batch, temperature=1.0, calculate_entropy=False)
        response_mask = batch['attention_mask'][:, -batch['responses'].shape[1]:].to(log_probs.dtype)
        per_example = -(log_probs * response_mask).sum(-1) / response_mask.sum(-1).clamp_min(1)
        weighted_sum = (per_example * valid[start:start+micro]).sum()
        loss = weighted_sum * (coef * world / count)
        from verl.utils.numerics import finite_loss_all_ranks
        if not finite_loss_all_ranks(loss):
            if os.environ.get('RESKILL_COORDINATED_FINITE_CHECK') != '1':
                raise FloatingPointError('Nonfinite skill refinement SFT loss')
            actor._nonfinite_forward_loss = True
            if getattr(actor, '_numerics_context', None) is not None:
                actor._numerics_context['nonfinite_auxiliary'] = {
                    'type':'skill_sft','batch':batch,'log_probs':log_probs.detach()}
            return {'actor/skill_refinement_nonfinite_loss':1.0}
        loss.backward()
        loss_sum += float(weighted_sum.detach())
    return {
        'actor/skill_refinement_sft_loss': loss_sum * world / count,
        'actor/skill_refinement_weighted_sft_loss': loss_sum * world / count * coef,
        'actor/skill_refinement_sft_coef': coef,
        'actor/skill_refinement_sft_samples': count,
        'actor/skill_refinement_sft_tokens': int(torch.as_tensor(payload['attention_mask'])[:, -payload['responses'].shape[1]:].sum()),
    }


class GRPOSkillRefinement:
    def __init__(self, trainer):
        self.trainer = trainer
        self.cfg = trainer.config.algorithm.reskill_grpo
        cfg = trainer.config
        if cfg.algorithm.adv_estimator not in ('grpo', 'gigpo'):
            raise ValueError('Skill refinement extends GRPO only')
        if cfg.algorithm.adv_estimator == 'gigpo' and cfg.algorithm.gigpo.step_advantage_w != 0:
            raise ValueError('Use zero step advantage for the matched GRPO path')
        if cfg.algorithm.filter_groups.enable:
            raise ValueError('Disable dynamic group filtering for ReSkill-GRPO')
        if cfg.actor_rollout_ref.actor.strategy not in ('fsdp', 'fsdp2'):
            raise ValueError('ReSkill-GRPO currently supports native FSDP/FSDP2 actors')
        if cfg.actor_rollout_ref.rollout.mode != 'sync' or cfg.actor_rollout_ref.rollout.name != 'vllm':
            raise ValueError('ReSkill-GRPO requires synchronous native vLLM rollout')
        if int(cfg.actor_rollout_ref.rollout.val_kwargs.n) != 1:
            raise ValueError('ReSkill-GRPO validation requires val_kwargs.n=1')
        for key in ('use_sdl_loss', 'use_sdar_loss', 'use_icsd_loss', 'use_pcsd_loss', 'use_ovcsd_loss'):
            if cfg.actor_rollout_ref.actor.get(key, False):
                raise ValueError('ReSkill-GRPO must run without other distillation losses')
        if cfg.actor_rollout_ref.actor.ulysses_sequence_parallel_size != 1:
            raise ValueError('Skill refinement currently requires actor SP=1')
        self.is_webshop = str(cfg.env.env_name).lower() == 'webshop'
        self.is_scienceworld = str(cfg.env.env_name).lower() == 'scienceworld'
        self.is_search = str(cfg.env.env_name).lower() == 'search'
        if not str(cfg.env.env_name).startswith('alfworld/') and not (self.is_webshop or self.is_scienceworld or self.is_search):
            raise ValueError('Skill refinement supports ALFWorld text, WebShop, ScienceWorld, and SearchQA tasks')
        if int(cfg.env.rollout.n) < 2 and not cfg.trainer.get('val_only', False):
            raise ValueError('GRPO needs at least two trajectories per task')
        if float(cfg.actor_rollout_ref.actor.get('skill_gen_loss_coef', 0)) != 0:
            raise ValueError('Disable the separate SEED skill-generation optimizer update')
        if float(cfg.actor_rollout_ref.actor.get('opd_loss_coef', 0)) != 0:
            raise ValueError('Disable OPD for the GRPO + skill SFT method')
        if not math.isfinite(float(self.cfg.sft_coef)) or float(self.cfg.sft_coef) < 0:
            raise ValueError('sft_coef must be finite and nonnegative')
        for key in ('skill_max_new_tokens', 'rewrite_max_new_tokens', 'rewrite_max_prompt_length',
                    'max_skill_chars', 'sft_micro_batch_size', 'trace_chars_per_step'):
            if int(self.cfg[key]) < 1:
                raise ValueError(f'{key} must be positive')
        max_model_len = (cfg.actor_rollout_ref.rollout.get('max_model_len') or
                         int(cfg.data.max_prompt_length) + int(cfg.data.max_response_length))
        if max_model_len and max(
            int(self.cfg.rewrite_max_prompt_length) + int(self.cfg.rewrite_max_new_tokens),
            int(cfg.data.max_prompt_length) + int(self.cfg.skill_max_new_tokens),
        ) > int(max_model_len):
            raise ValueError('Skill prompts and responses exceed rollout.max_model_len')
        self.root = Path(cfg.trainer.default_local_dir).resolve() / 'skill_refinement'
        self.pending_payload = None
        self.pending_quality_payload = None
        self.pending_metrics = {}
        self.quality_cfg = self.cfg.get('rewrite_quality', {})
        if not self.cfg.get('enable_rewrite', True) and (
                float(self.cfg.sft_coef) > 0 or self.quality_cfg.get('enable', False)):
            raise ValueError('Disabling feedback rewriting requires Skill SFT and rewrite quality supervision to be disabled')
        if self.is_webshop and self.quality_cfg.get('enable', False):
            raise ValueError('WebShop paired rewrite-quality replay is not implemented; keep quality supervision disabled')
        if self.is_scienceworld and self.quality_cfg.get('enable', False):
            raise ValueError('ScienceWorld paired rewrite-quality replay is not implemented; keep quality supervision disabled')
        if self.is_search and self.quality_cfg.get('enable', False):
            raise ValueError('SearchQA paired rewrite-quality replay is not implemented; keep quality supervision disabled')
        if self.quality_cfg.get('enable', False):
            for key in ('loss_coef','beta'):
                if not math.isfinite(float(self.quality_cfg[key])) or float(self.quality_cfg[key]) < 0:
                    raise ValueError('Rewrite quality coefficients must be finite and nonnegative')
            if int(self.quality_cfg.interval) < 1 or int(self.quality_cfg.micro_batch_size) < 1:
                raise ValueError('Rewrite quality interval and microbatch must be positive')
            if not 0 <= float(self.quality_cfg.old_success_threshold) <= 1:
                raise ValueError('Invalid old-skill success threshold')
        self.template_kwargs = dict(cfg.data.get('apply_chat_template_kwargs', {}))
        trainer.traj_collector.skill_refinement = self

    def quality_step(self):
        return (self.quality_cfg.get('enable', False)
                and int(self.trainer.global_steps) > 0
                and int(self.trainer.global_steps) % int(self.quality_cfg.interval) == 0)

    def _prompt_ids(self, prompt):
        return self.trainer.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], tokenize=True, return_dict=False, add_generation_prompt=True,
            **self.template_kwargs)

    def _generate(self, prompts, actor, max_tokens, max_prompt_length, greedy=False):
        from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
        if any(len(self._prompt_ids(prompt)) > max_prompt_length for prompt in prompts):
            raise ValueError('Skill prompt exceeds budget; refusing to truncate task or instructions')
        t = self.trainer
        # Use the native tokenizer/postprocessor without changing the collector's
        # action context length. A separate lightweight collector shares its model
        # tokenizer, processor and all native Qwen position-ID handling.
        from copy import deepcopy
        import numpy as np
        from verl import DataProto
        from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
        cfg = deepcopy(t.config)
        cfg.data.max_prompt_length = max_prompt_length
        collector = TrajectoryCollector(cfg, t.tokenizer, t.processor)
        base = DataProto.from_dict(
            tensors={'input_ids': torch.zeros((len(prompts), 1), dtype=torch.long)},
            non_tensors={'raw_prompt': np.array([[] for _ in prompts], dtype=object),
                         'data_source': np.array(['text'] * len(prompts), dtype=object)},
            meta_info={'eos_token_id': t.tokenizer.eos_token_id,
                       'pad_token_id': t.tokenizer.pad_token_id, 'recompute_log_prob': False,
                       'do_sample': True, 'validate': False, 'skill_refinement_generation': True,
                       'sampling_params': {'temperature': 0.0 if greedy else
                                           float(t.config.actor_rollout_ref.rollout.temperature),
                                           'max_tokens': max_tokens, 'n': 1}},
        )
        seed = collector.preprocess_batch(base, {'text': prompts})
        keys = [k for k in ('raw_prompt_ids', 'raw_prompt') if k in seed.non_tensor_batch]
        gen = seed.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'], non_tensor_batch_keys=keys)
        gen.meta_info = dict(seed.meta_info)  # DataProto.pop does not preserve metadata by default.
        padded, extra = pad_dataproto_to_divisor(gen, actor.world_size)
        generated = unpad_dataproto(actor.generate_sequences(padded), extra)
        # Keep exact generated target tokens (excluding stop/padding), for rewrite supervision.
        stops = {t.tokenizer.pad_token_id,t.tokenizer.eos_token_id}
        self.last_generation_token_ids = []
        for row in generated.batch['responses'].detach().cpu().tolist():
            end = next((i for i,value in enumerate(row) if value in stops),len(row))
            self.last_generation_token_ids.append(row[:end])
        return t.tokenizer.batch_decode(generated.batch['responses'], skip_special_tokens=True)

    def begin_rollout(self, obs, envs, actor, phase, task_ids=None):
        started = time.perf_counter()
        n = int(self.trainer.config.env.rollout.n) if phase == 'train' else 1
        tasks = list(envs.tasks)
        if len(tasks) != len(obs['text']) or len(tasks) % n:
            raise ValueError('Task/group alignment is invalid')
        if (self.is_scienceworld or self.is_search) and (task_ids is None or len(task_ids) != len(tasks)):
            raise ValueError('Environment grouping requires native task IDs')
        observation_variants = []
        for start in range(0, len(tasks), n):
            if any(task != tasks[start] for task in tasks[start:start+n]):
                raise ValueError('Every GRPO group must contain the same task')
            if (self.is_scienceworld or self.is_search) and (task_ids[start] is None or
                    any(value != task_ids[start] for value in task_ids[start:start+n])):
                raise ValueError('Every native GRPO group must contain the same task ID')
            anchors = obs.get('anchor')
            if anchors is not None and any(str(value) != str(anchors[start]) for value in anchors[start:start+n]):
                if not self.is_scienceworld:
                    raise ValueError('A GRPO group contains different initial environments')
                # ScienceWorld task IDs resolve to a pinned task/variation in
                # the native worker. Observations are simulator output, not a
                # task identity. Preserve every replica's actual observation;
                # neither rewrite it nor reset/resample until strings match.
                observation_variants.append({
                    'step': int(self.trainer.global_steps), 'phase': phase,
                    'group_index': start // n, 'task_id': task_ids[start],
                    'task': tasks[start],
                    'initial_observations': [str(value) for value in anchors[start:start+n]],
                })
        if observation_variants:
            directory = self.root.parent / 'environment_diagnostics'
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f'initial-observations-step-{self.trainer.global_steps}-{phase}.jsonl').open('a') as handle:
                for record in observation_variants:
                    handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(f'ScienceWorld reset audit: {len(observation_variants)} groups have observation variants; '
                  f'native task IDs and task descriptions match. Details: {directory}', flush=True)
        group_tasks = tasks[::n]
        texts = self._generate([skill_prompt(task, self.trainer.config.env.env_name) for task in group_tasks], actor,
                               int(self.cfg.skill_max_new_tokens),
                               int(self.trainer.config.data.max_prompt_length), greedy=phase != 'train')
        skills = []
        for text in texts:
            try:
                skills.append(parse_skill(text, int(self.cfg.max_skill_chars)))
            except ValueError:
                skills.append('')  # Malformed initial skill: execute without guidance; retain audit text.
        if phase == 'train':
            self.pending_payload = None
            self.pending_quality_payload = None
            self.pending_metrics = {}
            self.pending_metrics['skill_refinement/initial_generation_seconds'] = time.perf_counter() - started
            if self.is_scienceworld:
                self.pending_metrics['skill_refinement/initial_observation_variant_groups'] = len(observation_variants)
        return {'tasks': group_tasks, 'skills': skills, 'raw_skills': texts, 'group_size': n,
                'env_name': self.trainer.config.env.env_name,
                'episode_skills': [skill for skill in skills for _ in range(n)]}

    @staticmethod
    def condition_observations(obs, context):
        result = dict(obs)
        for key in ('text', 'text_base'):
            if obs.get(key) is not None:
                result[key] = [condition_observation(text, skill, context.get('env_name'))
                               if skill else text for text, skill in zip(obs[key], context['episode_skills'])]
        return result

    def _rewrite_prompt(self, task, skill, traces):
        instruction = (
            'Analyze the completed trajectories and their environment feedback. Rewrite the initial skill '
            'to improve future execution of this task. Use successful behavior and correct observed mistakes. '
            'Only state procedures usable BEFORE execution; do not invent observations, copy an answer, '
            'or output a replay of one trajectory. Do not output analysis, reasoning, or thinking tags. '
            'Output only the revised skill enclosed in <skill>...</skill>, with no text outside these tags.\n'
        )
        if self.is_webshop:
            instruction = (
                'Revise the provisional skill using the completed trajectories and their actual environment feedback. '
                'Environment: text observations, search queries, and clicks on visible product IDs, option labels, '
                'or navigation/purchase controls; no image-inspection, scrolling, or separate filter actions. '
                'Remove any initial-skill assumptions about unavailable capabilities. '
                'Compare successful and failed attempts and identify a concrete decision rule that was missing, '
                'ambiguous, or contradicted by the evidence. Where did their actions or visible candidate evidence first differ? '
                'Turn a supported correction into a task-specific conditional procedure: what evidence to inspect, '
                'what condition must hold before proceeding, and what to do when it does not hold. '
                'If the initial skill already mentions a step but attempts still fail, clarify its trigger or observable '
                'check when the evidence supports doing so, instead of repeating generic advice. '
                'Keep useful parts and every original task constraint. Remove irrelevant, contradictory, or invented checks. '
                'Past purchase feedback is diagnostic evidence; a purchase confirmation is not available as a check '
                'before deciding to buy. Ground purchase decisions in observations available before that action. '
                'Do not infer a blanket category ban from one failure. Treat truncated evidence as incomplete. '
                'Do not merely paraphrase, reorder, or pad the initial skill to create a textual difference. '
                'Return it unchanged only when the supplied evidence supports no procedural correction; never invent an improvement. '
                'Write a reusable prose procedure for the WHOLE task, not executable commands, a search query, '
                'a product ID or answer, or a replay of an attempt. Keep within 90 words and avoid repeating constraints. '
                'Do not output analysis, reasoning, or thinking tags. '
                'Output only the revised skill enclosed in <skill>...</skill>, with no text outside these tags. Close the tag.\n'
            )
        if self.is_scienceworld:
            instruction = (
                'Revise the provisional ScienceWorld skill using the completed trajectories and their actual '
                'environment feedback. Environment: a text-only interactive simulation with native text commands '
                'and environment observations. Remove assumptions about unavailable capabilities or unobserved states. '
                'When contrasting attempts are available, compare their actions and observations to identify a '
                'concrete decision rule that was missing, ambiguous, or contradicted by the evidence. '
                'Turn a supported correction into a task-specific conditional procedure: what evidence to inspect, '
                'what condition must hold before proceeding, and what to do when it does not hold. '
                'If the initial skill already mentions a step but attempts still fail, clarify its trigger or '
                'observable check when the evidence supports doing so, instead of repeating generic advice. '
                'Keep useful parts and every original task constraint. Remove irrelevant, contradictory, or invented checks. '
                'Use observations available at the decision being described; do not treat a later observation or '
                'final outcome as evidence already available before an earlier action. '
                'Do not infer a universal rule from one failure or infer its cause from a score alone. '
                'Treat truncated evidence as incomplete, and keep unknown details conditional. '
                'Do not merely paraphrase, reorder, or pad the initial skill to create a textual difference. '
                'Return it unchanged only when the supplied evidence supports no procedural correction; '
                'never invent an improvement, observations, results, actions, or task requirements. '
                'Write a reusable prose procedure usable BEFORE execution for the WHOLE task, not executable '
                'commands, a final answer, or a replay of an attempt. Keep within 90 words and avoid repeating constraints. '
                'Do not output analysis, reasoning, or thinking tags. '
                'Output only the revised skill enclosed in <skill>...</skill>, with no text outside these tags. Close the tag.\n'
            )
        if self.is_search:
            instruction = (
                'Analyze the completed search trajectories and their environment feedback. Rewrite '
                'the initial skill to improve future execution of the same question. Use successful '
                'retrieval decisions and correct mistakes shown by queries and returned passages. '
                "Preserve useful steps and the question's requirements; revise search choices or checks "
                'only when supported by the feedback. Express unknown entities and values as details '
                'to determine during execution, rather than supplying them as known facts. '
                'Only state procedures usable BEFORE execution; do not invent observations, copy '
                'the final answer, or replay a trajectory. Keep within 90 words. '
                'Do not output analysis, reasoning, or thinking tags. Output only the revised skill '
                'enclosed in <skill>...</skill>, with no text outside these tags.\n'
            )
        # Preserve every trajectory's outcome. Reduce step excerpts uniformly across
        # the group to fit the prompt, and record full traces separately on disk.
        cap = int(self.cfg.trace_chars_per_step)
        step_limit = max((len(trace['steps']) for trace in traces), default=0)
        # Search has redundant task/thought/action text removed below. Reuse
        # that space for observed passages inside the SAME total token budget.
        # The configured excerpt size is the initial allocation, not a reason
        # to leave most of the prompt empty while dropping retrieved evidence.
        full_observation_chars = max((len(s.get('next_observation', ''))
                                      for trace in traces for s in trace['steps']), default=0)
        best_search_prompt = None
        fitting_cap = None
        oversized_cap = None
        while True:
            compact = []
            for trace in traces:
                steps = trace['steps']
                if step_limit and len(steps) > step_limit:
                    indices = sorted({round(i * (len(steps)-1) / max(step_limit-1, 1)) for i in range(step_limit)})
                    steps = [steps[i] for i in indices]
                elif not step_limit:
                    steps = []
                compact.append({**{k: v for k, v in trace.items() if k != 'steps'},
                                'steps_total': len(trace['steps']),
                                'steps': [{**s, 'observation': s['observation'][:cap],
                                           'response': s['response'][:cap],
                                           'next_observation': s.get('next_observation', '')[:cap]} for s in steps],
                                'excerpts_truncated': len(steps) < len(trace['steps']) or
                                any(max(len(s['observation']), len(s['response']),
                                        len(s.get('next_observation', ''))) > cap for s in steps)})
                if self.is_search:
                    # The task is already present once at the top level. Full
                    # native actions are retained below in action_sequence;
                    # duplicating question/history/thought text consumes the
                    # budget needed for the actual retrieved evidence.
                    compact[-1]['steps'] = [
                        {'step': s['step'],
                         'next_observation': search_observation_excerpt(s.get('next_observation', ''), cap)}
                        for s in steps]
                if self.is_webshop or self.is_scienceworld or self.is_search:
                    # Retain the full compact action sequence when observation
                    # excerpts must omit intermediate states to fit the budget.
                    actions = []
                    for s in trace['steps']:
                        matches = re.findall(r'<action>(.*?)</action>', s['response'], re.DOTALL | re.IGNORECASE)
                        if self.is_search:
                            from agent_system.environments.env_package.search.projection import search_projection
                            action = search_projection([s['response']])[0][0]
                        elif self.is_scienceworld:
                            from agent_system.environments.env_package.scienceworld.envs import scienceworld_projection
                            action, _ = scienceworld_projection(s['response'])
                        else:
                            action = matches[-1].strip() if matches else s['response'][:cap]
                        actions.append({'step': s['step'],
                                        'action': action,
                                        'reward': s['reward'], 'valid_action': s['valid_action']})
                    compact[-1]['action_sequence'] = actions
                    # Keep only observed purchase details, before native Target
                    # fields; do not expose hidden task answers to the rewriter.
                    if self.is_webshop:
                        purchases = []
                        for s in trace['steps']:
                            page = s.get('next_observation', '')
                            if 'Purchased' in page:
                                purchases.append(page[page.index('Purchased'):].split('Target', 1)[0][:600])
                        compact[-1]['purchase_feedback'] = purchases
            evidence = {'task': task, 'initial_skill': skill, 'trajectories': compact}
            if self.is_search:
                # Match successful ALFWorld's instruction-first teacher format,
                # with SearchQA's actual actions/passages as structured evidence.
                prompt = instruction + json.dumps(evidence, ensure_ascii=False)
            elif self.is_webshop or self.is_scienceworld:
                # Re-anchor the request to the task after the long evidence;
                # keep the original task, traces, and shared prompt budget.
                evidence = {'initial_skill': skill, 'trajectories': compact,
                            'task': task, 'rewrite_instruction': instruction}
                prompt = json.dumps(evidence, ensure_ascii=False)
            else:
                prompt = instruction + json.dumps(evidence, ensure_ascii=False)
            if len(self._prompt_ids(prompt)) <= int(self.cfg.rewrite_max_prompt_length):
                if not self.is_search:
                    return prompt
                best_search_prompt, fitting_cap = prompt, cap
                if cap >= full_observation_chars:
                    return prompt
                if oversized_cap is None:
                    cap = min(full_observation_chars, cap * 2)
                elif oversized_cap - fitting_cap <= 64:
                    return best_search_prompt
                else:
                    cap = (fitting_cap + oversized_cap) // 2
                continue
            if self.is_search and best_search_prompt is not None:
                oversized_cap = cap
                if oversized_cap - fitting_cap <= 64:
                    return best_search_prompt
                cap = (fitting_cap + oversized_cap) // 2
                continue
            if self.is_search and cap > 64:
                # Preserve intermediate search results before dropping steps.
                cap = max(64, cap // 2)
            elif step_limit > 2:
                step_limit = max(2, step_limit // 2)
            elif cap > 64:
                cap = max(64, cap // 2)
            else:
                # Outcomes without observations/actions cannot support a rewrite.
                return None

    def save_validation_skills(self, context, episodes, rewards):
        """Save all actually used validation skills, including malformed raw output."""
        if not context.get('tasks'):
            return
        if len(rewards) != len(context['episode_skills']):
            raise ValueError('Validation skills and episode outcomes are misaligned')
        directory = self.root.parent / 'validation_skills'
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f'step-{int(self.trainer.global_steps)}.jsonl'
        gamefiles = context.get('initial_gamefiles', [None] * len(rewards))
        task_ids = context.get('initial_task_ids', [None] * len(rewards))
        n = context['group_size']
        with destination.open('a') as handle:
            for group, task in enumerate(context['tasks']):
                for replica in range(n):
                    index = group * n + replica
                    score = None
                    if self.is_scienceworld:
                        active = [s for s in episodes[index] if bool(s['active_masks'])]
                        if not active or 'scienceworld_score' not in active[-1]:
                            raise ValueError('ScienceWorld validation requires the final native score')
                        score = float(active[-1]['scienceworld_score'])
                    record = {'step':int(self.trainer.global_steps), 'phase':'validation',
                              'task':task, 'gamefile':gamefiles[index], 'task_id':task_ids[index], 'replica':replica,
                              'raw_skill':context['raw_skills'][group],
                              'skill':context['skills'][group], 'skill_valid':bool(context['skills'][group]),
                              'episode_reward':float(rewards[index]),
                              'success':bool(score >= 100.0) if score is not None else
                                        bool(rewards[index] >= 1.0) if self.is_search else bool(rewards[index] > 0),
                              'episode_steps':sum(bool(s['active_masks']) for s in episodes[index])}
                    if score is not None:
                        record['native_score'] = score
                    handle.write(json.dumps(record,ensure_ascii=False) + '\n')
        print(f'Saved {len(rewards)} validation skills to {destination}',flush=True)

    def finish_rollout(self, context, episodes, rewards, actor, phase):
        if phase != 'train':
            self.save_validation_skills(context, episodes, rewards)
            return  # Validation is an audit only; no outcome-conditioned rewrite or gradients.
        started = time.perf_counter()
        t = self.trainer
        records, prompts, eligible = [], [], []
        n = context['group_size']
        for group, task in enumerate(context['tasks']):
            traces = []
            for index in range(group*n, (group+1)*n):
                steps = []
                for step in episodes[index]:
                    if not bool(step['active_masks']):
                        continue
                    steps.append({'step': len(steps), 'observation': str(step.get('anchor_obs', step.get('obs_text', ''))),
                                  'response': t.tokenizer.decode(step['responses'], skip_special_tokens=True),
                                  'next_observation': str(step.get('skill_refinement_next_obs', '')),
                                  'reward': float(step['rewards']),
                                  'valid_action': bool(step.get('is_action_valid', True))})
                trace = {'reward': float(rewards[index]), 'invalid_actions': sum(not s['valid_action'] for s in steps),
                         'steps': steps}
                if self.is_search:
                    trace['success'] = float(rewards[index]) >= 1.0
                if self.is_scienceworld:
                    active = [s for s in episodes[index] if bool(s['active_masks'])]
                    if not active or 'scienceworld_score' not in active[-1]:
                        raise ValueError('ScienceWorld refinement requires the final native score')
                    trace['native_score'] = float(active[-1]['scienceworld_score'])
                    trace['success'] = trace['native_score'] >= 100.0
                    for compact, native in zip(steps, active):
                        compact['native_score'] = float(native['scienceworld_score'])
                traces.append(trace)
            record = {'group_index':group, 'task': task,
                      'task_id':context.get('initial_task_ids',[None]*len(rewards))[group*n],
                      'initial_skill': context['skills'][group],
                      'raw_initial_skill': context['raw_skills'][group], 'trajectories': traces,
                      'accepted': False, 'reason': 'pending_rewrite'}
            records.append(record)
            if not self.cfg.get('enable_rewrite', True):
                record['reason'] = 'rewrite_disabled'
                continue
            prompt = self._rewrite_prompt(task, record['initial_skill'], traces)
            if prompt is None:
                record['reason'] = 'rewrite_context_budget'
                continue
            record['rewrite_prompt'] = prompt
            prompts.append(prompt)
            eligible.append(record)
        sft_response_budget = int(self.cfg.rewrite_max_new_tokens)
        if self.is_search:
            sft_response_budget = min(sft_response_budget, int(self.cfg.skill_max_new_tokens))
        pairs = []
        if prompts:
            rewrites = self._generate(prompts, actor, int(self.cfg.rewrite_max_new_tokens),
                                      int(self.cfg.rewrite_max_prompt_length), greedy=True)
            token_rows = getattr(self,'last_generation_token_ids',None)
            if token_rows is None or len(token_rows) != len(rewrites):
                token_rows = [t.tokenizer.encode(text,add_special_tokens=False) for text in rewrites]
            for record, text, token_ids in zip(eligible, rewrites, token_rows):
                record['raw_rewrite'] = text
                record['rewrite_token_ids'] = token_ids
                try:
                    skill = parse_skill(text, int(self.cfg.max_skill_chars))
                except ValueError:
                    record['reason'] = 'invalid_rewrite'
                    continue
                record['refined_skill'] = skill
                if self.is_search:
                    record['copied_execution_answer'] = copied_execution_answer(
                        record['task'], skill, record['trajectories'])
                    record['scripted_answer_policy'] = scripted_answer_policy(record['task'], skill)
                if (self.cfg.get('require_changed_rewrite', False)
                        and canonical_skill_content(skill) == canonical_skill_content(record['initial_skill'])):
                    record['reason'] = 'unchanged_rewrite'
                    continue
                if (self.is_search and self.cfg.get('reject_copied_execution_answer', False)
                        and record['copied_execution_answer']):
                    record['reason'] = 'copied_execution_answer'
                    continue
                if (self.is_search and self.cfg.get('reject_scripted_answer_policy', False)
                        and record['scripted_answer_policy']):
                    record['reason'] = 'scripted_answer_policy'
                    continue
                if self.cfg.require_success and not any(trajectory_succeeded(trace) for trace in record['trajectories']):
                    record['reason'] = 'no_successful_evidence'
                    continue
                pair = (record['task'], skill)
                if sft_payload(t.tokenizer, [pair], int(t.config.data.max_prompt_length),
                               sft_response_budget, self.template_kwargs,
                               env_name=t.config.env.env_name) is None:
                    record['reason'] = 'sft_context_budget'
                    continue
                pairs.append(pair)
                record.update(accepted=True, reason='format_and_evidence_filter')
        quality_started = time.perf_counter()
        self.pending_metrics['rewrite_quality/active_step'] = int(self.quality_step())
        if self.quality_step():
            from verl.trainer.ppo.rewrite_quality import evaluate_rewritten_skills, rewrite_quality_payload
            evaluate_rewritten_skills(self,records,context,actor)
            evaluated = [record for record in records if 'rewrite_quality' in record]
            masked = 0
            for record in evaluated:
                if not record['rewrite_quality']['q']:
                    masked += int(record['accepted'])
                    record['pre_quality_regular_reason'] = record['reason']
                    record.update(accepted=False,reason='rewrite_quality_rejected')
            # Rebuild, rather than retain earlier positive pairs: no invalid target can receive both losses.
            pairs = [(record['task'],record['refined_skill']) for record in records if record['accepted']]
            quality_payload = rewrite_quality_payload(t.tokenizer,evaluated,int(self.cfg.rewrite_max_prompt_length),
                                                       int(self.cfg.rewrite_max_new_tokens),self.template_kwargs)
            if quality_payload is not None:
                quality_payload.update(loss_coef=float(self.quality_cfg.loss_coef),beta=float(self.quality_cfg.beta),
                                       micro_batch_size=int(self.quality_cfg.micro_batch_size))
            self.pending_quality_payload = quality_payload
            if quality_payload is None:
                self.pending_metrics.update({'actor/rewrite_quality_loss':0.0,
                                             'actor/rewrite_quality_weighted_loss':0.0})
            def average(key):
                return sum(record['rewrite_quality'][key] for record in evaluated)/max(len(evaluated),1)
            self.pending_metrics.update({
                'rewrite_quality/evaluated_groups':len(evaluated),
                'rewrite_quality/positive_groups':sum(record['rewrite_quality']['q'] for record in evaluated),
                'rewrite_quality/negative_groups':sum(not record['rewrite_quality']['q'] for record in evaluated),
                'rewrite_quality/masked_regular_skill_sft':masked,
                'rewrite_quality/extra_trajectories':len(evaluated)*n,
                'rewrite_quality/old_success_rate':average('p_old'),
                'rewrite_quality/new_success_rate':average('p_new'),
                'rewrite_quality/edit_distance':average('edit_distance'),
                'rewrite_quality/execution_seconds':time.perf_counter()-quality_started,
            })
        payload = sft_payload(t.tokenizer, pairs, int(t.config.data.max_prompt_length),
                             sft_response_budget, self.template_kwargs,
                             env_name=t.config.env.env_name) if pairs else None
        if payload is not None:
            payload.update(loss_coef=float(self.cfg.sft_coef), micro_batch_size=int(self.cfg.sft_micro_batch_size))
        self.pending_payload = payload
        self.pending_metrics.update(refinement_metrics(records, t.tokenizer))
        if not self.cfg.get('enable_rewrite', True):
            self.pending_metrics['skill_refinement/rewrite_enabled'] = 0
            self.pending_metrics['skill_refinement/sft_enabled'] = 0
        self.pending_metrics['skill_refinement/rewrite_and_filter_seconds'] = time.perf_counter() - started
        self.root.mkdir(parents=True, exist_ok=True)
        # Append to preserve previous attempts after a checkpoint resume.
        with (self.root / f'step-{t.global_steps}.jsonl').open('a') as handle:
            handle.write(json.dumps({'step': int(t.global_steps), 'groups': records,
                                     'metrics': self.pending_metrics}, ensure_ascii=False) + '\n')

    def prepare_actor_batch(self, batch, metrics):
        metrics.update(self.pending_metrics)
        if getattr(batch, 'batch', None) is not None and 'advantages' in batch.batch:
            advantages = batch.batch['advantages']
            mask = batch.batch.get('response_mask', batch.batch['attention_mask'][:, -advantages.shape[1]:]).bool()
            metrics['skill_refinement/grpo_nonzero_token_advantage_rate'] = float(
                ((advantages != 0) & mask).sum() / mask.sum().clamp_min(1))
        if self.pending_payload is not None and float(self.cfg.sft_coef) > 0:
            batch.meta_info['skill_refinement'] = self.pending_payload
        if self.pending_quality_payload is not None and float(self.quality_cfg.loss_coef) > 0:
            batch.meta_info['rewrite_quality'] = self.pending_quality_payload
        self.pending_payload = None
        self.pending_quality_payload = None
        return batch
