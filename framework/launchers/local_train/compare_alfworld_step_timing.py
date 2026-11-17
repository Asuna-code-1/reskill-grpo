"""Read-only matched-step timing report for two completed ALFWorld log prefixes."""
import argparse
import ast
import base64
import csv
import datetime as dt
import hashlib
import html
import json
import math
import os
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path('/data/fd/donghaosen/Self-Distillation-AgentRL')
PHASES = ['gen', 'reward', 'old_log_prob', 'ref', 'adv', 'update_actor', 'testing', 'save_checkpoint', 'other']
LABELS = {'gen': '环境交互与生成（包含初始 Skill）', 'reward': '奖励计算',
          'old_log_prob': '旧策略 log probability', 'ref': '参考模型 log probability',
          'adv': '优势计算', 'update_actor': '模型更新', 'testing': '周期验证（摊至每步）',
          'save_checkpoint': 'checkpoint 保存（摊至每步）', 'other': '其余步骤内开销', 'step': '每步总计'}


def parse_metrics(path):
    text = path.read_text(errors='replace')
    rows = {}
    for line in text.split('\n'):
        match = re.search(r'\bstep:(\d+) -', line)
        if match:
            rows[int(match[1])] = {k: float(v) for k, v in re.findall(
                r'([\w/.-]+):(-?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|nan|inf))', line)}
    return rows, text


def parse_config(text):
    text = re.sub(r'\x1b\[[0-9;]*m', '', text)
    text = re.sub(r'(?m)^\(TaskRunner pid=\d+\) ?', '', text)
    lines = text[text.index("{'actor_rollout_ref':"):].split('\n')
    for n in range(1, min(len(lines), 1500)):
        if not lines[n - 1].rstrip().endswith('}'):
            continue
        try:
            result = ast.literal_eval('\n'.join(lines[:n]))
            if 'trainer' in result:
                return result
        except (SyntaxError, ValueError):
            pass
    raise ValueError('Could not recover the actual trainer configuration')


def flatten(value, prefix=''):
    if not isinstance(value, dict):
        return {prefix: value}
    return {kk: vv for k, v in value.items()
            for kk, vv in flatten(v, prefix + '.' + k if prefix else k).items()}


def parse_phases(path):
    starts, spans = {}, {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = row['step'], row['phase']
            if row['event'] == 'begin':
                starts[key] = row['time']
            elif key in starts:
                start = starts.pop(key)
                spans.setdefault(key, []).append({'start': start, 'end': row['time'], 'seconds': row['time'] - start})
    return spans


def quantile(values, fraction):
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def summary(rows, steps):
    result = {}
    for phase in PHASES + ['step']:
        values = [rows[s]['timing_s/' + phase] for s in steps]
        active = [v for v in values if v > 0]
        result[phase] = {'total_seconds': sum(values), 'mean_seconds': statistics.mean(values),
                         'median_seconds': statistics.median(values), 'p90_seconds': quantile(values, .9),
                         'min_seconds': min(values), 'max_seconds': max(values),
                         'active_steps': len(active), 'active_mean_seconds': statistics.mean(active) if active else None}
    result['skill_initial_mean_seconds'] = statistics.mean(rows[s].get('skill_refinement/initial_generation_seconds', 0) for s in steps)
    result['response_length_mean'] = statistics.mean(rows[s]['response_length/mean'] for s in steps)
    result['response_clip_rate_step_mean'] = statistics.mean(rows[s]['response_length/clip_ratio'] for s in steps)
    result['steps_with_response_max_512'] = sum(rows[s]['response_length/max'] == 512 for s in steps)
    result['episode_length_mean'] = statistics.mean(rows[s]['episode/length/mean'] for s in steps)
    result['update_tokens_mean'] = statistics.mean(rows[s]['perf/total_num_tokens'] for s in steps)
    result['update_ms_per_token_weighted'] = result['update_actor']['total_seconds'] * 1000 / sum(rows[s]['perf/total_num_tokens'] for s in steps)
    result['skipped_updates'] = sum(rows[s].get('actor/optimizer_step_skipped', 0) for s in steps)
    result['actor_metrics_finite'] = all(math.isfinite(v) for s in steps for k, v in rows[s].items() if k.startswith('actor/'))
    result['training_seconds_excluding_validation_and_save'] = sum(rows[s]['timing_s/step'] - rows[s]['timing_s/testing'] - rows[s]['timing_s/save_checkpoint'] for s in steps)
    return result


def table(headers, rows, identifier=''):
    return '<div class="scroll"><table' + (f' id="{identifier}"' if identifier else '') + '><thead><tr>' + ''.join(
        '<th>' + html.escape(str(v)) + '</th>' for v in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--current-run')
    parser.add_argument('--previous-run')
    parser.add_argument('--max-step', type=int)
    args = parser.parse_args()
    record = json.loads((ASSETS / 'training/current-run.json').read_text())
    current = args.current_run or record['name']
    previous = args.previous_run or record['configuration_source_run']
    names = {'previous': previous, 'current': current}
    rows, texts, spans, configs = {}, {}, {}, {}
    for label, name in names.items():
        rows[label], texts[label] = parse_metrics(ASSETS / 'training/attempts' / name / 'console.log')
        configs[label] = parse_config(texts[label])
        spans[label] = parse_phases(ASSETS / 'training/resource-traces' / name / 'phases.jsonl')
    common = sorted(set(rows['previous']) & set(rows['current']) - {0})
    common = [s for s in common if 'timing_s/step' in rows['previous'][s] and 'timing_s/step' in rows['current'][s]
              and (args.max_step is None or s <= args.max_step)]
    assert common == list(range(1, max(common) + 1)), 'Matched training prefix must be contiguous'
    count = len(common)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = ASSETS / 'training/analysis' / current / ('step-timing-' + stamp)
    output.mkdir(parents=True)
    project = ROOT / 'runs' / current / 'analysis' / output.name
    project.parent.mkdir(parents=True, exist_ok=True)
    project.symlink_to(output, target_is_directory=True)
    crosschecks = {}
    for label in names:
        for step in common:
            row = rows[label][step]
            assert all(math.isfinite(row[k]) for k in row if k.startswith('timing_s/'))
            for phase in PHASES[:-1]:
                row.setdefault('timing_s/' + phase, 0.)
            other = row['timing_s/step'] - sum(row['timing_s/' + phase] for phase in PHASES[:-1])
            assert other >= -.02, (label, step, other)
            row['timing_s/other'] = other
            assert bool(row['timing_s/testing']) == (step % 5 == 0)
            assert bool(row['timing_s/save_checkpoint']) == (step % 50 == 0)
        deltas = []
        for step in common:
            assert len(spans[label].get((step, 'step'), [])) == 1
            for phase in PHASES[:-1] + ['step']:
                if rows[label][step]['timing_s/' + phase]:
                    value = sum(x['seconds'] for x in spans[label][step, phase])
                    deltas.append(abs(value - rows[label][step]['timing_s/' + phase]))
        crosschecks[label] = {'largest_trace_vs_log_difference_seconds': max(deltas),
                              'all_phases_within_0_5_seconds': max(deltas) < .5}
        assert max(deltas) < .5
    a, b = flatten(configs['previous']), flatten(configs['current'])
    config_diff = [{'key': k, 'previous': a[k], 'current': b[k]} for k in sorted(a.keys() & b.keys()) if a[k] != b[k]]
    assert a.keys() == b.keys()
    assert {d['key'] for d in config_diff} == {'algorithm.reskill_grpo.enable', 'trainer.default_local_dir', 'trainer.experiment_name'}
    sums = {label: summary(rows[label], common) for label in names}
    windows = []
    for start in range(1, count + 1, 10):
        end = min(start + 9, count)
        windows.append({'start': start, 'end': end, **{label: summary(rows[label], list(range(start, end + 1))) for label in names}})
    kinds = {kind: {label: summary(rows[label], [s for s in common if (s % 5 == 0) == (kind == 'validation')])
                    for label in names} for kind in ['regular', 'validation']}
    initial = {label: spans[label][0, 'validation'][0]['seconds'] for label in names}
    checkpoint_reference = {str(s): row['timing_s/save_checkpoint'] for s, row in rows['previous'].items()
                            if row.get('timing_s/save_checkpoint', 0) > 0}
    report = {'generated_utc': stamp, 'matched_steps': [1, count], 'matched_count': count, 'runs': names,
              'project_directory': str(project), 'physical_directory': str(output),
              'summary': sums, 'windows': windows, 'step_types': kinds,
              'initial_validation_seconds': initial, 'previous_checkpoint_save_reference_seconds': checkpoint_reference,
              'actual_configuration_differences': config_diff, 'trace_crosschecks': crosschecks,
              'initial_skill_seconds_are_already_in_gen': True,
              'row_values_from_console_have_millisecond_rounding': True,
              'validation_and_checkpoint_zero_on_unscheduled_steps': True}
    for label in names:
        first = spans[label][1, 'step'][0]['start']
        last = spans[label][count, 'step'][0]['end']
        report['summary'][label]['step_1_to_cutoff_wall_seconds'] = last - first
        report['summary'][label]['outside_step_timer_seconds'] = last - first - sums[label]['step']['total_seconds']
    extra = sums['current']['step']['mean_seconds'] - sums['previous']['step']['mean_seconds']
    report['mean_step_extra_seconds'] = extra
    report['mean_step_ratio'] = sums['current']['step']['mean_seconds'] / sums['previous']['step']['mean_seconds']
    report['phase_change_seconds_per_step'] = {p: sums['current'][p]['mean_seconds'] - sums['previous'][p]['mean_seconds'] for p in PHASES}
    report['phase_change_share_of_net_extra'] = {p: value / extra for p, value in report['phase_change_seconds_per_step'].items()}
    report['largest_slowdowns'] = sorted([{'step': s, 'previous_seconds': rows['previous'][s]['timing_s/step'],
              'current_seconds': rows['current'][s]['timing_s/step'],
              'extra_seconds': rows['current'][s]['timing_s/step'] - rows['previous'][s]['timing_s/step']} for s in common],
              key=lambda v: v['extra_seconds'], reverse=True)[:5]
    (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (output / 'aligned-metrics.json').write_text(json.dumps({label: {s: rows[label][s] for s in common} for label in names}, indent=2) + '\n')
    (output / 'actual-config-comparison.json').write_text(json.dumps(config_diff, ensure_ascii=False, indent=2) + '\n')
    csv_rows = []
    for s in common:
        item = {'step': s, 'validation_step': s % 5 == 0, 'checkpoint_step': s % 50 == 0}
        for phase in PHASES + ['step']:
            for label in names:
                item[f'{label}_{phase}_seconds'] = rows[label][s]['timing_s/' + phase]
            item[f'delta_{phase}_seconds'] = item[f'current_{phase}_seconds'] - item[f'previous_{phase}_seconds']
        item['step_time_ratio'] = item['current_step_seconds'] / item['previous_step_seconds']
        for label in names:
            for key in ['skill_refinement/initial_generation_seconds', 'response_length/mean', 'response_length/max',
                        'response_length/clip_ratio', 'episode/length/mean', 'episode/success_rate', 'perf/total_num_tokens']:
                item[label + '_' + key.replace('/', '_')] = rows[label][s].get(key, 0.)
        csv_rows.append(item)
    with (output / 'per-step-comparison.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    phase_table = []
    for phase in PHASES + ['step']:
        old, new = sums['previous'][phase], sums['current'][phase]
        phase_table.append([LABELS[phase], f"{old['mean_seconds']:.3f}", f"{new['mean_seconds']:.3f}",
                            f"{new['mean_seconds'] - old['mean_seconds']:+.3f}",
                            f"{old['total_seconds'] / 60:.2f}", f"{new['total_seconds'] / 60:.2f}"])
    with (output / 'phase-summary.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['阶段', '上一轮秒/步', '本轮秒/步', '差值秒/步', '上一轮累计分钟', '本轮累计分钟'])
        writer.writerows(phase_table)
    os.environ.setdefault('MPLCONFIGDIR', str(ASSETS / 'cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    colors = {'previous': '#3268AE', 'current': '#D05B3A'}
    captions = {'previous': 'Previous: initial Skill only', 'current': 'Current: pure GRPO'}
    for label in names:
        axes[0, 0].plot(common, [rows[label][s]['timing_s/step'] / 60 for s in common], color=colors[label], marker='.', lw=1.4, label=captions[label])
        axes[0, 1].plot(common, [rows[label][s]['timing_s/gen'] / 60 for s in common], color=colors[label], lw=1.6, label=captions[label])
        axes[1, 1].plot(common, [rows[label][s]['response_length/mean'] for s in common], color=colors[label], lw=1.4, label=captions[label])
    for ax, title, ylabel in [(axes[0, 0], 'A. Total step time (includes scheduled validation)', 'Minutes / step'),
                              (axes[0, 1], 'B. Environment rollout and generation', 'Minutes / step'),
                              (axes[1, 1], 'D. Mean response length on training turns', 'Tokens / response')]:
        ax.set(title=title, xlabel='Training step', ylabel=ylabel)
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
    validation_steps = [s for s in common if s % 5 == 0]
    for s in validation_steps:
        axes[0, 0].axvline(s, color='#AAA', alpha=.16, lw=.8)
    ax = axes[1, 0]
    groups = [('gen', 'Rollout + generation', '#536FAE'), ('update_actor', 'Actor update', '#5D9E83'),
              ('old_log_prob', 'Old policy log-prob', '#AC87B5'), ('ref', 'Reference log-prob', '#9EACC7'),
              ('testing', 'Validation (amortized)', '#D5A64B'), ('other', 'Other', '#B0B0B0')]
    bottom = np.zeros(2)
    for phase, title, color in groups:
        values = [sums[label][phase]['mean_seconds'] for label in names]
        if phase == 'other':
            values = [sums[label]['other']['mean_seconds'] + sums[label]['reward']['mean_seconds'] + sums[label]['adv']['mean_seconds'] + sums[label]['save_checkpoint']['mean_seconds'] for label in names]
        ax.bar([0, 1], np.array(values) / 60, bottom=bottom / 60, color=color, label=title, width=.5)
        bottom += values
    ax.set(title='C. Mean step time by phase', ylabel='Minutes / step', xticks=[0, 1], xticklabels=['Previous', 'Current'])
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(axis='y', alpha=.2)
    fig.suptitle(f'ALFWorld 4B: matched training steps 1-{count}, fixed full 140-game validation', fontsize=15)
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(output / ('timing-overview.' + suffix), dpi=180)
    plt.close(fig)
    window_table = [[f"{w['start']}–{w['end']}",
                     f"{w['previous']['step']['mean_seconds'] / 60:.2f}", f"{w['current']['step']['mean_seconds'] / 60:.2f}",
                     f"{w['current']['step']['mean_seconds'] / w['previous']['step']['mean_seconds']:.2f}×",
                     f"{w['previous']['gen']['mean_seconds']:.1f}", f"{w['current']['gen']['mean_seconds']:.1f}"] for w in windows]
    kind_table = [[label, f"{kinds[k]['previous']['step']['mean_seconds']:.2f}",
                   f"{kinds[k]['current']['step']['mean_seconds']:.2f}",
                   f"{kinds[k]['current']['step']['mean_seconds'] / kinds[k]['previous']['step']['mean_seconds']:.2f}×"]
                  for k, label in [('regular', '不含验证的普通训练步'), ('validation', '含验证的训练步')]]
    detail_headers = ['Step', '类型', '上轮总秒', '本轮总秒', '增加秒', '倍数', '上轮生成秒', '本轮生成秒',
                      '上轮旧策略秒', '本轮旧策略秒', '上轮参考模型秒', '本轮参考模型秒', '上轮更新秒', '本轮更新秒',
                      '上轮验证秒', '本轮验证秒', '上轮奖励秒', '本轮奖励秒', '上轮优势秒', '本轮优势秒',
                      '上轮保存秒', '本轮保存秒', '上轮其他秒', '本轮其他秒']
    details = []
    for s in common:
        old, new = rows['previous'][s], rows['current'][s]
        values = [s, '验证步' if s % 5 == 0 else '普通步', f"{old['timing_s/step']:.3f}", f"{new['timing_s/step']:.3f}",
                  f"{new['timing_s/step'] - old['timing_s/step']:+.3f}", f"{new['timing_s/step'] / old['timing_s/step']:.2f}×"]
        for phase in ['gen', 'old_log_prob', 'ref', 'update_actor', 'testing', 'reward', 'adv', 'save_checkpoint', 'other']:
            values.extend([f"{old['timing_s/' + phase]:.3f}", f"{new['timing_s/' + phase]:.3f}"])
        details.append(values)
    distributions = [[LABELS[p], *[f"{sums[label][p][key]:.2f}" for label in names for key in ['median_seconds', 'p90_seconds', 'min_seconds', 'max_seconds']]] for p in ['step', 'gen', 'update_actor', 'testing']]
    image = base64.b64encode((output / 'timing-overview.png').read_bytes()).decode()
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>ALFWorld 分步耗时对比</title>
<style>body{{font:15px/1.6 system-ui,sans-serif;max-width:1500px;margin:32px auto;padding:0 22px;color:#253246;background:#fbfcfe}}h1,h2{{line-height:1.3}}h2{{margin-top:32px}}.scroll{{overflow:auto;background:white;border:1px solid #dde4ee;border-radius:8px}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}td,th{{padding:8px 12px;border-bottom:1px solid #e4eaf2;text-align:right;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}th{{background:#eef3f9;position:sticky;top:0}}tr:nth-child(even){{background:#f7f9fc}}code{{overflow-wrap:anywhere}}.note{{padding:15px;background:#edf3fb;border-left:4px solid #3268ae}}img{{width:100%;height:auto}}button,input{{padding:6px;margin:4px}}a{{color:#245b9b}}</style>
<h1>ALFWorld 4B：上一轮与本轮纯 GRPO 分步耗时对比</h1>
<p>数据截点：{html.escape(stamp)} UTC；仅比较两轮均已完成的第 1–{count} 步。单位为秒，除非另行标注。</p>
<p>上一轮：<code>{html.escape(previous)}</code><br>本轮：<code>{html.escape(current)}</code></p>
<div class="note">每步平均耗时从 <b>{sums['previous']['step']['mean_seconds']/60:.2f}</b> 分钟增至 <b>{sums['current']['step']['mean_seconds']/60:.2f}</b> 分钟，为 <b>{report['mean_step_ratio']:.2f} 倍</b>。主要增加来自环境交互与生成。两轮使用相同完整 140 实例验证集；实际配置仅方法开关、名称、输出目录不同。</div>
<p><a href="per-step-comparison.csv">全部逐步数据 CSV</a> · <a href="phase-summary.csv">阶段汇总 CSV</a> · <a href="summary.json">统计与口径 JSON</a> · <a href="timing-overview.pdf">图表 PDF</a> · <a href="timing-overview.svg">图表 SVG</a></p>
<img alt="两轮总耗时、生成耗时、平均阶段构成、输出长度对比" src="data:image/png;base64,{image}">
<h2>各阶段汇总</h2>{table(['阶段','上轮秒/步','本轮秒/步','差值秒/步','上轮累计分钟','本轮累计分钟'],phase_table)}
<p>上一轮初始 Skill 准备/生成平均 {sums['previous']['skill_initial_mean_seconds']:.2f} 秒/步，本轮为 0；这部分已包含在 gen 中，不能再次相加。验证一行使用所有 {count} 步作分母。</p>
<h2>普通训练步与验证步分别比较</h2>{table(['类型','上轮平均秒','本轮平均秒','本轮/上轮'],kind_table)}
<p>单次周期验证平均：上轮 {sums['previous']['testing']['active_mean_seconds']:.2f} 秒，本轮 {sums['current']['testing']['active_mean_seconds']:.2f} 秒；各 {sums['current']['testing']['active_steps']} 次。训练前第 0 步验证：上轮 {initial['previous']:.2f} 秒，本轮 {initial['current']:.2f} 秒，未计入上表。</p>
<h2>每十步区间</h2>{table(['步数区间','上轮分钟/步','本轮分钟/步','本轮/上轮','上轮生成秒/步','本轮生成秒/步'],window_table)}
<h2>耗时分布</h2>{table(['阶段','上轮中位数','上轮P90','上轮最小','上轮最大','本轮中位数','本轮P90','本轮最小','本轮最大'],distributions)}
<p>此处分布与 P90 包含非验证步的验证耗时 0。P90 使用线性插值，并非置信区间。</p>
<h2>输出长度与更新计算量</h2>
{table(['指标','上一轮','本轮'],[
['逐步平均响应长度的均值',f"{sums['previous']['response_length_mean']:.2f} token",f"{sums['current']['response_length_mean']:.2f} token"],
['逐步响应截断率的均值',f"{100*sums['previous']['response_clip_rate_step_mean']:.3f}%",f"{100*sums['current']['response_clip_rate_step_mean']:.3f}%"],
['出现至少一个 512-token 响应的步数',sums['previous']['steps_with_response_max_512'],sums['current']['steps_with_response_max_512']],
['平均环境交互轮数',f"{sums['previous']['episode_length_mean']:.2f}",f"{sums['current']['episode_length_mean']:.2f}"],
['平均更新 token（提示+响应）',f"{sums['previous']['update_tokens_mean']:.0f}",f"{sums['current']['update_tokens_mean']:.0f}"],
['更新耗时/有效 token（加权）',f"{sums['previous']['update_ms_per_token_weighted']:.5f} ms",f"{sums['current']['update_ms_per_token_weighted']:.5f} ms"]])}
<p>日志能够确认长输出更早、更频繁出现；并未保存本轮所有训练响应的完整正文，因此不能仅凭长度指标断定其具体内容。响应统计只覆盖进入训练批次的有效 turn，而生成计时还包含环境交互与整批等待。不能把它直接当作纯 GPU 解码基准。</p>
<h2>Checkpoint 与实际墙钟时间</h2>
<p>上一轮 checkpoint 保存参考：{html.escape(json.dumps(checkpoint_reference,ensure_ascii=False))}（step: 秒）。{'本轮尚未完成第 50 步，暂无同一步的保存速度可比较。' if count<50 else '同一步 checkpoint 耗时已包含在逐步数据中。'}</p>
<p>第 1 步开始至第 {count} 步结束的实际墙钟时间：上轮 {sums['previous']['step_1_to_cutoff_wall_seconds']/3600:.3f} 小时，本轮 {sums['current']['step_1_to_cutoff_wall_seconds']/3600:.3f} 小时。步骤计时以外的日志、数据迭代等间隙分别为 {sums['previous']['outside_step_timer_seconds']:.2f} 秒、{sums['current']['outside_step_timer_seconds']:.2f} 秒。未包含模型启动与第 0 步验证。</p>
<h2>逐步完整阶段耗时</h2><p>可按步数范围和类型筛选。全字段与响应长度见 CSV。</p>
<label>开始 <input id="lo" type="number" min="1" max="{count}" value="1"></label><label>结束 <input id="hi" type="number" min="1" max="{count}" value="{count}"></label>
<label><input type="checkbox" id="valonly">仅验证步</label><span id="selected"></span>
{table(detail_headers,details,'detail')}
<h2>核验与解释边界</h2><p>所有阶段都与独立 phases.jsonl 的 begin/end 时间交叉检查，两轮最大差值分别为 {crosschecks['previous']['largest_trace_vs_log_difference_seconds']:.4f} 秒、{crosschecks['current']['largest_trace_vs_log_difference_seconds']:.4f} 秒。控制台耗时按毫秒舍入，少量残差归入其他开销。</p>
<p>两轮对应步数不是完全相同的生成轨迹：Skill 条件及训练进展会改变采样输出。对比说明实际运行耗时差异，不足以单独证明关闭 Skill 在所有随机种子下都会产生相同减速。训练目标、提示词、步数等均未因本报告修改。</p>
<script>function filter(){{let lo=+document.querySelector('#lo').value,hi=+document.querySelector('#hi').value,v=document.querySelector('#valonly').checked,n=0;document.querySelectorAll('#detail tbody tr').forEach(r=>{{let s=+r.cells[0].textContent,show=s>=lo&&s<=hi&&(!v||s%5===0);r.hidden=!show;if(show)n++;}});document.querySelector('#selected').textContent=' 显示 '+n+' 步';}}['lo','hi','valonly'].forEach(id=>document.getElementById(id).addEventListener('input',filter));filter();</script></html>'''
    (output / 'report.html').write_text(body, encoding='utf-8')
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
    (output / 'sha256.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (ROOT / 'local_assets/setup/latest-alfworld-step-timing.json').write_text(json.dumps({'project_directory': str(project), 'physical_directory': str(output), 'matched_steps': [1, count]}, indent=2) + '\n')
    print(json.dumps({'project_directory': str(project), 'matched_steps': [1, count], 'summary': sums,
                      'windows': [{'start': w['start'], 'end': w['end'], 'previous_seconds': w['previous']['step']['mean_seconds'], 'current_seconds': w['current']['step']['mean_seconds']} for w in windows],
                      'phase_change_seconds_per_step': report['phase_change_seconds_per_step'],
                      'initial_validation_seconds': initial, 'previous_checkpoint_save_reference_seconds': checkpoint_reference,
                      'trace_crosschecks': crosschecks}, ensure_ascii=False))


if __name__ == '__main__':
    main()
