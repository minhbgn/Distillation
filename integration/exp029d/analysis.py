"""EXP-029D offline replay. Validate the selected ratio at every block and on resume."""
import math
import re

from integration.exp029.analysis import fields, number, GIB
from integration.exp029.adapter import dispatch
from integration.exp029.contract import (GPUS, LAYERS, PROBES, digest, lc, population, require, schedule)

from .protocol import ROUNDS, ARMS, CHECKS, controls, corresponding, bc, retention

PHASES = ('vision', 'staging', 'prefill', 'decode')


def pruned(name, steps, arm, raters, ranks, ratio):
    case = population()[name]
    n, text = case['original_input_visual_tokens'], case['input_text_tokens']
    require(type(raters) is int and 0 < raters <= text and len(ranks) == 3, 'Invalid rater count or stages')
    layers, retained = [n]*28, []
    for layer, rank in zip(LAYERS, ranks, strict=True):
        require(type(rank) is int and 0 <= rank <= min(n, raters), 'Invalid priority rank')
        dropped = min(n-1, math.floor((1-retention(ratio))*(n-rank)))
        recycled = min(dropped, math.floor(.3*dropped)+1)
        n = n-dropped+min(recycled, math.floor(.1*recycled)+1)
        retained.append(n)
        layers[layer+1:] = [n]*(27-layer)
    lengths = [v+text for v in layers]
    return dict(visual=layers[0], text=text, retained=retained,
                calls=dispatch(arm, lengths, raters, steps),
                kv_bytes=4096*sum(x+steps-1 for x in lengths),
                cache=digest([[x+i for x in lengths] for i in range(steps)]))


def check_probe(r, name, ratio, limit):
    fields(r, 'case retention input output peak visual text calls cache kv_bytes model vision staging '
              'prefill decode selector raters ranks retained lineage')
    expected = pruned(name, 2, 'A', r['raters'], r['ranks'], ratio)
    require(r['case'] == name and r['retention'] == ratio and 0 < r['peak'] <= limit
            and r['input'] == controls()['bc', 'A'][name]['input']
            and lc.identity(r['output']) and lc.identity(r['lineage'])
            and all(number(r[k]) for k in (*PHASES, 'model', 'selector'))
            and 0 < r['model'] and r['selector'] <= r['prefill']
            and all(r[k] == v for k, v in expected.items()), 'Invalid paired probe')
    previous = corresponding('A', ratio)
    if previous:
        prior = previous[name]
        require(prior['steps'] == 2 and all(prior[k] == r[k] for k in ('lineage', 'cache', 'output', 'kv_bytes')),
                'Probe diverged from the original selection, cache or tokens')


def check_row(r, name, fixed, arm, limit, ratio):
    fields(r, 'case input output steps stop peak reserved visual text kv_bytes cache calls '
              'wait cpu vision staging prefill decode model ttft request raters ranks retained selector lineage '
              'prep transfer output_text')
    fields(r['prep'], 'media probe geometry reopen decode resize stack processor total')
    require(all(number(x) for x in r['prep'].values()) and r['cpu'] == r['prep']['total']
            and number(r['transfer']) and number(r['output_text'])
            and r['input'] == controls()['bc', 'A'][name]['input'], 'Preparation or input drift')
    steps = r['steps']
    require(r['case'] == name and lc.identity(r['input']) and lc.identity(r['output'])
            and type(steps) is int and 1 <= steps <= 256
            and ((steps == fixed and r['stop'] == 'fixed') if fixed else
                 (r['stop'] == 'eos' or (steps == 256 and r['stop'] == 'cap'))), 'Input or stopping drift')
    require(all(number(r[k]) for k in (*PHASES, 'model', 'wait', 'cpu', 'ttft', 'request', 'peak', 'reserved'))
            and 0 < r['ttft'] <= r['request'] and 0 < r['peak'] <= r['reserved'] <= limit
            and min(r['vision'], r['prefill']) > 0 and sum(r[k] for k in PHASES) <= r['model']+.00001
            and 0 < r['model'] <= r['request']-r['wait']+.001, 'Invalid model or request timer')
    require(lc.identity(r['lineage']) and number(r['selector']) and r['selector'] <= r['prefill'],
            'Invalid selection trace')
    expected = pruned(name, steps, arm, r['raters'], r['ranks'], ratio)
    require(all(r[k] == v for k, v in expected.items()), 'KV, retention or dispatch drift')


def check_header(h, gpu, arm, uuid, limit, expected, ratio):
    fields(h, 'gpu uuid arm load inputs checks warmup pilot')
    require((h['gpu'], h['arm'], h['uuid']) == (gpu, arm, uuid)
            and number(h['load']) and h['load'] > 0 and number(h['warmup']) and h['warmup'] > 0
            and h['inputs'] == expected, 'Worker or Q2 witness drift')
    tests = [(name, value) for name in CHECKS for value in (bc.RATIO, ratio)] if (
        gpu == '2' and arm == 'A') else []
    for record, (name, value) in zip(h['pilot'], tests, strict=True):
        check_probe(record, name, value, limit)
    for c, name in zip(h['checks'], PROBES, strict=True):
        fields(c, 'case peak errors calls cache raters ranks retained lineage kv_bytes')
        ref = pruned(name, 2, arm, c['raters'], c['ranks'], ratio)
        require(lc.identity(c['lineage']) and c['kv_bytes'] == ref['kv_bytes']
                and c['retained'] == ref['retained'], 'Selector gate drift')
        require(c['case'] == name and 0 < c['peak'] <= limit and c['errors'] == [0, 0]
                and c['cache'] == ref['cache'] and c['calls'] == ref['calls'], 'Parity gate failed')


def check_pair(pair, index, offset, limit, inputs, ratio):
    for j, (w, arm) in enumerate(zip(pair, ROUNDS[index], strict=True)):
        names, fixed = schedule(j)[offset]
        fields(w, 'start seconds cpu_seconds drain fixed rows')
        require(number(w['drain']) and w['drain'] <= w['seconds'], 'Bad CUDA drain')
        require(w['fixed'] == fixed and all(number(w[k]) and w[k] > 0
                for k in ('start','seconds','cpu_seconds')), 'Bad suite clock')
        for row, name in zip(w['rows'], names, strict=True):
            check_row(row, name, fixed, arm, limit, ratio)
            require(inputs.setdefault(name, row['input']) == row['input'], 'Unpaired processor tensors')
        require(sum(r['request'] for r in w['rows']) <= w['seconds']+.001, 'Inconsistent window duration')
    require(max(w['start'] for w in pair) < min(w['start']+w['seconds'] for w in pair),
            'Concurrent windows did not overlap')


def replay(state, spec, *, complete=True):
    fields(state, 'spec reviewed commits devices attempts')
    require(state['spec'] == spec and state['reviewed'] == digest(spec), 'Protocol or source drift')
    commits, devices = state['commits'], state['devices']
    fields(commits, 'Distillation GRACE LLMC')
    require(all(re.fullmatch('[0-9a-f]{40}', v) for v in commits.values())
            and all(commits[k] == v for k, v in spec['pins'].items())
            and set(devices) == set(GPUS) and len(set(devices.values())) == 2
            and all(map(lc.identity, devices.values())), 'Wrong checkout or GPU assignment')
    rounds, arms = ROUNDS, ARMS
    ratio = retention(spec['selector']['retention'])
    require(devices == spec['devices'], 'Device assignment differs from EXP-029C')
    require(spec['rounds'] == list(rounds) and spec['score_sets'] == list(arms)
            and spec['half_by_gpu'] == {'2': 0, '4': 1}, 'Deployment schedule drift')
    index, offset, elapsed = 0, 0, 0.
    passes = [[[], []] for _ in rounds]
    inputs = {}
    limit = spec['device']['limit']
    for a in state['attempts']:
        fields(a, 'round offset elapsed outcome status host device samples headers pairs')
        require(index < len(rounds) and (a['round'], a['offset']) == (index, offset)
                and a['outcome'] in ('ok','interrupt','timeout') and number(a['elapsed'])
                and a['elapsed'] > 0, 'Broken resume history')
        elapsed += a['elapsed']
        require(elapsed <= spec['seconds_per_gpu'], 'Budget exhausted')
        success = a['outcome'] == 'ok'
        for k in ('host', 'device', 'samples', 'status'):
            require(len(a[k]) == 2 and all(type(v) is int or v is None and k == 'status' for v in a[k]),
                    'Missing supervision')
        require(all(0 <= x <= 48*GIB for x in a['host']) and all(0 <= x < limit for x in a['device']),
                'Resource limit violation')
        if success or a['pairs']:
            require(min(a['host']+a['device']+a['samples']) > 0, 'No device or memory observation')
            for gpu, arm, h in zip(GPUS, rounds[index], a['headers'], strict=True):
                check_header(h, gpu, arm, devices[gpu], limit, spec['inputs'], ratio)
        else:
            require(a['headers'] == [], 'Unbound checks')
        end = 0
        for pair in a['pairs']:
            check_pair(pair, index, offset, limit, inputs, ratio)
            require(min(w['start'] for w in pair) >= end, 'Overlapping suite windows')
            end = max(w['start']+w['seconds'] for w in pair)
            for dest, window in zip(passes[index], pair, strict=True):
                dest.append(window)
            offset += 1
        if a['pairs']:
            require(end - min(w['start'] for w in a['pairs'][0]) <= a['elapsed'], 'Impossible elapsed time')
        require(success == (offset == len(schedule(0))), 'Partial pass or missing worker exit')
        if success:
            require(a['status'] == [0, 0] and a['pairs'], 'Failed worker')
            index, offset = index+1, 0
    if complete:
        require(index == len(rounds) and len(inputs) == 850, 'Need all scheduled rounds and 850 inputs')
    return passes, index, offset, elapsed
