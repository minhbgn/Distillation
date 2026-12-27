"""Replay curated V3 evidence locally, independently of the GPU and private assets."""
from .v3_contract import (ARMS, ROWS, contract, digest, identity, lc, numeric, positive,
                          reference, require, runtime, sha, study, t, winner)
from . import v3_quality


def check_screen(data):
    require(set(data)=={'controls','rows','launches','triton'} and len(data['triton'])>=4
            and all(map(identity,data['triton'])) and all(map(identity,data['launches'].values())),
            'Kernel proof missing')
    for m in ROWS:
        for k,n in lc.SHAPES:
            require(any(f'{m}-{k}x{n}-{bias}' in data['launches'] for bias in (0,1)),
                    'Missing signed CUTLASS launch')
    for arm in ('bf16','fast'):
        for m,row in zip(ROWS,data['controls'][arm],strict=True):
            require(row['rows']==m and row['finite'] is True,'Invalid control')
            study.timing(row['ms'])
    fast = study.timing(data['controls']['fast'][0]['ms'])
    full = []
    for (m,i),row in zip(((m,i) for m in ROWS for i in (0,1)),data['rows'],strict=True):
        require((row['m'],row['order'])==(m,i) and set(row['ms'])==
                {'triton','cutlass','native','triton_dot','cutlass_dot'},'Operator coverage drift')
        ms = {k:28*study.timing(v) for k,v in row['ms'].items()}
        if m==512:
            full.append(dict(ms,fast=28*fast,bf16=28*study.timing(data['controls']['bf16'][0]['ms'])))
    return full


def replay(spec,stages,limit,approved=False):
    phase,arms = spec['phase'],spec['arms']
    queue = iter(stages)
    def take(kind):
        r = next(queue,None)
        require(r and set(r)=={'stage','elapsed','data'} and r['stage']==kind
                and positive(r['elapsed']),f'Missing or invalid {kind}')
        return r['data']

    rtn = take('rtn')
    require(rtn['pack']==spec['packed'] and positive(rtn['seconds']),'RTN export drift')
    decision = dict(qualified=[],quality=None)
    if phase=='abc':
        full = check_screen(take('screen'))
        decision['full_ms'] = full
        if any(x['cutlass']>=x['fast'] for x in full):
            require(next(queue,None) is None,'Timing after screen stop')
            return dict(decision,outcome='screen_stop')
    else:
        info = take('calibration')
        receipt = info['receipt']
        require(receipt['bf16']==reference()[0]['device']['identities']['bf16']
                and receipt['images']==receipt['videos']==64 and receipt['alpha']==.5 and receipt['seed']==42
                and all(map(identity,[receipt['preprocessing'],receipt['statistics'],receipt['excluded'],
                                     info['sq'],info['llmc']['pack'],info['llmc']['environment']]))
                and info['folds']==56 and info['products']==196 and positive(info['seconds'])
                and positive(info['export_seconds']) and numeric([info['llmc']['fold_error']]),
                'Invalid calibrated export')
    hashes = {}
    for arm in arms[2:]:
        for case in study.base.PROBES:
            g = take('gate')
            short = case==study.base.PROBES[0]
            token = arm.split('_')[0],case
            value = g['trace'],g['layer_digest']
            ends = g['endpoints']
            expected = (study.base.prompt(case)+1)*28*(3*2048+6144) if short else 0
            require(ends['values']==expected and 0<=ends['low']+ends['high']<=expected
                    and numeric(ends.values()),'Input group coverage drift')
            require((g['arm'],g['case'])==(arm,case) and all(map(identity,value))
                    and hashes.setdefault(token,(value,ends))==(value,ends) and g['logits']==[0,0]
                    and g['layers']==(sum(study.expected_counts([case],[2])[k] for k in
                        ('full','tail','decode'))//7 if short else 0)
                    and g['dispatch']==study.expected_counts([case],[2])
                    and (positive(g['projection_us']) if phase=='abc' else g['projection_us'] is None),
                    'Probe, layer or cache mismatch')
    decision.update(runtime([take('round') for _ in range(2*len(arms))],phase,limit))
    decision['outcome'] = ('runtime_qualified' if decision['qualified'] else
                           'length_confounded' if decision['length_confounded'] else 'reject')
    if spec['scoring']:
        selected = ['bf16',*spec['qualified_rtn'],*winner(decision,'sq'),*winner(decision,'llmc')]
        if len(selected)>1:
            pilot = take('pilot')
            require(pilot['scope']=='pilot','Pilot missing')
            decision['pilot'] = v3_quality.validate(pilot,selected,spec['review'],limit)
            if approved:
                require(spec['review']['quality']=='development' and
                        not any(any(v['cutoffs'].values()) for v in decision['pilot']['candidates'].values()),
                        'Full run not eligible')
                full = take('development')
                require(full['scope']=='development','Development scoring absent')
                for a,b in zip(pilot['cells'],full['cells'],strict=True):
                    for key in ('media','input','question'):
                        require(a['rows'][0][key]==b['rows'][0][key],'Pilot identity drift')
                decision['quality'] = v3_quality.validate(full,selected,spec['review'],limit)
    require(next(queue,None) is None,'Unexpected stage')
    return decision


def render(state):
    spec = state['spec']
    lines = ['# EXP-025V3 · '+spec['phase'].upper(),'',
             f"Supervised {state['exit']['elapsed']/3600:.3f} h. Plan `{digest(spec)}`.",'']
    if state['failure']:
        return '\n'.join(lines+['Incomplete · '+state['failure'],''])
    d = state['decision']
    lines += ['**'+d['outcome']+'**. Qualified deployments · '+(', '.join(d['qualified']) or 'none'), '']
    for i,x in enumerate(d.get('full_ms',[]),1):
        lines.append(f"512-row group × 28, order {i} · "+' · '.join(f'{k} {v:.3f} ms' for k,v in sorted(x.items())))
    for i,table in enumerate(d.get('rounds',[]),1):
        lines += ['',f'## Order {i}','','| Arm | Wall s | vs BF16 | vs W8A16 | vs Triton | Saved GiB | Peak / reserved GiB | Fixed tok/s | Matched |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---|']
        arms = spec['arms']
        for arm in (arms if i==1 else arms[::-1]):
            r = table[arm]
            ratio = f"{r['vs_triton']:.5f}" if 'vs_triton' in r else '—'
            lines.append(f"| {arm} | {r['seconds']:.3f} | {r['vs_bf16']:.5f} | {r['vs_fast']:.5f} | "
                         f"{ratio} | {r['saved']:.4f} | {r['allocated']:.3f} / {r['reserved']:.3f} | "
                         f"{r['fixed_tokens_s']:.2f} | {r['matched']} |")
    lines += ['','## Quality','']
    if not d['quality']:
        lines.append('No development decision. '+('Pilot only.' if d.get('pilot') else 'Unscored.'))
    else:
        for arm,v in d['quality']['candidates'].items():
            lines += [f"**{arm}** · {v['verdict']} · loss in percentage points relative to BF16",'']
            for k in ('pooled',*v3_quality.SUITES):
                x = v[k]
                lines.append(f"- {k} · {x['loss_pp']:.2f} pp [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]"
                             f" · {x['lost']} lost, {x['gained']} gained")
    coverage = ('Ten timing requests per arm per order.' if d.get('rounds')
                else 'Projection screen only. No video throughput measured.')
    return '\n'.join(lines+['',coverage+' No training decision or held-out confirmation.',''])


def verify(folder):
    files = list(folder.iterdir())
    require(not folder.is_symlink() and len(files)<=32 and all(not f.is_symlink() and f.is_file()
            and f.stat().st_size<=8*2**20 for f in files) and sum(f.stat().st_size for f in files)<=16*2**20,
            'Unexpected bundle layout or size')
    state = lc.read(folder/'manifest.json')
    require(set(state['checkouts'])=={'Distillation','GRACE','LLMC'}
            and all(type(v['dirty']) is bool and len(v['source_commit'])==40
                    and all(ch in '0123456789abcdef' for ch in v['source_commit'])
                    for v in state['checkouts'].values()),'Missing checkout identities')
    spec = state['spec']
    require(spec==contract(spec['phase'],spec['binary'],spec['v0'],spec['minutes'],spec['review'],
                           spec['qualified_rtn']) and digest(spec)==state['reviewed'],'Source or plan drift')
    names = [f'stage-{i:03}.json' for i in range(len(state['files']))]
    require({f.name for f in files}=={'manifest.json','summary.md',*names}
            and state['files']=={n:sha(folder/n) for n in names},'Stage integrity failure')
    if state['failure'] is None:
        d,status = state['device'],state['exit']
        prior = reference()[0]['device']
        require(status['status']==0 and status['compute_samples']>0 and status['host_peak']<=48*t.GIB
                and 0<status['device_peak_sampled']<.9*d['total'] and positive(status['elapsed'])
                and d['limit']==min(36*t.GIB,int(.9*d['total'])) and d['environment']==prior['environment']
                and d['packages']==prior['packages'] and d['operators']['binary']==spec['binary']
                and identity(d['gpu_uuid_hash']) and d['identities']=={k:v for k,v in prior['identities'].items()
                if k!='preflight'},'Hardware, environment or resource drift')
        require(replay(spec,[lc.read(folder/n) for n in names],d['limit'],state['approved'])==state['decision'],
                'Decision mismatch')
    else:
        require(state['failure'] in ('worker','supervisor','interrupted','timeout','validation')
                and state['decision'] is None,'Invalid partial result')
    require((folder/'summary.md').read_text()==render(state),'Summary drift')
    return state

