"""V3-E. Fresh pinned lmms-eval scoring and video-clustered paired estimates."""
from .v3_contract import (SUITES, dispatch_counts, digest, identity, require, positive,
                          reference, study, t, p)
from time import perf_counter,sleep


def paired(rows, arm, review, development):
    """Resample media once per draw across all suites, keeping questions together."""
    import numpy as np
    keys = ['pooled',*SUITES]
    media = sorted({r['media'] for r in rows})
    index = {k:i for i,k in enumerate(media)}
    total = np.zeros((len(media),len(keys)),dtype=np.int64)
    diff = np.zeros_like(total)
    result = {}
    for r in rows:
        i = index[r['media']]
        j = keys.index(r['suite'])
        total[i,[0,j]] += 1
        diff[i,[0,j]] += r['bf16']['correct']-r[arm]['correct']
    draws = []
    if development:
        rng = np.random.RandomState(42)
        for _ in range(100):
            weights = rng.multinomial(len(media),[1/len(media)]*len(media),size=100)
            counts = weights@total
            draws.append(100*(weights@diff)/np.where(counts,counts,np.nan))
        draws = np.concatenate(draws)
    for j,key in enumerate(keys):
        group = [r for r in rows if j==0 or r['suite']==key]
        acc = {a:100*sum(r[a]['correct'] for r in group)/len(group) for a in ('bf16',arm)}
        item = dict(count=len(group),clusters=int((total[:,j]>0).sum()),accuracy=acc,
                    loss_pp=acc['bf16']-acc[arm],
                    lost=sum(r['bf16']['correct']>r[arm]['correct'] for r in group),
                    gained=sum(r['bf16']['correct']<r[arm]['correct'] for r in group))
        if development:
            available = draws[:,j][np.isfinite(draws[:,j])]
            item.update(missing=10000-len(available),ci95=np.percentile(available,[2.5,97.5]).tolist())
        result[key] = item
    result['macro'] = {a:sum(result[k]['accuracy'][a] for k in SUITES)/len(SUITES) for a in ('bf16',arm)}
    result['cutoffs'] = {a:sum(r[a]['cutoff'] for r in rows) for a in ('bf16',arm)}
    verdict = 'pilot_only'
    if development:
        limits = dict(pooled=review['pooled_pp'],**review['priority_pp'])
        verdict = 'inconclusive'
        if not any(result['cutoffs'].values()) and all(result[k]['clusters']>1 and not result[k]['missing']
                                                        for k in limits):
            if all(result[k]['ci95'][1]<=v for k,v in limits.items()):
                verdict = 'within_limits'
            elif any(result[k]['ci95'][0]>v for k,v in limits.items()):
                verdict = 'confirm_deficit_on_holdout'
    return dict(result,verdict=verdict)


def validate(data,arms,review,limit):
    require(set(data)=={'scope','cells'} and data['scope'] in ('pilot','development'),
            'Unknown quality study')
    full = data['scope']=='development'
    rows = {}
    for (arm,suite),cell in zip(((a,s) for a in arms for s in SUITES),data['cells'],strict=True):
        require(set(cell)=={'arm','suite','seconds','rows'} and cell['arm']==arm
                and cell['suite']==suite and positive(cell['seconds'])
                and len(cell['rows'])==(SUITES[suite] if full else 1),'Incomplete scoring cell')
        for i,r in enumerate(cell['rows']):
            require(set(r)=={'media','question','input','correct','steps','cutoff','prompt','peak','dispatch'}
                    and all(identity(r[k]) for k in ('media','question','input'))
                    and type(r['correct']) is int and r['correct'] in (0,1)
                    and type(r['steps']) is int and 1<=r['steps']<=256
                    and type(r['cutoff']) is bool and (not r['cutoff'] or r['steps']==256)
                    and 0<r['peak']<=limit and type(r['prompt']) is int and 0<r['prompt']<=131072-256
                    and r['dispatch']==({} if arm=='bf16' else dispatch_counts(r['prompt'],r['steps'])),
                    'Invalid scoring telemetry')
            key = suite,i
            base = dict(suite=suite,**{k:r[k] for k in ('media','question','input','prompt')})
            row = rows.setdefault(key,dict(base))
            require(all(row[k]==v for k,v in base.items()),'Unpaired input')
            row[arm] = r
    values = list(rows.values())
    require(len({(r['suite'],r['question']) for r in values})==len(values),'Duplicate question')
    timing = {v['identity'] for v in reference()[1][3]['data']['inputs']}
    return dict(scope=data['scope'],count=len(values),timing_overlap=sum(r['input'] in timing for r in values),
                mean_tokens={a:sum(r[a]['steps'] for r in values)/len(values) for a in arms},
                candidates={a:paired(values,a,review,full) for a in arms[1:]})


def cell(trial,suite,size,folder):
    from types import SimpleNamespace
    import torch
    from lmms_eval import evaluator
    from lmms_eval.api.model import lmms as LmmsModel
    from lmms_eval.tasks import TaskManager
    from evaluation.protocols import postquant_video_worker as w,video_pipeline
    from evaluation.protocols.video_representative import load_videommmu_scorers
    from evaluation.protocols.video_trial_inputs import ordered,prepare
    from experiments.native_ptq.worker import counts,delta
    from experiments.video_inference_optimization import adaptive

    lmms = w.configure_tasks()
    suite_rows,docs = trial.suites[suite]
    model,audit,processor,producer = trial.worker
    cpu,gpu,ahead = adaptive.split(trial.pipeline.execution)
    rows = []
    start = perf_counter()
    folder.mkdir()
    class Adapter(LmmsModel):
        def loglikelihood(self,requests):
            raise NotImplementedError

        def generate_until_multi_round(self,requests):
            raise NotImplementedError

        def generate_until(self,requests):
            answers = []
            def build(i,req,stop):
                prompt,_,_,doc_id,_,_ = req.args
                require(doc_id==i and prompt==suite_rows[i]['prompt'],'Prompt/order drift')
                return prepare(producer,suite_rows[i],trial.policy,'baseline',cpu,stop,witness=True)

            def consume(i,req,mode,value,wait):
                inputs,_,_,witness = value
                require(witness['media']==trial.media[suite,i],'Development media drift')
                torch.cuda.reset_peak_memory_stats()
                before = counts(audit) if trial.route=='ptq' else None
                ids,trace = video_pipeline._generate(model,inputs.to('cuda:0'),'baseline',
                    trial.policy['feature_reduction'],gpu,cap=256,fixed=False,limit=trial.limit)
                steps = ids.numel()
                eos = model.generation_config.eos_token_id
                tokens = ids[0].tolist()
                require(eos not in tokens[:-1] and (steps==256 or tokens[-1]==eos),'EOS drift')
                calls = delta(audit,before) if before is not None else {}
                n = inputs['input_ids'].numel()
                require(not before or calls==dispatch_counts(n,steps),'PTQ coverage drift')
                raw = processor.tokenizer.decode(ids[0],skip_special_tokens=True)
                answers.append(raw)
                rows.append(dict(media=witness['media'],question=p.digest(suite_rows[i]['id']),
                    input=p.digest(witness),steps=steps,cutoff=tokens[-1]!=eos,prompt=n,
                    peak=torch.cuda.max_memory_allocated(),dispatch=calls))
                t.write(folder/f'prediction-{i}.json',dict(raw=raw,trace=trace['trace_identity']))
                if (i+1)%10==0:
                    print(trial.arm,suite,i+1,'/',size,flush=True)

            ordered(requests,build,consume,ahead=ahead,first=len(rows))
            return answers

    with lmms.video_no_network():
        task = lmms.video_task(suite,trial.policy,docs[:size])
        result = evaluator.simple_evaluate(model=Adapter(),tasks=[task],
            task_manager=TaskManager(model_name='qwen3_vl'),batch_size=1,num_fewshot=0,
            limit=None,bootstrap_iters=0,log_samples=True,random_seed=42,numpy_random_seed=42,
            torch_random_seed=42,fewshot_random_seed=42,
            cli_args=SimpleNamespace(output_path=str(folder),process_with_media=False))
    samples = result.pop('samples')[lmms.VIDEO_TASKS[suite][0]]
    validated = lmms.validate_result(result,samples,suite,None,lmms.VIDEO_TASKS)
    helpers = load_videommmu_scorers(lmms.SOURCE/'lmms_eval/tasks/videommmu/utils.py') if suite.startswith('videommmu') else None
    score = w.weighted_result(suite,samples,[dict(expansion_weight=1.)]*size,size,helpers)
    require(validated['count']==len(rows)==size and
            abs(validated['score_percent']-score['sample_accuracy_percent'])<=.00051,'Scorer disagreement')
    for row,correct in zip(rows,score['correctness_by_doc'],strict=True):
        require(correct in (0,1),'Missing binary correctness')
        row['correct'] = int(correct)
    return dict(arm=trial.arm,suite=suite,seconds=perf_counter()-start,rows=rows)


def evaluate(trial,arms,review,save):
    from experiments.native_ptq.run import publish
    for scope in ('pilot','development'):
        data = dict(scope=scope,cells=[])
        for arm in arms:
            trial.load_arm(arm)
            with trial.context():
                for suite,n in SUITES.items():
                    print(scope,arm,suite,flush=True)
                    data['cells'].append(cell(trial,suite,1 if scope=='pilot' else n,
                                              trial.root/f'{scope}-{arm}-{suite}'))
        summary = validate(data,arms,review,trial.limit)
        save(scope,data)
        if scope=='pilot':
            if review['quality']!='development' or any(any(x['cutoffs'].values())
                                                        for x in summary['candidates'].values()):
                return
            projected = sum(c['seconds']*SUITES[c['suite']] for c in data['cells'])
            publish(trial.root/'review.json',dict(arms=arms,projected_hours=projected/3600))
            while not (trial.root/'continue.json').exists():
                sleep(.5)
            if p.read(trial.root/'continue.json') != {'approved':True}:
                return

