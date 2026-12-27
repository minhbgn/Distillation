"""V3-D. One approved media ledger and one pass over frozen SFT activations."""
from pathlib import Path
from threading import Event
from time import perf_counter
import os
import subprocess

from .v3_contract import HERE, SUITES, digest, identity, lc, p, require, sha, t


def validate(data):
    require(set(data) == {'source','seed','rows','confirmation'} and data['seed']==42
            and identity(data['source']) and data['confirmation']
            and all(map(identity,data['confirmation'])), 'Incomplete calibration ledger')
    rows = data['rows']
    require(len(rows)==128 and [r['kind'] for r in rows]==['image']*64+['video']*64,
            'Expected 64 images then 64 videos')
    for row in rows:
        require(set(row)=={'kind','path','media','prompt'} and identity(row['media'])
                and Path(row['path']).is_absolute() and isinstance(row['prompt'],str)
                and row['prompt'].strip(), 'Bad calibration record')
    ids = {r['media'] for r in rows}
    require(len(ids)==128 and ids.isdisjoint(data['confirmation']),'Duplicate or held-out media')
    return ids


def development(frozen):
    from evaluation.protocols.postquant_video_worker import resolved_rows,rendered_rows
    from evaluation.protocols.video_protocol import local_video
    seen,media,suites = {},{},{}
    for suite,n in SUITES.items():
        rows,_ = resolved_rows(suite,frozen['videos'][suite])
        rendered,docs = rendered_rows(suite,rows,frozen['policy'])
        require(len(rendered)==n and [p.digest(r['prompt']) for r in rendered]
                ==frozen['video_prompt_hashes'][suite], 'Development sample drift')
        suites[suite] = rendered,docs
        for i,row in enumerate(rendered):
            key = digest(row['asset'])
            if key not in seen:
                with local_video(row['asset']) as path:
                    seen[key] = sha(Path(path))
            media[suite,i] = seen[key]
    return suites,media


def collect(trial,data):
    import torch
    from PIL import Image
    from experiments.native_ptq import calibration
    from experiments.video_inference_optimization import adaptive as a
    from evaluation.protocols.video_trial_inputs import prepare
    from evaluation.protocols.video_trial_runtime import generate,device_features,dense
    from evaluation.protocols.token_reduction_runtime import prepare_features

    ids = validate(data)
    trial.suites,trial.media = development(trial.frozen)
    dev = set(trial.media.values())
    require(ids.isdisjoint(dev) and dev.isdisjoint(data['confirmation']),'Development overlap')
    model,_,processor,_ = trial.worker
    cpu,gpu,_ = a.split(trial.pipeline.execution)
    ledger = []
    with calibration.collect(model) as peaks:
        for i,row in enumerate(data['rows']):
            path = Path(row['path'])
            require(sha(path)==row['media'],'Media digest mismatch')
            if row['kind']=='image':
                message = [{'role':'user','content':[{'type':'image'},{'type':'text','text':row['prompt']}]}]
                text = processor.apply_chat_template(message,tokenize=False,add_generation_prompt=True)
                with Image.open(path) as image:
                    inputs = processor(text=[text],images=[image.convert('RGB')],padding=False,
                        truncation=False,images_kwargs={'min_pixels':4096,'max_pixels':589824},
                        return_tensors='pt').to('cuda:0')
                size = int((inputs['input_ids']==model.config.image_token_id).sum())
                require(0<size<=576 and inputs['input_ids'].numel()+256<=131072,'Image geometry')
                features = device_features(model,prepare_features(model,inputs),1)
                dense(model,features,1,set(),True,gpu)
                del features
            else:
                sample = dict(prompt=row['prompt'],asset={'path':str(path)})
                inputs,_,_,_ = prepare(processor,sample,trial.policy,'baseline',cpu,Event())
                inputs = inputs.to('cuda:0')
                size = int((inputs['input_ids']==model.config.video_token_id).sum())
                require(size>0,'Missing video')
                generate(model,inputs,'baseline',trial.policy['feature_reduction'],gpu,cap=1,
                         fixed=True,limit=trial.limit)
            ledger.append([row['media'],size,inputs['input_ids'].numel()])
            del inputs
            if (i+1)%8==0:
                print(f'Calibration {i+1}/128',flush=True)
    result = dict(bf16=p.digest(trial.frozen['bf16_identity']),seed=42,
                  preprocessing=digest([trial.pipeline.receipt(),data['source'],ledger]),
                  excluded=sorted(dev.union(data['confirmation'])),images=[r[0] for r in ledger[:64]],
                  videos=[r[0] for r in ledger[64:]],maxima=[x.cpu().tolist() for x in peaks])
    calibration.receipt(result)
    t.write(trial.root/'statistics.json',result)
    return result


def llmc_export(trial,stats,interpreter):
    import torch
    from safetensors.torch import save_file,load_file
    from experiments.native_ptq import calibration
    from experiments.packed_w8_speed.backend import projections

    model = trial.worker[0]
    modules = projections(model)
    groups = list(calibration.groups(model))
    folder = trial.root/'llmc'
    folder.mkdir()
    for i in range(28):
        block = {f'w{k}':m.weight.detach().cpu().contiguous() for k,m in enumerate(modules[7*i:7*i+7])}
        for j in range(2):
            norm,consumers = groups[2*i+j]
            expected = (0,1,2) if j==0 else (4,5)
            require('RMSNorm' in type(norm).__name__ and getattr(norm,'bias',None) is None
                    and consumers==[modules[7*i+k] for k in expected], 'Qwen RMSNorm consumer drift')
            block[f'n{j}'] = norm.weight.detach().cpu()
            block[f'x{j}'] = torch.tensor(stats['maxima'][2*i+j],dtype=torch.float32)
        save_file(block,str(folder/f'input-{i}.safetensors'))
    subprocess.run([str(interpreter),'-B',str(HERE/'v3_export.py'),str(folder)],check=True,
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',PYTHONPATH=''))
    env = lc.read(folder/'export.json')
    packed,norms,hashes = [],[],[]
    max_error = 0.
    for i in range(28):
        path = folder/f'output-{i}.safetensors'
        hashes.append(sha(path))
        out = load_file(str(path))
        for j in range(2):
            norm,consumers = groups[2*i+j]
            d,n = out[f'd{j}'],out[f'n{j}']
            before = norm.weight.detach().cpu()
            require(torch.equal(n,before/d) and torch.isfinite(n).all() and (d>0).all(),
                    'Invalid toolkit norm fold')
            norms.append(n)
            for m in consumers:
                w = m.weight.detach().cpu()
                err = (w.float()*before.float()-(w*d).float()*n.float()).abs().amax().item()
                max_error = max(max_error,err)
        for j,m in enumerate(modules[7*i:7*i+7]):
            q,s = out[f'q{j}'],out[f's{j}']
            require(q.dtype==torch.int8 and q.shape==m.weight.shape and s.dtype==torch.float32
                    and s.shape==(m.out_features,) and torch.isfinite(s).all() and (s>0).all(),
                    'Invalid LLMC export')
            packed.append((q,s,None if m.bias is None else m.bias.detach().cpu()))
    require(len(norms)==56 and len(packed)==196,'Incomplete toolkit export')
    trial.exports['llmc'] = packed,norms
    return dict(pack=digest(hashes),fold_error=max_error,environment=env['package_digest'])


def fit(trial,spec,args):
    from experiments.native_ptq import backend,calibration
    review = spec['review']
    require(sha(args.calibration)==review['calibration'] and sha(args.export_python)==review['export_python'],
            'Calibration inputs changed')
    start = perf_counter()
    stats = collect(trial,lc.read(args.calibration))
    info = calibration.receipt(stats)
    calibration.validate(info,trial.plan['init']['model_identities']['bf16'])
    elapsed = perf_counter()-start
    native = llmc_export(trial,stats,args.export_python)
    model = trial.worker[0]
    norms = calibration.fold(model,stats)
    buffers,pack = backend.pack(model,norms)
    trial.exports['sq'] = buffers,norms
    return dict(receipt=info,seconds=elapsed,export_seconds=perf_counter()-start-elapsed,
                sq=pack,llmc=native,folds=len(norms),products=len(buffers))

