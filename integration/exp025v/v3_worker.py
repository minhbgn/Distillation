"""Single supervised worker. Keep GRACE model loading, guards and windows unchanged."""
from .v3_contract import (reference, require, study, t, p, runtime, sources, digest, sha,
                          dispatch_counts, winner)
from . import v3_backend as backend
from .v3_evidence import check_screen
from contextlib import nullcontext
from time import perf_counter
import torch

from evaluation.protocols import video_pipeline as video
from evaluation.protocols.video_trial_runtime import generate
from evaluation.tests.check_video_trial import compare_tensors, trace_identity
from evaluation.tests.check_video_fastv_w8 import capture_logits
from experiments.native_ptq import worker as original, calibration
from experiments.native_ptq.run import publish
from experiments.packed_w8_speed import diagnostics
from experiments.video_inference_optimization import adaptive as a
from experiments.video_inference_optimization.adaptive_worker import log, setup


class Comparison(original.Study):
    def load_arm(self, arm):
        self.arm = arm
        self.route = arm if arm in ('bf16','fast') else 'ptq'
        if self.route == 'ptq':
            self.packed,self.norms = self.exports[arm.split('_')[0]]
        if arm=='llmc_cutlass':
            self.load('bf16')
            model,_,processor,producer = self.worker
            for (norm,_),weight in zip(calibration.groups(model),self.norms,strict=True):
                norm.weight.copy_(weight)
            self.worker = model,backend.install_toolkit(model,self.packed),processor,producer
        else:
            self.load(self.route)

    def context(self, mode='shared'):
        if self.route != 'ptq':
            return self.bind(self.route)
        return backend.bind(self.worker[0],self.choices,self.arm,mode)

    def check(self, arm, name):
        """Short independent integer oracle. Long independent conversion and cache check."""
        self.load_arm(arm)
        model,audit = self.worker[:2]
        short = name == study.base.PROBES[0]
        self.inputs(self.pipeline.name,[name])
        inputs = self.input(name)
        _,gpu,_ = a.split(self.pipeline.execution)

        def run(which, mode, profile=None):
            features = []
            with backend.bind(model,self.choices,which,mode), capture_logits(model) as logits, \
                    backend.layer_hashes(model,short and profile is None) as hashes, \
                    (diagnostics.trace_chunk(model,1 if short else study.base.prompt(name)//512,profile)
                     if profile is not None else nullcontext()):
                ids,trace = generate(model,inputs,'baseline',self.policy['feature_reduction'],gpu,
                                     cap=2,fixed=True,limit=self.limit,capture=features.append)
            require(len(features)==1 and ids.numel()==len(logits)==2, 'Incomplete two-step gate')
            key = trace_identity('baseline',trace,ids,gpu,a.controls()[name]['groups'])
            return key,(features[0],logits),hashes

        other = arm if arm == 'llmc_cutlass' else arm.replace('cutlass','triton')
        ref,expected,layers = run(other,'oracle' if short else 'independent')
        before = original.counts(audit)
        with backend.endpoints(model,arm,short) as endpoints:
            key,actual,hashes = run(arm,'shared')
        calls = original.delta(audit,before)
        diff = compare_tensors(expected,actual,'baseline',same_vision=True)
        require(key == ref and layers == hashes and max(diff['logits']) == 0
                and calls == study.expected_counts([name],[2]), 'PTQ gate disagreement')
        del expected,actual
        profile_us = None
        if arm.startswith('rtn_'):
            trace = {}
            require(run(arm,'shared',trace)[0] == key,'Profile changed output')
            profile_us = study.base.profile_us(trace,1 if short else study.base.prompt(name)//512)
        return dict(arm=arm,case=name,trace=key,layers=len(layers),layer_digest=digest(layers),
                    dispatch=calls,logits=diff['logits'],projection_us=profile_us,endpoints=endpoints)

    def round(self, number, arm):
        start = perf_counter()
        self.load_arm(arm)
        elapsed = perf_counter()-start
        with self.context():
            witnesses = [r for b in study.base.BLOCKS for r in
                         self.inputs(self.pipeline.name,self.plan['init']['queues'][b])]
            self.window(self.route,[self.plan['probes'][0]],2)
            windows = []
            for names,fixed in study.base.schedule(self.plan):
                result = self.window(self.route,names,fixed)
                windows.append(result)
                log(f"  {names[0]} fixed={fixed} {result['seconds']:.3f}s")
        return dict(number=number,arm=arm,load_seconds=elapsed,inputs=witnesses,windows=windows)

    def execute_v3(self, spec, args, save, signed):
        state,stages = reference()
        self.plan = state['plan']
        self.pipeline = video.restore(spec['pipeline'])
        self.choices = spec['tiles']
        require(all(v in study.CONFIGS for v in self.choices.values()),'Unsupported EXP-025 tile')
        self.exports = {}
        self.load_arm('bf16')
        start = perf_counter()
        buffers,pack = backend.ptq.pack(self.worker[0])
        require(pack == spec['packed'], 'RTN pack does not match EXP-025')
        self.exports['rtn'] = (buffers,[])
        save('rtn',dict(pack=pack,seconds=perf_counter()-start))
        if spec['phase'] == 'abc':
            name = study.base.PROBES[0]
            self.inputs(self.pipeline.name,[name])
            inputs = original.capture(self.worker[0],lambda:self.probe(name,self.input(name)))
            controls = {'bf16':original.groups(self.worker[0],inputs,self.plan)}
            self.load_arm('fast')
            with self.context():
                controls['fast'] = original.groups(self.worker[0],inputs,self.plan)
            self.load_arm('rtn_triton')
            screen = backend.screen(self.worker[0],inputs,self.choices,signed,self.root)
            data = dict(screen,controls=controls)
            save('screen',data)
            del inputs
            if any(x['cutlass']>=x['fast'] for x in check_screen(data)):
                return
        else:
            from .v3_calibration import fit
            save('calibration',fit(self,spec,args))
        arms = spec['arms']
        pairs = {}
        for arm in arms[2:]:
            for name in self.plan['probes']:
                log(f'Validating {arm} on {name}')
                gate = self.check(arm,name)
                save('gate',gate)
                evidence = gate['trace'],gate['layer_digest'],gate['endpoints']
                require(pairs.setdefault((arm.split('_')[0],name),evidence)==evidence,
                        'Mismatched paired probe before video timing')
        records = []
        for number,order in enumerate((arms,arms[::-1]),1):
            for arm in order:
                log(f'Order {number} · {arm}')
                row = self.round(number,arm)
                records.append(row)
                save('round',row)
        decision = runtime(records,spec['phase'],self.limit)
        log(f"Qualified in both orders {decision['qualified']}")
        if spec['scoring']:
            from .v3_quality import evaluate
            candidates = spec['qualified_rtn'] + winner(decision,'sq') + winner(decision,'llmc')
            if candidates:
                evaluate(self,['bf16',*candidates],spec['review'],save)


def execute(root,args,spec,uuid):
    from evaluation.tests.check_fastv_w8 import environment
    from evaluation.protocols.w8_parity_diagnostics import precision_settings
    from evaluation.protocols.video_fastv_contract import require_environment
    from experiments.native_ptq.run import reviewed_plan
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(42)
    state,_ = reference()
    require(reviewed_plan()==state['plan'] and sources()==spec['sources'],'Protocol or source drift')
    env = environment()
    require_environment(env,state['device']['environment'])
    require(torch.cuda.device_count()==1 and precision_settings()==p.read(p.SMOKE/'gate.json')['precision_settings'],
            'Expected one A100 and the W8 precision policy')
    total = torch.cuda.get_device_properties(0).total_memory
    limit = min(36*t.GIB,int(.9*total))
    torch.cuda.set_per_process_memory_fraction(limit/total,0)
    log('Checking signed CUDA extension and frozen controls')
    signed,op = backend.extension(args.binary,spec['binary'])
    frozen,rows = setup()
    ids = dict(policy=p.digest(frozen['policy']),videos=p.digest(frozen['videos']),
               bf16=p.digest(frozen['bf16_identity']),w8=p.digest(frozen['model_identity']),
               gate=frozen['policy']['w8_gate_sha256'])
    require(all(state['device']['identities'][k]==v for k,v in ids.items()),'Frozen controls changed')
    publish(root/'device.json',dict(gpu_uuid_hash=p.digest(uuid),environment=env,limit=limit,
            total=total,operators=op,identities=ids,packages=frozen['environment']['packages']))
    index = 0
    last = perf_counter()
    def save(kind,data):
        nonlocal index,last
        now = perf_counter()
        publish(root/f'stage-{index:03}.json',dict(stage=kind,data=data,elapsed=now-last))
        index += 1
        last = now
        log(f'[{index}] saved {kind}')
    Comparison(root,frozen,rows,limit).execute_v3(spec,args,save,signed)
    require(sources()==spec['sources'] and sha(args.binary)==spec['binary'],'Source drift during run')

