"""EXP-025V3. Offline plan/verify, two separately approved foreground launches."""
import argparse
from contextlib import ExitStack
from datetime import datetime,timezone
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import select
import shutil
import signal
import sys
import tempfile
import time

from .v3_contract import (GRACE, HERE, ROOT, LLMC, check_live_plan, contract, digest, lc, p, require, sha,
                          t, v0_receipt, winner)
from . import v3_calibration, v3_evidence
from evaluation.runners import run_video_trial as runner
from experiments.native_ptq.run import publish
from experiments.video_inference_optimization import parallel_workers as guards


def proposal(args):
    v0 = v0_receipt(args.v0)
    check_live_plan()
    binary = sha(args.binary)
    if args.phase=='abc':
        require(not any((args.abc,args.calibration,args.review,args.export_python)), 'Timing only')
        return contract('abc',binary,v0,args.minutes)
    require(all((args.abc,args.calibration,args.review,args.export_python)), 'Missing phase two inputs')
    first = v3_evidence.verify(args.abc)
    review = lc.read(args.review)
    require(first['spec']['phase']=='abc' and not first['failure'] and first['spec']['binary']==binary
            and first['spec']['v0']==v0 and review['abc']==sha(args.abc/'manifest.json')
            and review['calibration']==sha(args.calibration) and review['export_python']==sha(args.export_python),
            'Phase one, extension or calibration identity changed')
    v3_calibration.validate(lc.read(args.calibration))
    return contract('de',binary,v0,args.minutes,review,winner(first['decision'],'rtn'))


def worker(root,args,spec,cpus,uuid,scratch):
    os.setsid()
    os.umask(0o077)
    os.sched_setaffinity(0,cpus)
    for key in ('RANK','WORLD_SIZE','LOCAL_RANK','PYTORCH_ALLOC_CONF'):
        os.environ.pop(key,None)
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                      OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR=scratch,
                      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TRITON_CACHE_DIR=str(root/'triton'))
    for key,model in [('BASE_MODEL_DIR','Qwen3-VL-2B-GRACE-BF16'),
                      ('QAT_W8_MODEL_DIR','Qwen3-VL-2B-LoRA-QAT-W8A16')]:
        os.environ.setdefault(key,str(GRACE/'models'/model))
    from .v3_worker import execute
    execute(root,args,spec,uuid)


def supervise(root,args,spec,deadline,status):
    gpu = str(args.gpu)
    with ExitStack() as stack:
        stopped = []
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            previous = signal.signal(sig,lambda number,frame:stopped.append(number))
            stack.callback(signal.signal,sig,previous)
        lock = stack.enter_context(open(f'/tmp/grace-video-trial-{os.getuid()}.lock','a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cpus = sorted(os.sched_getaffinity(0))[:6]
        require(len(cpus)==6 and runner.memory()>52*t.GIB,'Need six cores and >52 GiB available')
        stack.enter_context(runner.gpu_lock(gpu))
        device = guards.device(gpu,runner.ensure_gpu_idle(gpu))
        scratch = stack.enter_context(tempfile.TemporaryDirectory(prefix='qwen-v3-'))
        proc = multiprocessing.get_context('spawn').Process(
            target=worker,args=(root,args,spec,cpus,device['uuid'],scratch))
        guards.check_stop(stopped,deadline)
        previous = signal.signal(signal.SIGALRM,guards.expired)
        stack.callback(signal.signal,signal.SIGALRM,previous)
        proc.start()
        prompted = False
        try:
            signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-time.monotonic()))
            while proc.is_alive():
                guards.check_stop(stopped,deadline)
                require(runner.memory()>4*t.GIB,'Host memory pressure')
                try:
                    lines = Path(f'/proc/{proc.pid}/status').read_text().splitlines()
                except FileNotFoundError:
                    proc.join(.5)
                    continue
                for line in lines:
                    if line.startswith('VmHWM:'):
                        status['host_peak'] = max(status['host_peak'],int(line.split()[1])*1024)
                require(status['host_peak']<=48*t.GIB,'Host cap exceeded')
                live = runner.gpu_state(gpu)
                require(guards.device(gpu,live)==device,'GPU changed')
                status['device_peak_sampled'] = max(status['device_peak_sampled'],runner.check_gpu(live,proc.pid))
                status['compute_samples'] += int(bool(live['processes']))
                if (root/'review.json').exists() and not (root/'continue.json').exists():
                    if not prompted:
                        print('Pilot complete. Rough projection from one case per suite',lc.read(root/'review.json'),
                              'Remaining hours',round((deadline-time.monotonic())/3600,2),flush=True)
                        print('Type DEVELOPMENT to score the reviewed 850 questions, or STOP to finish.',flush=True)
                        prompted = True
                    if select.select([sys.stdin],[],[],0)[0]:
                        publish(root/'continue.json',dict(approved=sys.stdin.readline().strip()=='DEVELOPMENT'))
                proc.join(.5)
            guards.check_stop(stopped,deadline)
            require(proc.exitcode==0 and status['compute_samples']>0,'Worker failed or GPU unseen')
            require(lc.read(root/'device.json')['gpu_uuid_hash']==p.digest(device['uuid']),'GPU mismatch')
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            guards.cancel([proc])
            status['status'] = proc.exitcode


def export(root,state):
    paths = sorted(root.glob('stage-*.json'))
    state['files'] = {f.name:sha(f) for f in paths}
    state['approved'] = (root/'continue.json').exists() and lc.read(root/'continue.json')['approved']
    state['device'] = lc.read(root/'device.json') if (root/'device.json').exists() else None
    if state['failure'] is not None:
        lc.write(root/'result.json',state)
        return
    folder = HERE/'reports'/root.name
    try:
        state['decision'] = v3_evidence.replay(state['spec'],[lc.read(f) for f in paths],
                                               state['device']['limit'],state['approved'])
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)/root.name
            stage.mkdir()
            for path in paths:
                shutil.copyfile(path,stage/path.name)
            lc.write(stage/'manifest.json',state)
            with (stage/'summary.md').open('x') as stream:
                stream.write(v3_evidence.render(state))
            v3_evidence.verify(stage)
            lc.write(root/'result.json',state)
            folder.parent.mkdir(parents=True,exist_ok=True)
            require(not folder.exists() and not folder.is_symlink(),'Report already exists')
            stage.rename(folder)
    except Exception:
        if not (root/'result.json').exists():
            state.update(failure='validation',decision=None)
            lc.write(root/'result.json',state)
        raise
    print('Bundle',folder,flush=True)
    print(v3_evidence.render(state),flush=True)


def run(args,spec):
    require(args.gpu>=0 and args.digest==digest(spec) and os.getenv('TRITON_INTERPRET','0')=='0',
            'Check plan digest, GPU and interpreter')
    require(args.phase=='abc' or args.allow_calibration,'Separate calibration approval required')
    require(args.allow_scoring==spec['scoring'],'Scoring permission does not match review')
    require(not spec['scoring'] or spec['review']['quality']!='development' or sys.stdin.isatty(),
            'Full scoring requires foreground review')
    repos = {}
    for name,path in [('Distillation',ROOT),('GRACE',GRACE),('LLMC',LLMC)]:
        checkout = p.audit.checkout_identity(path)
        repos[name] = dict(source_commit=checkout['head'],dirty=checkout['dirty'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    root = HERE/'outputs'/f'v3_{args.phase}_{stamp}'
    root.mkdir(parents=True,mode=0o700)
    print('Private attempt',root,flush=True)
    lc.write(root/'plan.json',spec)
    status = dict(host_peak=0,device_peak_sampled=0,compute_samples=0,status=None)
    state = dict(spec=spec,reviewed=args.digest,checkouts=repos,exit=status,failure=None,decision=None)
    start = time.monotonic()
    try:
        supervise(root,args,spec,start+60*args.minutes,status)
    except (Exception,KeyboardInterrupt) as error:
        state['failure'] = ('timeout' if isinstance(error,TimeoutError) else
                            'interrupted' if isinstance(error,(InterruptedError,KeyboardInterrupt)) else
                            'worker' if status['status'] else 'supervisor')
        raise
    finally:
        status['elapsed'] = time.monotonic()-start
        export(root,state)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action',required=True)
    commands.add_parser('verify').add_argument('folder',type=Path)
    check = commands.add_parser('inspect',help='Check a reviewed extension offline with CUDA hidden')
    check.add_argument('binary',type=Path)
    check.add_argument('--sha256',required=True)
    for action in ('plan','run'):
        cmd = commands.add_parser(action)
        cmd.add_argument('phase',choices=['abc','de'])
        cmd.add_argument('--minutes',type=int,required=True)
        for name in ('v0','binary','abc','review','calibration','export-python'):
            cmd.add_argument('--'+name,type=Path,required=name in ('v0','binary'))
        if action=='run':
            cmd.add_argument('--gpu',type=int,required=True)
            cmd.add_argument('--digest',required=True)
            cmd.add_argument('--allow-calibration',action='store_true')
            cmd.add_argument('--allow-scoring',action='store_true')
    args = cli.parse_args()
    if args.action=='inspect':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        from evaluation.runners.run_lmms_matrix import environment
        from .v3_contract import reference
        from .v3_backend import load_ops
        from . import v3_worker  # Exercise the worker imports before GPU admission.
        from transformers import Qwen3VLForConditionalGeneration
        from transformers.cache_utils import DynamicLayer
        import torch,triton
        prior = reference()[0]['device']
        require(sys.version==prior['environment']['python'] and environment()['packages']==prior['packages']
                and torch.version.cuda==prior['environment']['cuda']
                and triton.__version__==prior['environment']['triton'], 'Restore the EXP-025 runtime')
        print(json.dumps(load_ops(args.binary,args.sha256),indent=2))
        print('Imports and CUDA registrations only. No dispatch.')
        return
    if args.action=='verify':
        print(v3_evidence.render(v3_evidence.verify(args.folder)))
        return
    spec = proposal(args)
    print(json.dumps(spec,indent=2),flush=True)
    print('Plan digest',digest(spec),flush=True)
    if args.action=='run':
        run(args,spec)


if __name__=='__main__':
    main()

