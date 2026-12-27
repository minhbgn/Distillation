"""CPU regression tests. All new arm measurements below are synthetic fixtures."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace,ModuleType
from unittest import TestCase,mock
from tempfile import TemporaryDirectory
import sys

from . import v3_contract as c, v3_evidence as ev, v3_quality as q, v3_calibration as cal
from . import v3

H = 'b'*64


def review(scope='pilot'):
    return dict(abc=H,calibration=H,export_python=H,quality=scope,pooled_pp=1,priority_pp={'videomme':3})


def fixture(phase):
    state,stages = c.reference()
    spec = c.contract(phase,H,H,80,*(() if phase=='abc' else (review(),[])))
    records = []
    def add(key,data):
        records.append(dict(stage=key,data=data,elapsed=1.))
    add('rtn',dict(pack=spec['packed'],seconds=1))
    if phase=='abc':
        launches = {f'{m}-{k}x{n}-0':H for m in c.ROWS for k,n in c.lc.SHAPES}
        samples = {k:[.5]*7 for k in ('triton','cutlass','native','triton_dot','cutlass_dot')}
        add('screen',dict(controls={a:stages[0]['data']['groups'][a] for a in ('bf16','fast')},
                          triton=[H]*4,launches=launches,rows=[dict(m=m,order=i,ms=deepcopy(samples))
                                                          for m in c.ROWS for i in range(2)]))
    else:
        receipt = dict(images=64,videos=64,alpha=.5,seed=42,statistics=H,preprocessing=H,excluded=H,
                       bf16=state['device']['identities']['bf16'])
        add('calibration',dict(receipt=receipt,seconds=1,export_seconds=1,sq=H,folds=56,products=196,
                               llmc=dict(pack=H,fold_error=.001,environment=H)))
    for arm in spec['arms'][2:]:
        for g in stages[1:3]:
            case = g['data']['case']
            add('gate',dict(arm=arm,case=case,trace=H,layer_digest=H,logits=[0.,0.],
                            layers=112 if case=='tempcompass-0' else 0,
                            endpoints=dict(values=1235*28*12288 if case=='tempcompass-0' else 0,low=0,high=0),
                            dispatch=g['data']['dispatch'],projection_us=1 if phase=='abc' else None))
    for i,order in enumerate((spec['arms'],spec['arms'][::-1]),1):
        for arm in order:
            raw = arm if arm in ('bf16','fast') else 'ptq'
            row = next(r['data'] for r in stages[3:] if r['data']['arm']==raw and r['data']['number']==i)
            add('round',deepcopy(dict(row,arm=arm)))
    return spec,records


def quality(scope='pilot'):
    cells = []
    for arm in ('bf16','rtn_cutlass'):
        for suite,n in c.SUITES.items():
            rows = []
            for i in range(1 if scope=='pilot' else n):
                rows.append(dict(media=c.digest(i//2),question=c.digest(i),input=c.digest([suite,i]),
                                 correct=1,steps=2,cutoff=False,prompt=1025,peak=12,
                                 dispatch={} if arm=='bf16' else c.dispatch_counts(1025,2)))
            cells.append(dict(arm=arm,suite=suite,rows=rows,seconds=1.))
    return dict(scope=scope,cells=cells)


class V3(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state,cls.stages = c.reference()
        cls.limit = cls.state['device']['limit']
        cls.spec,cls.records = fixture('abc')

    def test_returned_rejection(self):
        s = self.state
        self.assertEqual(len(s['plan']['sources']),112)
        self.assertTrue(all(x in c.study.CONFIGS for x in self.spec['tiles'].values()))
        self.assertEqual(self.spec['packed'],self.stages[0]['data']['packed_sha256'])
        result = ev.replay(self.spec,self.records,self.limit)
        self.assertEqual(result['outcome'],'reject')
        for i,table in enumerate(result['rounds']):
            r = table['rtn_triton']
            actual = s['decision']['rounds'][i]
            for name in ('vs_bf16','vs_fast','prefill_vs_bf16'):
                self.assertEqual(r[name],actual[name])
            self.assertEqual(r['saved'],actual['gib_saved'])
            self.assertEqual(table['rtn_cutlass']['vs_triton'],1)

    def test_live_plan_and_returned_v0(self):
        from experiments.native_ptq import run
        group = c.LLMC/'reports/exp025v/group_v0_20261227T145119_751817Z'
        args = SimpleNamespace(phase='abc',v0=group,binary=group/'complete.json',minutes=90,
                               abc=None,calibration=None,review=None,export_python=None)
        with mock.patch('builtins.print'):
            spec = v3.proposal(args)  # Hash a fixture as the binary. Never load it.
        self.assertEqual(spec['v0'],'adb732df8f49154a2a8a9814ce38a6da842cee657c92a04e44d5b29c3d7825ff')
        self.assertEqual(spec['sources'],c.sources())
        archived = self.state['plan']
        self.assertTrue(all(archived['sources'][k]!=v for k,v in c.PUBLICATION_SOURCES.items()))
        live = dict(archived,sources=archived['sources'] | c.PUBLICATION_SOURCES)
        for key in (*c.PUBLICATION_SOURCES, 'experiments/native_ptq/kernels.py'):
            changed = dict(live,sources=dict(live['sources'],**{key:H}))
            with mock.patch.object(run,'reviewed_plan',return_value=changed), self.assertRaises(ValueError):
                c.check_live_plan()
        with mock.patch.object(run,'reviewed_plan',return_value=dict(live,threshold=1.0)), self.assertRaises(ValueError):
            c.check_live_plan()

    def test_vllm_operator_schemas(self):
        import torch
        from .v3_backend import check_schema
        parse = torch._C.parse_schema
        mm = ('_C::cutlass_scaled_mm(Tensor! out, Tensor a, Tensor b, Tensor a_scales, '
              'Tensor b_scales, Tensor? bias) -> ()')
        quant = '_C::dynamic_scaled_int8_quant(Tensor! result, Tensor input, Tensor! scale, Tensor!? azp) -> ()'
        for definition in (mm,quant):
            schema = parse(definition)
            name = schema.name.split('::')[1]
            check_schema(name,schema)
            for bad in (definition.replace(') ->',', Tensor extra) ->'),
                        definition.replace('?', ''),definition.replace('-> ()','-> Tensor')):
                with self.assertRaises(ValueError):
                    check_schema(name,parse(bad))

    def test_negative_controls(self):
        for kind,key,value in [('rtn','pack',H),('gate','logits',[1,0]),('gate','layers',1),
                               ('round','inputs',[]),('round','number',2)]:
            rows = deepcopy(self.records)
            next(r['data'] for r in rows if r['stage']==kind)[key] = value
            with self.assertRaises(ValueError):
                ev.replay(self.spec,rows,self.limit)

    def test_full_and_tail_dispatch(self):
        self.assertEqual(c.dispatch_counts(1025,2),dict(full=392,tail=0,decode=392,
                        encode_full=224,encode_tail=0,encode_decode=224))
        for k in self.spec['pipeline']['execution']:
            self.assertIn(k,self.state['plan']['init']['video_pipeline']['execution'])
        for stage in self.stages[3:]:
            if stage['data']['arm']=='ptq':
                for w in stage['data']['windows']:
                    calls = [c.dispatch_counts(r['prompt'],r['steps']) for r in w['rows']]
                    self.assertEqual(w['dispatch'],{k:sum(r[k] for r in calls) for k in calls[0]})

    def test_cross_backend_identity_and_counts(self):
        for mutate in ('cache','dispatch','peak'):
            records = deepcopy(self.records)
            w = next(r['data']['windows'][0] for r in records if r['stage']=='round'
                     and r['data']['arm']=='rtn_cutlass')
            if mutate=='cache':
                w['rows'][0]['identity'] = H
            elif mutate=='dispatch':
                w['dispatch']['decode'] -= 1
            else:
                w['rows'][0]['peak'] = self.limit+1
            with self.assertRaises(ValueError):
                ev.replay(self.spec,records,self.limit)

    def test_screen_stop(self):
        records = deepcopy(self.records)
        records[1]['data']['rows'][1]['ms']['cutlass'] = [5.]*7
        d = ev.replay(self.spec,records[:2],self.limit)
        self.assertEqual(d['outcome'],'screen_stop')
        summary = ev.render(dict(spec=self.spec,exit=self.state['exit'],failure=None,decision=d))
        self.assertIn('No video throughput measured',summary)
        self.assertNotIn('Ten timing requests',summary)
        with self.assertRaises(ValueError):
            ev.replay(self.spec,records,self.limit)

    def test_paired_rules(self):
        rows = ev.replay(self.spec,self.records,self.limit)['rounds']
        for table in rows:
            table['rtn_cutlass']['seconds'] = table['bf16']['seconds']/1.03
        self.assertEqual(c.winner(c.summarize(rows,self.spec['arms']),'rtn'),['rtn_cutlass'])
        rows[0]['rtn_cutlass']['steps'] = [3]*10
        self.assertEqual(c.summarize(rows,self.spec['arms'])['length_confounded'],['rtn_cutlass'])
        rows[0]['rtn_cutlass']['steps'] = [2]*10
        rows[1]['rtn_cutlass']['allocated'] = rows[1]['bf16']['allocated']-.99
        self.assertFalse(c.summarize(rows,self.spec['arms'])['qualified'])

    def test_review_and_digest(self):
        self.assertFalse(self.spec['scoring'])
        for key,v in [('abc','invalid'),('priority_pp',{}),('quality','all'),('pooled_pp',-2)]:
            with self.assertRaises(ValueError):
                c.validate_review(dict(review(),**{key:v}))
        with self.assertRaises(ValueError):
            c.contract('abc',H,H,30,review())
        with self.assertRaises(ValueError):
            v3.run(SimpleNamespace(gpu=0,digest=H),self.spec)

    def test_no_eligible_no_score(self):
        spec,records = fixture('de')
        self.assertIsNone(ev.replay(spec,records,self.limit)['quality'])
        with self.assertRaises(ValueError):
            ev.replay(spec,records+[dict(stage='pilot',data=quality(),elapsed=1)],self.limit)

    def test_pilot_gate(self):
        spec,records = fixture('de')
        spec['qualified_rtn'] = ['rtn_cutlass']
        with self.assertRaises(ValueError):
            ev.replay(spec,records,self.limit)
        records.append(dict(stage='pilot',data=quality(),elapsed=1))
        self.assertEqual(ev.replay(spec,records,self.limit)['pilot']['count'],5)
        with self.assertRaises(ValueError):
            ev.replay(spec,records,self.limit,True)

    def test_paired_input(self):
        for field in ('media','question','input'):
            data = quality()
            data['cells'][-1]['rows'][0][field] = H
            with self.assertRaises(ValueError):
                q.validate(data,['bf16','rtn_cutlass'],review(),self.limit)

    def test_850_cluster_bootstrap(self):
        data = quality('development')
        def result():
            return q.validate(data,['bf16','rtn_cutlass'],review('development'),self.limit)['candidates']['rtn_cutlass']
        first = result()
        self.assertEqual(first['verdict'],'within_limits')
        self.assertEqual(first['pooled']['clusters'],300)
        for row in data['cells'][6]['rows']:
            row['correct'] = 0
        loss = result()
        self.assertEqual(loss['videomme']['lost'],100)
        self.assertEqual(loss['verdict'],'confirm_deficit_on_holdout')
        data['cells'][0]['rows'][0].update(cutoff=True,steps=256)
        self.assertEqual(result()['verdict'],'inconclusive')

    def test_calibration_manifest(self):
        rows = [dict(kind='image' if i<64 else 'video',media=c.digest(i),path='/private',prompt='fixture')
                for i in range(128)]
        data = dict(source=H,confirmation=[H],rows=rows,seed=42)
        self.assertEqual(len(cal.validate(data)),128)
        for field,v in [('confirmation',[c.digest(1)]),('rows',rows[:-1]),('seed',0)]:
            with self.assertRaises(ValueError):
                cal.validate(dict(data,**{field:v}))

    def test_incomplete_attempts_stay_private(self):
        for failure in ('worker','supervisor','timeout','interrupted',None):
            with self.subTest(failure=failure), TemporaryDirectory() as d, mock.patch.object(v3,'HERE',Path(d)):
                root = Path(d)/'outputs'/'test'
                root.mkdir(parents=True)
                state = dict(spec=self.spec,exit=self.state['exit'],reviewed=c.digest(self.spec),
                             checkouts=self.state['run']['checkouts'],failure=failure,decision=None)
                if failure:
                    v3.export(root,state)
                else:
                    c.lc.write(root/'device.json',self.state['device'])
                    with self.assertRaises(ValueError):
                        v3.export(root,state)
                self.assertFalse((Path(d)/'reports').exists())
                self.assertEqual(c.lc.read(root/'result.json')['failure'],failure or 'validation')

    def test_export_and_tamper(self):
        with TemporaryDirectory() as d,mock.patch.object(v3,'HERE',Path(d)):
            root = Path(d)/'outputs'/'test'
            root.mkdir(parents=True)
            c.lc.write(root/'device.json',dict(self.state['device'],operators=dict(binary=H),
                        identities={k:v for k,v in self.state['device']['identities'].items() if k!='preflight'}))
            for i,r in enumerate(self.records):
                c.lc.write(root/f'stage-{i:03}.json',r)
            with mock.patch('builtins.print'):
                with mock.patch.object(ev,'verify',side_effect=ValueError('bad report')):
                    with self.assertRaisesRegex(ValueError,'bad report'):
                        v3.export(root,dict(spec=self.spec,exit=self.state['exit'],reviewed=c.digest(self.spec),
                                           checkouts=self.state['run']['checkouts'],failure=None))
                self.assertFalse((Path(d)/'reports').exists())
                root = root.parent/'complete'
                root.mkdir()
                for f in (root.parent/'test').glob('*.json'):
                    if f.name != 'result.json':
                        c.lc.write(root/f.name, c.lc.read(f))
                v3.export(root,dict(spec=self.spec,exit=self.state['exit'],reviewed=c.digest(self.spec),
                                    checkouts=self.state['run']['checkouts'],failure=None))
            folder = Path(d)/'reports/complete'
            (folder/'stage-000.json').write_text('{}')
            with self.assertRaises(ValueError):
                ev.verify(folder)


    def test_cpu_llmc_folds_and_packing(self):
        import torch
        from importlib import import_module
        from .v3_export import fold_block
        prefix = 'llmc.compression.quantization'
        fake = {'loguru':SimpleNamespace(logger=mock.Mock()),
                'transformers.pytorch_utils':SimpleNamespace(ALL_LAYERNORM_LAYERS=[]),
                prefix+'.attn_utils':SimpleNamespace(_LLMC_ATTN_MAP_={}),
                prefix+'.auto_clip':SimpleNamespace(AutoClipper=object),
                prefix+'.hadamard_utils':SimpleNamespace(apply_exact_had_to_linear=None,get_hadK=None)}
        for key in ('llmc.utils',prefix):
            package = ModuleType(key)
            package.__path__ = [str(c.LLMC/key.replace('.','/'))]
            fake[key] = package
        with mock.patch.dict(sys.modules,fake),torch.no_grad():
            sq = import_module(prefix+'.smoothquant').SmoothQuant
            quant = import_module(prefix+'.quant').IntegerQuantizer(8,True,'per_channel')
            packer = import_module(prefix+'.module_utils').VllmRealQuantLinear
            class FromMaxima(sq):
                def __init__(self):
                    self.alpha = .5
                def get_act_scale(self,tensors):
                    return tensors[0]
            block = {f'w{i}':torch.ones(2,4,dtype=torch.bfloat16) for i in range(7)}
            block.update(n0=torch.ones(4,dtype=torch.bfloat16),n1=torch.ones(4,dtype=torch.bfloat16),
                         x0=torch.full((4,),4.),x1=torch.full((4,),16.))
            out = fold_block(block,FromMaxima(),quant,packer)
            self.assertEqual(out['n0'].tolist(),[.5]*4)
            self.assertEqual(out['n1'].tolist(),[.25]*4)
            for i,factor in enumerate([2,2,2,1,4,4,1]):
                self.assertEqual(out[f'q{i}'].tolist(),[[127]*4]*2)
                self.assertAlmostEqual(out[f's{i}'][0].item(),factor/127,delta=.0001)

    def test_bound_adapter_reset(self):
        import torch
        from . import v3_backend as b
        # Keep the real GRACE dispatch type, group and tile checks. No CUDA in this test.
        layers = []
        for key in self.spec['tiles']:
            layer = b.ptq.Linear.__new__(b.ptq.Linear)
            torch.nn.Module.__init__(layer)
            layer.config,layer.name,layer.inputs = None,key,b.ptq.Inputs(3)
            layers.append(layer)
        with mock.patch.object(b,'projections',return_value=layers), \
             mock.patch.object(b.ptq,'projections',return_value=layers):
            with self.assertRaisesRegex(ValueError,'Changed shared input'):
                with b.bind(None,self.spec['tiles'],'rtn_cutlass'):
                    self.assertIs(layers[0].forward.__func__,b.forward)
                    x = torch.tensor([1.])
                    layers[0].inputs.get(0,x,lambda y:y)
                    layers[0].inputs.get(1,x.clone(),lambda y:y)
            self.assertTrue(all(l.config is None and 'forward' not in vars(l) for l in layers))

    def test_actual_group_sequence(self):
        from reproduction.LLMC.experiments.exp025v import batch
        with TemporaryDirectory() as d:
            root = Path(d)
            group = batch.make_group('v0',{},root,dict(vllm085=H))
            c.lc.write(root/'group.json',group)
            with self.assertRaises(ValueError),mock.patch('builtins.print'):
                c.v0_receipt(root)
            with mock.patch.object(batch,'process',return_value=True):
                c.lc.write(root/'complete.json',{})
                self.assertEqual(c.v0_receipt(root),c.sha(root/'complete.json'))


    def test_negative_endpoint_remains_intact(self):
        import torch
        from . import v3_backend as b
        # BF16 rounding of scale and division can reach -128 in the toolkit.
        x = torch.tensor([[-180.,1.]],dtype=torch.bfloat16)
        s = x.abs().amax(1)/127
        codes = (x/s[:,None]).round().clamp(-128,127).to(torch.int8)
        self.assertEqual(int(codes[0,0]),-128)
        layer = b.ToolkitLinear((codes,s.float(),None),b.ptq.Inputs(1),0,{})
        self.assertEqual(int(layer.qweight[0,0]),-128)
        a = torch.tensor([[1,0]],dtype=torch.int8)
        self.assertEqual(b.native_reference(a,torch.ones(1),layer).item(),float(-128*s[0]))
        with self.assertRaises(ValueError):
            layer(x)

    def test_complete_development_review(self):
        spec,records = fixture('de')
        spec.update(qualified_rtn=['rtn_cutlass'],review=review('development'))
        for name in ('pilot','development'):
            records.append(dict(stage=name,data=quality(name),elapsed=1))
        with self.assertRaises(ValueError):
            ev.replay(spec,records,self.limit)
        self.assertEqual(ev.replay(spec,records,self.limit,True)['quality']['count'],850)
        records[-2]['data']['cells'][0]['rows'][0].update(steps=256,cutoff=True)
        with self.assertRaises(ValueError):
            ev.replay(spec,records,self.limit,True)

