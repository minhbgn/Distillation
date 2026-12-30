"""Offline, asset-machine replay of saved answers through the pinned GRACE scorers."""
from types import SimpleNamespace
from uuid import uuid4

from .protocol import PAIRS, SUITES, lc, p, require, sample, population
from evaluation.protocols import postquant_video_worker as w
from evaluation.protocols.video_representative import load_videommmu_scorers


def ordered_cases(suite):
    cases = sorted((v['index'], name) for name, v in population().items() if v['suite'] == suite)
    require([i for i, _ in cases] == list(range(SUITES[suite])), 'Non-contiguous document IDs')
    return [name for _, name in cases]


def replay_model(base, names, answers):
    """Expose saved text only. Never pass targets into the generation path."""
    class Replay(base):
        def loglikelihood(self, requests):
            raise NotImplementedError

        def generate_until_multi_round(self, requests):
            raise NotImplementedError

        def generate_until(self, requests):
            results = []
            for req in requests:
                prompt, _, _, i, _, _ = req.args
                require(i == len(self.seen) and i < len(names), 'Harness order drift')
                name = names[i]
                require(p.digest(prompt) == population()[name]['prompt_sha256'], 'Harness prompt drift')
                self.seen.append(name)
                results.append(answers[name]['raw'])
            return results

    model = Replay()
    model.seen = []
    return model


def reconcile(suite, names, samples, validated, manifest, helpers, expected):
    require(validated['count'] == len(names) and validated['sample_identity'] == expected,
            'Scorer coverage or document/target identity mismatch')
    result = w.weighted_result(suite, samples, manifest['selected'], manifest['population_count'], helpers)
    flags = result['correctness_by_doc']
    require(all(type(v) is int and v in (0, 1) for v in flags)
            and abs(validated['score_percent']-100*sum(flags)/len(names)) <= .00051,
            'Invalid correctness or native aggregate mismatch')
    return dict(sample=expected, native_pct=validated['score_percent'],
                correct=dict(zip(names, flags, strict=True)))


def score(root, spec, answers, identities):
    lmms = w.configure_tasks()
    require(lmms.source_check() == spec['harness']
            and lmms.environment()['packages'] == spec['device']['packages'], 'Pinned scorer environment drift')
    from lmms_eval import evaluator
    from lmms_eval.api.model import lmms as LmmsModel
    from lmms_eval.tasks import TaskManager

    policy = dict(max_new_tokens=spec['cap'])
    folder = root/('scoring-'+uuid4().hex)
    folder.mkdir(mode=0o700)
    cells = {label: {} for label in PAIRS}
    for suite in SUITES:
        manifest = sample()['videos'][suite]
        names = ordered_cases(suite)
        selected, _ = w.resolved_rows(suite, manifest)
        rendered, docs = w.rendered_rows(suite, selected, policy)
        require([p.digest(r['prompt']) for r in rendered] == sample()['video_prompt_hashes'][suite],
                'Rendered prompt mismatch')
        helpers = (load_videommmu_scorers(lmms.SOURCE/'lmms_eval/tasks/videommmu/utils.py')
                   if suite.startswith('videommmu') else None)
        for label in PAIRS:
            print('Scoring', label, suite, len(names), flush=True)
            path = folder/f'{label}-{suite}'
            path.mkdir()
            with lmms.video_no_network():
                model = replay_model(LmmsModel, names, answers[label])
                task = lmms.video_task(suite, policy, docs)
                result = evaluator.simple_evaluate(model=model, tasks=[task],
                    task_manager=TaskManager(model_name='qwen3_vl'), batch_size=1, num_fewshot=0,
                    limit=None, bootstrap_iters=0, log_samples=True,
                    random_seed=42, numpy_random_seed=42, torch_random_seed=42, fewshot_random_seed=42,
                    cli_args=SimpleNamespace(output_path=str(path), process_with_media=False))
            require(model.seen == names, 'Missing replayed answers')
            samples = result.pop('samples')[lmms.VIDEO_TASKS[suite][0]]
            validated = lmms.validate_result(result, samples, suite, None, lmms.VIDEO_TASKS)
            cell = reconcile(suite, names, samples, validated, manifest, helpers, identities[suite])
            lc.write(path/'numeric.json', cell)
            cells[label][suite] = cell
    return cells
