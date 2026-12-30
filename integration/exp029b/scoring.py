"""CPU scoring of saved full-context and adaptive r10 passes."""
from types import SimpleNamespace
from uuid import uuid4

from integration.exp029.scored.protocol import SUITES, lc, p, require, sample
from integration.exp029.scored.scoring import ordered_cases, reconcile, replay_model
from evaluation.protocols import postquant_video_worker as w
from evaluation.protocols.video_representative import load_videommmu_scorers
from integration.exp029.run import publish
from .protocol import ARMS, digest


def score(root, spec, answers, identities):
    # Replay the same pinned tasks once per model.
    labels = spec.get('score_sets', ARMS)
    require(set(answers) == set(labels), 'Missing deployment answers')
    lmms = w.configure_tasks()
    require(lmms.source_check() == spec['harness']
            and lmms.environment()['packages'] == spec['device']['packages'], 'Pinned scorer environment drift')
    from lmms_eval import evaluator
    from lmms_eval.api.model import lmms as LmmsModel
    from lmms_eval.tasks import TaskManager

    policy = dict(max_new_tokens=spec['cap'])
    folder = root/('scoring-'+uuid4().hex)
    folder.mkdir(mode=0o700)
    plan = digest(spec)
    cells = {label: {} for label in labels}
    for suite in SUITES:
        manifest = sample()['videos'][suite]
        names = ordered_cases(suite)
        selected, _ = w.resolved_rows(suite, manifest)
        rendered, docs = w.rendered_rows(suite, selected, policy)
        require([p.digest(r['prompt']) for r in rendered] == sample()['video_prompt_hashes'][suite],
                'Rendered prompt mismatch')
        helpers = (load_videommmu_scorers(lmms.SOURCE/'lmms_eval/tasks/videommmu/utils.py')
                   if suite.startswith('videommmu') else None)
        for label in labels:
            # Store only private, immutable checkpoints, bound to this exact answer set.
            checkpoint = root/f'cell-{label}-{suite}.json'
            key = digest([plan, label, suite, identities[suite], [answers[label][n] for n in names]])
            if checkpoint.exists():
                saved = lc.read(checkpoint)
                require(saved['sha256'] == digest([key, saved['cell']]), 'Damaged scoring checkpoint')
                cells[label][suite] = saved['cell']
                continue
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
            publish(checkpoint, dict(cell=cell, sha256=digest([key, cell])))
            cells[label][suite] = cell
    return cells
