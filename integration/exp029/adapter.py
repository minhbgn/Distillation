"""Versioned GPU-resident SparseVLM adapter. Preserve Q2 media and decoder interfaces."""
from contextlib import contextmanager, ExitStack
from time import perf_counter

from .contract import population, LAYERS, METHOD, RATIO, digest, p, require
from evaluation.protocols import postquant_videos as videos, video_trial as trial, video_trial_inputs as cpu
from evaluation.protocols.video_fastv_contract import unpack_indices


def witness(meta, receipt, expected):
    """Only the two adaptation fields may differ from the Q2 full-retention witness."""
    a = meta['adaptation']
    require(a['requested_method'] == METHOD and a['requested_retention'] == RATIO
            and receipt['sampling'] == p.digest(meta)
            and receipt['tensors']['_video_adaptation'] == p.digest(a), 'Stale r5 witness')
    original = dict(a, requested_method='baseline', requested_retention=1.)
    baseline = dict(receipt, sampling=p.digest(dict(meta, adaptation=original)),
                    tensors=dict(receipt['tensors'], _video_adaptation=p.digest(original)))
    require(p.digest(baseline) == expected, 'Q2 media, processor or input drift')
    return p.digest(receipt)


def prepare(processor, row, name, policy, config, stop, expected=None):
    import torch
    from pathlib import Path
    require(policy['video_fps'] == 2 and policy['max_new_tokens'] == 256
            and policy['image_max_pixels'] == 589824 and policy['retentions'] == [RATIO]
            and config == cpu.CANDIDATES['threads-2'], 'Unexpected r5 preparation')
    cpu.check_stop(stop)
    start = perf_counter()
    with torch.inference_mode(), cpu.local_video(row['asset']) as path:
        times = {}
        if expected:
            processor = cpu.InputWitness(processor)
            processor.receipt['media'] = p.audit.sha(Path(path))
        inputs, meta = cpu.build(processor, row, path, policy, METHOD, RATIO, config, times, stop)
    times['total'] = perf_counter()-start
    cpu.check_stop(stop)
    trial.check_case(population()[name], meta)
    require(inputs['_video_adaptation'] == meta['adaptation'] and
            all(not torch.is_tensor(x) or x.device.type == 'cpu' for x in inputs.values()),
            'Unexpected producer output')
    identity = None
    if expected:
        receipt = dict(processor.receipt, sampling=p.digest(meta), tensors={
            k: cpu.tensor_receipt(v) if torch.is_tensor(v) else p.digest(v) for k, v in inputs.items()})
        identity = witness(meta, receipt, expected)
    return inputs, times['total'], identity


@contextmanager
def query_dispatch(model, arm):
    """A Q outside the corresponding decoder layer is a read-only rater query.

    B uses V3's independent conversion for this call only. Its counters include
    these products, including single-row groups, so retain their exact widths.
    """
    calls = []
    with ExitStack() as stack:
        def install(index):
            block = model.model.language_model.layers[index]
            q = block.self_attn.q_proj
            ordinary = q.forward
            inside = False

            def enter(*_):
                nonlocal inside
                inside = True

            def leave(*_):
                nonlocal inside
                inside = False

            def project(x):
                if inside:
                    return ordinary(x)
                rows = x.shape[-2]
                require(1 <= rows <= 8, 'Unexpected rater query width')
                calls.append([index, rows])
                if arm != 'B' or q.mode != 'shared':
                    return ordinary(x)
                require(q.inputs.index == 0 and q.inputs.source is None, 'Unfinished QKV before selector')
                q.mode = 'independent'
                try:
                    return ordinary(x)
                finally:
                    q.mode = 'shared'

            stack.enter_context(block.register_forward_pre_hook(enter))
            stack.enter_context(block.register_forward_hook(leave))
            old = vars(q).get('forward')
            q.forward = project
            if old is None:
                stack.callback(delattr, q, 'forward')
            else:
                stack.callback(setattr, q, 'forward', old)

        for index in LAYERS:
            install(index)
        yield calls


def dispatch(arm, lengths, raters, steps, observed=None):
    """Reconcile native counters with physical per-layer chunks, independent of rankings."""
    queries = [[layer, min(8, raters-i)] for layer in LAYERS for i in range(0, raters, 8)]
    full = sum(n//512 for n in lengths)
    tails = sum(n % 512 != 0 for n in lengths)
    one = sum(n % 512 == 1 for n in lengths)
    decode = 28*(steps-1)
    result = dict(selector=len(queries), selector_rows=raters*3)
    if arm == 'B':
        singles = sum(width == 1 for _, width in queries)
        counts = {}
        # V3 counts singleton prefill tails under decode and multi-row Q under tail.
        for kind, count, extra in [('full', full, 0), ('tail', tails-one, len(queries)-singles),
                                   ('decode', decode+one, singles)]:
            if count or extra:
                counts[kind] = 7*count+extra
                counts['encode_'+kind] = 4*count+extra
        result.update(conversions=4*(full+tails+decode)+len(queries))
    elif arm == 'C':
        counts = dict(fused_calls=7*(full+tails+decode)+len(queries), optimized_calls=7*full)
        result.update(optimized=7*full)
    else:
        require(arm == 'A', 'Unknown deployment')
        counts = {}
    if observed is not None:
        require(observed == (queries, counts), 'Selector, conversion or projection coverage drift')
    if arm != 'A':
        result.update(full=7*full, tail=7*tails, decode=7*decode)
    return result


def stop_reason(tokens, fixed, eos=151645):
    if fixed:
        require(len(tokens) == fixed, 'Fixed decode ended early')
        return 'fixed'
    require(1 <= len(tokens) <= 256 and eos not in tokens[:-1]
            and (tokens[-1] == eos or len(tokens) == 256), 'Greedy EOS violation')
    return 'eos' if tokens[-1] == eos else 'cap'


def encode(model, inputs, execution, cap):
    import torch
    from evaluation.protocols import video_trial_runtime as rt
    rt.validate_video_inputs(model, inputs)
    a = inputs['_video_adaptation']
    require((a['requested_method'], a['requested_retention']) == (METHOD, RATIO), 'Wrong input policy')
    torch.cuda.synchronize()
    start = perf_counter()
    with rt.vision(model, execution):
        prepared = rt.prepare_features(model, inputs)
    torch.cuda.synchronize()
    encoded = perf_counter()
    features = rt.device_features(model, prepared, cap)
    torch.cuda.synchronize()
    return features, encoded-start, perf_counter()-encoded


def decode(model, features, policy, execution, limit, fixed, ratio=RATIO):
    """Static global selection once, then append only generated IDs to each layer's KV."""
    import torch
    from evaluation.protocols import video_trial_runtime as rt
    require(ratio in (RATIO, 1.), 'Unbound retention')
    cap = fixed or 256
    config = rt.config_from_policy(METHOD, ratio, policy['feature_reduction'])
    start = perf_counter()
    # TrialSegments releases consumed DeepStack slots. Keep the caller's list intact for gates.
    state = rt.TrialFeatures(model, (*features[:3], list(features[3])), config,
                             execution=execution, cap=cap, limit=limit)
    ids = []
    for i in range(cap):
        logits = state.prefill() if i == 0 else state.decode(model.model.get_input_embeddings()(token))
        require(torch.isfinite(logits).all(), 'Nonfinite logits')
        token = logits.argmax(-1)
        ids.append(token[0, 0])
        if not i:
            state.sync()
            prefill = perf_counter()-start
        if not fixed and token.item() == model.generation_config.eos_token_id:
            break
    trace = state.telemetry()
    state.sync()
    trace.update(prefill_seconds=prefill, decode_seconds=perf_counter()-start-prefill,
                 method_variant=METHOD, decode_recompute_token_layer_workload=0,
                 decoder_token_layer_workload=sum(state.cache_history[0])+28*(len(ids)-1))
    return torch.stack(ids)[None], trace


def work(trace, name, steps):
    case = population()[name]
    n, text, groups = (case[k] for k in ('original_input_visual_tokens', 'input_text_tokens', 'groups'))
    anchors = unpack_indices(trace['selected_visual_ids'])
    temporal = [0]*groups
    for i in anchors:
        temporal[i//(n//groups)] += 1
    trace['retained_visual_tokens_by_temporal_group'] = temporal
    videos.validate_generation(METHOD, trace, n, text, steps, groups, retention=RATIO)
    events = trace['selection_events']
    layers = trace['decoder_layer_visual_tokens']
    return dict(visual=n, text=text, raters=len(events[0]['rater_original_positions']),
                stages=[dict(layer=e['score_layer'], rank=e['priority_rank'], before=e['input_visual_tokens'],
                             kept=e['ranked_kept_visual_tokens'], recycled=e['recycled_source_tokens'],
                             merged=e['recycled_clusters'], after=e['output_visual_tokens']) for e in events],
                lineage=digest([trace['selected_positions'], events]), layers=layers,
                visual_token_layers=sum(layers), kv=trace['final_kv_tokens_by_layer'],
                kv_bytes=trace['final_kv_bytes'], cache=digest(trace['cache_lengths_by_step']))
