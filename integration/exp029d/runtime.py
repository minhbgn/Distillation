"""B+C2+D static SparseVLM branch with one explicit retention parameter.

Keep the hash-bound GRACE video_trial_inputs and video_trial_runtime intact.
Use their actual media builder, vision implementation, DeepStack release,
TrialFeatures, selection, chunking and KV operations at every retention.
"""
from time import perf_counter

from integration.exp029.contract import METHOD, p, require
from evaluation.protocols import video_trial_inputs as cpu
from .protocol import retention


def prepare(processor, row, policy, config, stop, ratio, *, witness=False):
    import torch
    from pathlib import Path
    retention(ratio)
    require(config == cpu.CANDIDATES['threads-2'] and policy['video_fps'] == 2
            and policy['max_new_tokens'] == 256, 'Preparation policy drift')
    cpu.check_stop(stop)
    if witness:
        processor = cpu.InputWitness(processor)
    start = perf_counter()
    with torch.inference_mode(), cpu.local_video(row['asset']) as path:
        times = dict(media=perf_counter()-start)
        if witness:
            processor.receipt['media'] = p.audit.sha(Path(path))
        cpu.check_stop(stop)
        inputs, meta = cpu.build(processor, row, path, policy, METHOD, ratio, config, times, stop)
    times['total'] = perf_counter()-start
    cpu.check_stop(stop)
    require(all(not torch.is_tensor(x) or x.device.type == 'cpu' for x in inputs.values())
            and inputs['_video_adaptation'] == meta['adaptation'], 'Invalid producer output')
    receipt = None
    if witness:
        receipt = dict(processor.receipt, sampling=p.digest(meta), tensors={
            k: cpu.tensor_receipt(v) if torch.is_tensor(v) else p.digest(v) for k, v in inputs.items()})
    return inputs, meta, times, receipt


def reduced(model, features, policy, cap, eos, fixed, execution, limit, ratio):
    import torch
    from evaluation.protocols import video_trial_runtime as rt
    config = rt.config_from_policy(METHOD, ratio, policy)
    device = model.model.get_input_embeddings().weight.device
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    ids = []
    sync()
    start = perf_counter()
    for step in range(cap):
        if not step:
            # Share the original list exactly as in C. Consumed DeepStack levels are released.
            state = rt.TrialFeatures(model, features, config, execution=execution, cap=cap, limit=limit)
            logits = state.prefill()
        else:
            logits = state.decode(embedding)
        require(torch.isfinite(logits).all(), 'Nonfinite logits')
        token = logits.argmax(-1)
        ids.append(token[0, 0])
        if not step:
            sync()
            prefill = perf_counter()-start
        if step+1 == cap or (not fixed and int(token[0, 0]) in eos):
            break
        embedding = model.model.get_input_embeddings()(token)
    stats = state.telemetry()
    stats.update(decoder_token_layer_workload=sum(state.cache_history[0])+(len(ids)-1)*len(state.decoder.layers),
                 decode_recompute_token_layer_workload=0)
    sync()
    elapsed = perf_counter()-start
    stats.update(method_variant=METHOD, prefill_seconds=prefill, decode_seconds=elapsed-prefill,
                 decoder_seconds=elapsed)
    return torch.stack(ids)[None], stats


def generate(model, inputs, policy, execution, limit, fixed, ratio):
    import torch
    from evaluation.protocols import video_trial_runtime as rt
    cap = fixed or 256
    meta = inputs['_video_adaptation']
    require(meta['requested_method'] == METHOD and meta['requested_retention'] == retention(ratio)
            and execution == cpu.CANDIDATES['features'] and 1 <= cap <= 256
            and inputs['input_ids'].numel()+256 <= 131072, 'Wrong retention, execution or context')
    rt.validate_video_inputs(model, inputs)
    sync = torch.cuda.synchronize if inputs['input_ids'].is_cuda else lambda: None
    sync()
    start = perf_counter()
    with rt.vision(model, execution):
        prepared = rt.prepare_features(model, inputs)
    sync()
    encoded = perf_counter()
    features = rt.device_features(model, prepared, cap)
    del prepared
    n = int(features[2].sum())
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    sync()
    staged = perf_counter()
    ids, stats = reduced(model, features, policy['feature_reduction'], cap, eos, fixed is not None,
                         execution, limit, ratio)
    groups = meta['temporal_groups']
    selected = torch.tensor(rt.unpack_indices(stats['selected_visual_ids']), dtype=torch.long)
    stats['retained_visual_tokens_by_temporal_group'] = torch.bincount(
        selected // (n//groups), minlength=groups).tolist()
    sync()
    stats.update(original_input_visual_tokens=n, input_text_tokens=features[0].shape[1]-n,
                 output_text_tokens=ids.numel(), vision_and_embedding_seconds=encoded-start,
                 staging_seconds_before_decoder=staged-encoded, model_seconds=perf_counter()-start,
                 prefill_chunk_tokens=execution.chunk, trial_execution=execution.receipt())
    return ids, stats
