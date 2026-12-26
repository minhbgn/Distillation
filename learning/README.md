# Learn GRACE by tracing one example

Use this workbook from the **Distillation root**. The goal is to explain what happens to one image, then independently check whether the reducer kept the right information. You can do the exercises without the training dataset, model weights or a GPU.

## Start a new tutoring chat

Paste this into a new Codex chat opened at the Distillation root. Append your last checkpoint if you have one.

> Read `learning/README.md` and act as my interactive GRACE tutor. Follow the workspace instructions and the tutoring protocol in that file. Resume from my checkpoint, or begin at F1. Ask only the first prediction and wait for me. Keep the implementation, hints, test names and expected answers hidden until I attempt it. Let me drive the trace and challenge your code. Keep the session read-only and local. Give me a checkpoint when we stop.

**Choose a path.** The default starting path is F1 → F2 → F3 → F4. For the data flow, follow T1–T5 → Q1–Q4 → E1–E4. For an implementation review, follow F1–F4 → D1–D2 → S1–S4 → V1–V3 → C1–C3. A single question can take several exchanges. Stop after two or three if you want to practise recall next time.

## How we work together

**Tutor setup.** Quietly follow [AGENTS.md](../AGENTS.md), read [CODEX.md](../CODEX.md), check the three repositories and pins, then read the [current plan](../plans/todo_plan.md) and the relevant experiment records. This workbook was checked against GRACE `9f3650a` on 15 December 2026. If the checkout has moved, locate the named symbol again. Distinguish what the current code does from what a historical run recorded. Keep the numbered questions stable when resuming.

| Phase | What you do | What the tutor does |
|---|---|---|
| 1. Predict | Give a concrete answer from memory, even if tentative. Sketch IDs, shapes, a formula or a call path. | Ask one small question from the current ID, supply necessary inputs and wait. Split multi-part questions across turns. |
| 2. Inspect | Open the linked function. Point to the line that could disprove your prediction. | After your attempt, show the smallest relevant source excerpt with path, symbol and line numbers. Ask you to trace it before explaining it. |
| 3. Explain | Walk one value from caller to callee. Name the axes, dtype, index space, what changes and what must survive. | Ask for the missing step. If you get stuck, offer one hint at a time, first a concept, then a symbol, then a worked substep. |
| 4. Challenge | Predict what changes when one assumption breaks. Propose an assertion that would catch the error. | Change one variable, such as a tie, empty candidate pool, stale cache or reordered frame. Give you time to answer. |
| 5. Verify | Predict what the assertion will observe before opening the test. Explain what a pass still leaves unknown. | Read or run one relevant local CPU check. Report the command, observed result and limitations. If blocked, say so and trace the assertion by hand. |
| 6. Teach back | Close the code and explain the rule in two sentences. Solve a different tiny case. | Mark the ID **independent**, **with help**, or **revisit**. Give one precise correction if needed. Revisit a missed idea with fresh numbers next time. |

**Example of the pace** using a toy lookup unrelated to the model

> **Tutor** — A table has rows `[red, blue, green]`. Looking up rows `[2, 0]`, what comes out first?
>
> **You** — Red, because it was first in the original table.
>
> **Tutor** — Look at `[table[i] for i in ids]`. Which list determines the first iteration?
>
> **You** — The IDs. The first lookup uses 2, so green comes first.
>
> **Tutor** — If another tensor stores each row’s owner, what assertion would catch a mismatch even when both outputs have length two?

The tutor pauses after each question. You can say **hint**, **show the caller**, **give me a smaller case**, **challenge my answer**, **show the full solution**, or **checkpoint**. After a worked solution, try a fresh case unaided. A correct number with the wrong reasoning still needs another example.

### How to challenge the implementation

For each method, write down its theoretical objective before looking at a function. Then fill in this evidence record. Treat comments, previous assistant explanations and passing tests as claims you can question.

```text
ID and GRACE revision
Intended rule and source | local adaptation and reason, if documented
My independently worked input → expected output
Actual caller → function → observed output or hand trace
Smallest counterexample | assertion that would fail
Verdict and uncertainty | evidence still missing
```

Keep four possibilities open when evidence disagrees. Your hand calculation may be wrong, the experiment may deliberately adapt the method, the implementation may be wrong, or the evidence may be insufficient. If the code and test share a helper, derive a second reference by hand or use a pinned fixture. For a suspected bug, record the first divergence, its consequence and a minimal regression case. Pause there for review. Tutoring does not authorize edits, dependency changes, training, remote commands, synchronization or new GPU work.

### Orientation for both paths

We are tracing **Approach A1** on Qwen3-VL-2B. Use [the training experiment](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment.json), [the A1 configuration](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/experiment.json), [the implementation notes](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/IMPLEMENTATION.md) and [the joint image/video guide](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/joint_run_20261213.md) as separate records. Older single-image notes describe a narrower adapter. Check the actual job and its configuration before generalizing a claim.

- **Prefill** processes the prompt and predicts the first output token. **Decode** produces subsequent tokens. A key/value (KV) cache stores earlier attention keys and values per layer.
- **M-RoPE** encodes multimodal positions. **DeepStack** supplies additional visual features at selected decoder layers. Check which tensors index the full sequence and which index visual tokens alone.
- **QAT** means quantization-aware training. **LoRA** adds a trainable low-rank weight update. **CE** is cross-entropy loss. Keep the training computation, saved export and inference representation separate in your diagram.
- Use zero-based IDs and layer numbers. In the exercises, `N` counts current visual tokens, `r` is the configured retention parameter and `D` is hidden width. Draw a new row whenever the sequence changes.

## F · FastV and the shared decoder

**F1 · First prediction.** The sequence is `[BOS, start, A, B, C, D, end, question]`. Only A–D are visual. Their scores in that order are `[0.10, 0.70, 0.20, 0.90]`. Static FastV uses `r = 0.5`. **Which original sequence indices reach the next layer, in what order?** After the prediction, give the visual-only row IDs for the pending features. Repeat with B and C tied at the cutoff, then with five visual tokens. Where do rounding and tie handling enter?

Inspect [`retained_indices` and `gather_sequence`](../reproduction/GRACE/evaluation/protocols/fastv_runtime.py#L41). Check [the selection tests](../reproduction/GRACE/evaluation/tests/test_fastv.py#L42). Would a length-only test catch swapping B and D?

**F2 · Why this attention score?** What hypothesis lets one text query stand in for the whole prompt? Sketch the shape of the attention scores for one query, four query heads, two KV heads and eight positions. Which keys enter the softmax? Could normalizing over visual keys alone change the ranking after averaging heads? Identify the extra work and check whether the probe writes to the cache.

Inspect [`final_query_scores`](../reproduction/GRACE/evaluation/protocols/fastv_runtime.py#L72) and [the full-attention comparison](../reproduction/GRACE/evaluation/tests/test_fastv.py#L72). Give a question where the proxy might miss a small but important detail.

**F3 · Static cache.** Use F1 in a four-layer decoder with score layer 1. Draw each layer’s input length and cache length after prefill and after one cached decode step. Where does the next token get its position? If retained tokens are renumbered consecutively, which tensor becomes wrong even if generation still runs?

Trace [`StaticFastV.forward`](../reproduction/GRACE/evaluation/protocols/fastv_runtime.py#L136). Explain why [the replay comparison](../reproduction/GRACE/evaluation/tests/test_fastv.py#L105) needs to hold the subset fixed. What additional error could an `r = 1` check catch?

**F4 · Dynamic FastV.** The next output decision ranks A and C highest. Can those tokens return? Draw what survives between decisions, including vision features, generated text, attention state and the selection. Compare two emitted tokens with an immediate end-of-sequence token. How could two methods retain the same fraction yet do very different amounts of work?

Compare [the design](../reproduction/GRACE/evaluation/docs/README_dynamic_fastv.md), [`DynamicFastV.forward`](../reproduction/GRACE/evaluation/protocols/dynamic_fastv_runtime.py#L43) and [the forced re-entry case](../reproduction/GRACE/evaluation/tests/test_dynamic_fastv.py#L44). Design a case where accidentally ranking only the previous survivors passes a single-step test.

## D · DART

**D1 · Relevance or diversity?** What failure of attention-based selection might diversity address? Suppose one pivot points along `(1,0)` and the remaining visual vectors are `(1,0)`, `(0,1)` and `(-1,0)`. Which candidate should a one-slot quota take? Now trace the actual features used to choose pivots and to compare candidates. Which text positions qualify? Which normalization, rotation and DeepStack operations have already happened?

Read [the local method design](../reproduction/GRACE/evaluation/docs/README_feature_reduction.md), [`dart_select`](../reproduction/GRACE/evaluation/protocols/feature_selectors.py#L68) and its caller [`FeatureReduction.forward`](../reproduction/GRACE/evaluation/protocols/feature_reduction_runtime.py#L109). Explain how using the same tensor for both jobs could escape a shape check.

**D2 · Budget audit.** With 192 visual tokens, four image pivots, four eligible text pivots and `r = 0.5`, predict the quota, the number of unique survivors and the actual retention. Repeat with three visual tokens and one eligible text position. If two pivots prefer the same candidate, can iteration order change the set? What would establish whether that is intentional?

Check [the experiment parameters](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/feature_reduction.json), [pinned selector inputs and outputs](../reproduction/GRACE/evaluation/provenance/feature_reduction/selector_fixtures.json) and [fixture comparisons](../reproduction/GRACE/evaluation/tests/test_feature_reduction.py#L48). State which parts of the end-to-end decoder these fixtures exercise.

## S · SparseVLM in two modes

**S1 · Text raters.** Why select text tokens before ranking visual tokens? Suppose each of two visual rows has dot products `[2, 0]` with two candidate text embeddings. Compute the relation scores and select raters. Repeat with all zeros, then with no eligible text. Where is each softmax applied in rater selection versus causal attention?

Compare [`select_raters`](../reproduction/GRACE/evaluation/protocols/feature_selectors.py#L112), [`rater_attention`](../reproduction/GRACE/evaluation/protocols/feature_reduction_runtime.py#L36) and [an independent calculation](../reproduction/GRACE/evaluation/tests/test_feature_reduction.py#L73). Construct a case that detects attention to a future text key.

**S2 · Fixed mode.** For `sparsevlm_fixed`, let the rater-by-visual priority matrix have rows `[.4,.1,.1,.2]` and `[.1,.4,.2,.1]`. At `r = 0.5`, which visual ranks survive? Which choices differ from FastV even when their counts agree? Trace which branches can create recycled groups or another event. Which comparison would isolate the effect of changing the ranking rule?

Inspect [`sparse_plan`](../reproduction/GRACE/evaluation/protocols/feature_selectors.py#L156), [the fixed-mode fixture test](../reproduction/GRACE/evaluation/tests/test_feature_reduction.py#L39) and [the event configuration](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/feature_reduction.json).

**S3 · Adaptive mode.** Explain why the rank of a priority matrix might measure redundancy. For `N = 8`, `r = 0.5` and recycling disabled, derive the survivor counts at ranks 0, 1 and 3. Compare against fixed mode. What changes if a singular value falls just below tolerance? With multiple events, which `N` belongs in the next calculation?

Reconstruct the deletion equation from [`sparse_plan`](../reproduction/GRACE/evaluation/protocols/feature_selectors.py#L156). Check [the rank cases](../reproduction/GRACE/evaluation/tests/test_feature_reduction.py#L84). Explain what rank cannot tell us about whether an answer stays correct.

**S4 · Recycling and lineage.** With the configured fractions, start from ten dropped tokens in score order. Which are eligible for recycling, and how many centers result? For a group containing vectors `[1,2]` and `[3,5]`, compute its replacement. Which position represents it? Trace the corresponding pending DeepStack rows and the original token IDs through a second event.

Read [`density_clusters`](../reproduction/GRACE/evaluation/protocols/feature_selectors.py#L128), [`apply_groups`](../reproduction/GRACE/evaluation/protocols/feature_reduction_runtime.py#L53) and [grouping and disjointness tests](../reproduction/GRACE/evaluation/tests/test_feature_reduction.py#L98). Identify the documented distance convention. Propose an assertion that catches double counting even if the output count is right.

## T · One training image and one optimizer update

**T1 · Find the real entry point.** Which trained model does A1 actually load? Starting from the A1 model path, work backwards to the training method and initial weights. Then trace the launch forwards. Which flags select QAT, the teacher and the loss? Would the word `GRACE` in a checkpoint name establish that distillation ran?

Follow [the A1 configuration](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/experiment.json) → [the export location map](../reproduction/GRACE/evaluation/docs/README_w8_model_locations.md) → [training variants](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment.json) → [`run_training.sh`](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/run_training.sh) → [matrix launcher](../reproduction/GRACE/qwen-vl-finetune/scripts/run_constrained_matrix.py) → [`build_command`](../reproduction/GRACE/qwen-vl-finetune/scripts/run_constrained.py#L59) → [`train`](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/train_qwen_constrained.py#L194). Read the scripts as text only.

**T2 · From a record to a supervised sequence.** Invent one image and two human/assistant pairs. Sketch the message order, placeholders, input IDs and labels. Which tokens carry loss after the next-token shift? What happens if only the first pair fits, or if even that pair is too long? How could a change to the tokenizer break the assistant-span logic?

Trace [`prepare_manifest`](../reproduction/GRACE/qwen-vl-finetune/qwenvl/data/constrained_data.py#L125), [`fit_complete_turns`](../reproduction/GRACE/qwen-vl-finetune/qwenvl/data/constrained_data.py#L91), [message construction and labels](../reproduction/GRACE/qwen-vl-finetune/qwenvl/data/data_processor.py#L142) and [`ConstrainedDataset.__getitem__`](../reproduction/GRACE/qwen-vl-finetune/qwenvl/data/constrained_data.py#L184). Distinguish image file metadata checks from the fields covered by the token hash.

**T3 · Count the tensors.** Use `image_grid_thw = [[1,24,32]]`, patch size 16 and spatial merge size 2. Derive the patch rows, effective pixel area and number of image placeholders. How does the configured pixel cap relate to 576? Does that number fix every example’s length? Predict the first failing check if one placeholder disappears.

Inspect [the recipe](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/recipe.env), [`validate_input` and `preprocess`](../reproduction/GRACE/qwen-vl-finetune/qwenvl/data/constrained_data.py#L53) and [`get_rope_index_3`](../reproduction/GRACE/qwen-vl-finetune/qwenvl/data/rope2d.py#L5). Draw `input_ids`, `labels`, `pixel_values`, `image_grid_thw` and `position_ids` with their axes.

**T4 · Collation and accumulation.** For a single example of sequence length 317, predict the collator’s attention metadata and dtype. How does it differ from a dense 0/1 mask? For 32,768 examples, global batch 128, two workers and microbatch one per worker, derive accumulation steps and optimizer updates for one full epoch. Which seed changes the subset?

Trace [the flattened collator](../reproduction/GRACE/qwen-vl-finetune/qwenvl/data/data_processor.py#L618), [launch arguments](../reproduction/GRACE/qwen-vl-finetune/scripts/run_constrained.py#L59) and [the recorded run](../reproduction/GRACE/experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/experiment_report.md). Distinguish the collator’s general capabilities from the constrained trainer’s permitted settings.

**T5 · Backpropagation.** Draw one update from the model call through loss, backward, accumulation, optimizer step and checkpoint. Which behavior comes from `ConstrainedTrainer`, `GraceTrainer` and the library trainer? For the chosen method, which loss terms can actually reach backward? Which state would be needed to resume exactly?

Read [the training setup and callbacks](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/train_qwen_constrained.py#L94) and [inherited training step, optimizer and loss](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/train_qwen_grace.py#L374). Mark any behavior you have inferred from a dependency whose installed version you have not inspected.

## Q · Quantization, export and deployment

**Q1 · Parameter audit.** Predict which parameters update in the vision tower, merger, language-model base, adapters, scale tensors and output head. Make a table with columns for replacement, `requires_grad`, optimizer membership and learning rate. Why could a module skipped by quantization still be trainable?

Check [`install_adapters`](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/train_qwen_constrained.py#L55), [the freeze order](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/train_qwen_constrained.py#L222), [linear replacement](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/qat_modules.py#L356) and [optimizer groups](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/train_qwen_grace.py#L381). How would you catch a parameter included twice?

**Q2 · The training forward pass.** Draw a single QAT-LoRA linear layer with input width 256 and output width 64. With groups of 128, how many scales are needed? For a toy scale of 0.25, trace weights `0.31` and `40` through scaling, rounding, clamping and reconstruction. Where can gradients flow through rounding? Where is the low-rank update added?

Inspect [the straight-through operation](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/qat_modules.py#L36), [weight quantization](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/qat_modules.py#L169) and [`QATLoraLinear.forward`](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/qat_modules.py#L289). Explain what changes when dropout is disabled.

**Q3 · Export boundary.** For a scalar weight `0.4`, adapter delta `0.4` and unit scale, compare quantizing before adding the delta with quantizing after merging. Follow the actual export order. Which definition of `merge_lora_weights_inplace` does Python bind? What survives in the saved model, sidecar and completion marker?

Inspect [the constrained export](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/train_qwen_constrained.py#L286), [both merge definitions and baking](../reproduction/GRACE/qwen-vl-finetune/qwenvl/train/qat_modules.py#L456). State which artifact you would use to resume training and which to load for A1.

**Q4 · Packed inference.** How can a floating-point export become signed W8 codes? Trace one group from a saved log scale to the linear call. Which operations use BF16, INT8 and FP32? What could change if the exponential ran before the cast? Predict what happens to an off-grid weight, missing scale or unexpected FP16 input.

Inspect [`recover_codes` through `load_w8`](../reproduction/GRACE/evaluation/protocols/qat_w8_runtime.py#L86) and [W8 tests](../reproduction/GRACE/evaluation/tests/test_qat_w8_runtime.py#L19). Explain what reconstructing a rounded export proves about the original training codes and what still needs a packed runtime comparison.

## E · One evaluation image, from row to reported score

**E1 · Input and leakage.** Follow a synthetic MMStar row with an image, question, four options and a gold answer. Which fields enter the chat template? Where is the answer first needed? Compare the generation prompt, truncation, labels, pixel limits and attention mask with T2–T4. What would you inspect if the answer appeared in the prompt?

Trace [row selection](../reproduction/GRACE/evaluation/protocols/image_pilot.py), [image decoding, formatting and processor calls](../reproduction/GRACE/evaluation/MMStar/eval_mmstar.py#L44) and [`BudgetProcessor`](../reproduction/GRACE/evaluation/protocols/token_reduction_runtime.py#L352).

**E2 · Who really runs generation?** Starting at the benchmark’s `model.generate` call, work backwards to where that attribute was assigned. Then trace forward for `dynamic_fastv` and `dart`. Which path loads the model, which embeds pixels, which replaces visual placeholders, and which chooses a reducer? Does pruning reduce the work already spent encoding the image?

Follow [the image worker](../reproduction/GRACE/evaluation/workers/postquant_images.py#L42) → [`worker_body`](../reproduction/GRACE/evaluation/runners/run_token_reduction_matrix.py#L104) → [`MeasuredGenerator`](../reproduction/GRACE/evaluation/protocols/token_reduction_runtime.py#L233) or [`FeatureMeasuredGenerator`](../reproduction/GRACE/evaluation/protocols/feature_reduction_runtime.py#L242) → [`prepare_features`](../reproduction/GRACE/evaluation/protocols/token_reduction_runtime.py#L83). Predict the behavior for one extra visual placeholder.

**E3 · From IDs to a score.** Suppose a prompt has 267 tokens and generation returns a sequence of length 269 containing an answer token and EOS. Which slice is decoded after internal compaction? How are EOS, the output cap, an ambiguous answer and an exception recorded? Could a row’s preliminary `correct` field disagree with the reported score?

Inspect [the benchmark loop](../reproduction/GRACE/evaluation/MMStar/eval_mmstar.py#L147), [`generation_record` and scoring](../reproduction/GRACE/evaluation/protocols/local_scoring.py#L120) and [the interrupted MMStar test](../reproduction/GRACE/evaluation/tests/test_postquant_images.py#L183). Identify what the test mocks.

**E4 · Resume and evidence.** Four workers stop mid-run. Two restart with different GPU IDs. For a completed cell, a partially written row and a failed job, predict what gets skipped, restored, retried or blocked. What binds a row to the right job? Which evidence would you need to trust reuse of a static 004 control?

Compare [`completion` and `pending`](../reproduction/GRACE/evaluation/protocols/postquant_images.py#L203), [row recovery](../reproduction/GRACE/evaluation/workers/postquant_images.py#L24), [dispatch](../reproduction/GRACE/evaluation/runners/run_postquant_images.py#L142) and [the four-to-two CPU simulation](../reproduction/GRACE/evaluation/tests/test_postquant_images.py#L89). Explain why transferring an intact [audit bundle](../reproduction/GRACE/evaluation/docs/README_run_audit_handoff.md) gives different evidence from verifying raw predictions on the server.

## V · Transfer the reasoning to video

**V1 · More than one visual span.** Sketch two frame groups separated by timestamp text. Which positions are eligible for deletion, pivots and raters? Construct scores where a global half-budget keeps both highest tokens from one group. How would independent per-group selection differ? Trace one token across a chunk boundary and a short final chunk.

Inspect [video geometry and streaming](../reproduction/GRACE/evaluation/protocols/video_memory_runtime.py#L26), [the video worker](../reproduction/GRACE/evaluation/protocols/postquant_video_worker.py#L101) and [global selection and compaction](../reproduction/GRACE/evaluation/protocols/video_reducers.py#L16).

**V2 · Chunking and precision.** Why might dynamic video inference require temporary KV state within a single prefix? When must it disappear? If native and streamed BF16 features differ, design a matched-shape test, a cross-shape FP32 comparison and an intentional ordering error. Which outcomes would make you stop the evaluation?

Trace [`video_generate`](../reproduction/GRACE/evaluation/protocols/video_reducers.py#L230), [the vision probe](../reproduction/GRACE/evaluation/tests/check_video_reducers.py#L160), [gate validation](../reproduction/GRACE/evaluation/protocols/postquant_videos.py#L83) and [the corruption tests](../reproduction/GRACE/evaluation/tests/test_video_reducers.py#L114). Separate a numerical hypothesis from evidence of a reducer bug.

**V3 · Sampled scores.** Two sampled questions have expansion weights 9 and 1, the population has ten questions and only the first answer is correct. Compute sample accuracy and estimated population accuracy. Which can you compare to a matched control? Which claim would require a full census?

Check [`weighted_result`](../reproduction/GRACE/evaluation/protocols/postquant_video_worker.py#L161) and [the static review](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/static_004_review_20261213.md).

## C · Independent review using a real returned request

**C1 · Predict the work.** Use MMStar smoke index `0`, with 192 visual tokens, 75 other prompt tokens, 28 decoder layers and two generated tokens. Use the experiment settings, including nominal `r = 0.5` for reducers. For the adaptive exercise take the observed priority rank as 25 at each event. Before opening the telemetry, fill in this table. Sum the numbers of query positions processed across layers and generation decisions. Count the first output decision only once.

| Method | Visual count after each event | Layer inputs for first decision | Layer inputs for second decision | Total token-layer work |
|---|---|---|---|---|
| baseline | | | | |
| fastv | | | | |
| dynamic_fastv | | | | |
| dart | | | | |
| sparsevlm_fixed | | | | |
| sparsevlm | | | | |

**C2 · Try to falsify the trace.** Open row `index = 0` in each file only after C1. Verify the input and output counts, compare `decoder_layer_visual_tokens` and `decoder_token_layer_workload`, then inspect the method-specific event or cache fields. Locate the first divergence if the totals differ. Which two methods can have identical counts while keeping different tokens? Can these files establish that they chose the same IDs?

[Baseline](../reproduction/GRACE/reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/qat_w8/mmstar/baseline_r100/telemetry-000.jsonl) · [static FastV](../reproduction/GRACE/reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/qat_w8/mmstar/fastv_r050/telemetry-000.jsonl) · [dynamic FastV](../reproduction/GRACE/reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/qat_w8/mmstar/dynamic_fastv_r050/telemetry-000.jsonl) · [DART](../reproduction/GRACE/reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/qat_w8/mmstar/dart_r050/telemetry-000.jsonl) · [fixed SparseVLM](../reproduction/GRACE/reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/qat_w8/mmstar/sparsevlm_fixed_r050/telemetry-000.jsonl) · [adaptive SparseVLM](../reproduction/GRACE/reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq/qat_w8/mmstar/sparsevlm_r050/telemetry-000.jsonl)

**C3 · Defend a conclusion.** Does less decoder work imply lower wall time? Identify the cost of selection, vision, replay and decoding. Compare normal generation with the fixed-output timing profile. Decide which claims one request supports, which require matched full evaluations and which require new evidence. Finish by drawing both flows from memory, marking the exact point where training ends and the exact point where reduction begins.

Cross-check [trace validation](../reproduction/GRACE/evaluation/protocols/postquant_images.py#L54), [the audit exporter](../reproduction/GRACE/evaluation/audits/export_postquant_images.py), [the smoke review](../reproduction/GRACE/experiments/qat_w8a16_fastv_576_seed42/image_smoke_review_20261213.md) and [the current plan](../plans/todo_plan.md).

## Optional local checks after predictions

From the Distillation root in a local Python environment with CPU PyTorch, run only the relevant target below during a lesson. The combined command checks all three groups. The linked tiny-model and video tests elsewhere in this guide can require additional dependencies. Read those tests if the matching environment is unavailable.

```bash
cd reproduction/GRACE
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python -m unittest -v \
  evaluation.tests.test_fastv.SelectionTests \
  evaluation.tests.test_feature_reduction.SelectorTests \
  evaluation.tests.test_qat_w8_runtime.W8Tests.test_all_signed_codes_and_learned_scales_reconstruct_bitwise
```

These are synthetic CPU checks. They cannot establish packed GPU parity, model quality or speed. For T1–T5, inspect source and the historical report without invoking the training launcher.

## Checkpoint for the next chat

Ask the tutor to return this filled-in block. Save it wherever you keep study notes and paste it after the starter prompt next time. The next chat should be able to continue without access to this conversation.

```text
GRACE revision and path through workbook
Last ID and phase | independent / with help / revisit
My explanation in two sentences
Prediction vs evidence | file and symbol | tests run or read only
Open discrepancy or misconception to revisit
Next ID and one unanswered question | hints already used
```
