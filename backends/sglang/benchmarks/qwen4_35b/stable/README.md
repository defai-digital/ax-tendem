# Repeatability of NVFP4 expert routing on Qwen4-35B

The RTX PRO 6000 measurements in v0.2.17 localized variation to the first target expert layer with equal input activations, router scores, expert IDs and weights at all prefill positions. This experiment reuses the actual packed layer-zero weights and six recorded routing payloads from that run. Stock alignment assigns flattened (token, slot) indices to padded expert blocks. The order of indices inside an expert can change between calls. The two Marlin matrix multiplications consume this alignment and write their results back by route index.

With eight calls per input, all 42 comparisons to the first call changed the live row order and the expert output under the stock settings. The block expert IDs stayed the same. Reusing the exact alignment arrays from the first call made both GEMMs, the activation and the combined expert output repeat. Disabling atomic additions on both GEMMs while rebuilding the stock alignment still produced unequal combined outputs in 27/42 comparisons in the initial instrumented replay. In a second run using the packaged replay script, the stock combined outputs differed in 39/42 comparisons. The full-sort reference and the Triton implementation each had zero differences in 42 comparisons, and their expert outputs matched bit for bit on all six inputs. These counts describe one layer and these six inputs.

The optional Triton kernel writes ascending original route indices inside each expert's existing range. It retains upstream block labels, activation and weight lookup by original index, the inactive prefix, the two published size words and the trailing padding. The existing pinned small-input path already writes stable rows for at most 64 pairs when the expert count exceeds its small-batch threshold. A CPU reference checked 450 GPU alignments across ten sizes, five block widths and three routing distributions. The largest test had 16,384 routes. The reference included filtered routes, empty experts and partially filled blocks.

## Serving repeatability

Six frozen requests (two code, two math and two chat) each ran three times with greedy sampling and a 48-token cap on each lane. The table counts prompts with *one identical complete token stream across all three passes*. Each column has six distinct prompts. The stock direct control in the first row also collected a one-time packed-weight capture.

| Target control | Direct | Public DFlash2 | Ranked Tendem |
| --- | ---: | ---: | ---: |
| Stock alignment, capture run | 0/6 |  |  |
| Canonical full sort | 5/6 | 3/6 | 3/6 |
| Canonical Triton | 2/6 | 2/6 | 4/6 |
| Canonical Triton, ordered GEMM reductions | 2/6 | 3/6 | 5/6 |

The initial five reported token IDs and log probabilities varied on all six stock direct prompts. All three canonical controls repeated those initial five IDs and probabilities on every prompt and lane. Later tokens could still differ. With canonical Triton and ordered reductions, ranked equaled the corresponding direct answer on 9/18 samples, public on 8/18. The full-sort and Triton implementations produced the same layer-zero expert output in offline replay. Their individual serving launches above do not establish a speed or stability ranking between them.

## 24-prompt comparison with canonical routing and ordered reductions

On the frozen CUDA confirmation panel, six interleaved orders per prompt measured public DFlash2 at **293.11 tokens/s** and ranked Tendem at **293.74**. The ranked gain was +0.21% with a domain-stratified prompt-bootstrap 95% interval of −2.65% to +2.94%. Compact measured 283.47 tokens/s. The target switches were active for every serving lane. Six new direct generations per prompt supplied the quality control.

| Natural-stop metric | Direct | Public DFlash2 | Ranked Tendem |
| --- | ---: | ---: | ---: |
| Same complete output in all six passes | 6/24 | 9/24 | 7/24 |
| Exact matches to same-pass direct | | 60/144 | 61/144 |
| Executable HumanEval | 6/48 | 6/48 | 6/48 |
| GSM8K final number | 15/48 | 17/48 | 17/48 |
| English item or sentence count | 12/12 | 12/12 | 12/12 |

In the earlier stock-target launches, the same-output counts were 3/24, 2/24 and 3/24 for direct, public and ranked. Public and ranked had 28/144 and 43/144 matches to direct. The earlier ranked gain over public was +4.08% on this panel. Independent target launches, different trajectories and variation in direct math scores limit attribution across experiments. The paired result on the modified target leaves its ranked-head speed advantage unresolved. Both target switches remain experimental. [Measurement summary](results.json)

### Cost of the target-side control

On identical inputs of 33 to 278 tokens, an isolated graph replay of the first expert layer took 0.150–0.292 ms with stock routing. The explicit canonical kernel added 0.063–0.109 ms per layer call across the six shapes. Enabling ordered reductions as well added 0.063–0.115 ms over stock. Timing used all six orders of the three implementations, eighteen samples per arm per shape and twenty replays per sample. The explicit second pass over the aligned rows has a measurable cost. These layer times exclude the rest of the target and any HTTP work.

### First decode step after matching prefill

An eager direct replay hashed all available rows at the embedding, selected attention and MoE hooks, and block outputs. All recorded prefill values matched on 12/12 repeat comparisons across six prompts. On the first singleton decode step, all six prompts still had identical token histories. Eight of twelve comparisons already had a differing activation. Depending on the comparison, the first differing hook was a linear-attention output, an MoE gate or an expert output. These hook locations bound the divergence and do not identify a single kernel. CUDA graph replay was disabled for this probe.

A separate eager run read the active GDN cache slot on entry to the first singleton step before the layer updated it. Across six prompts, 30 GDN layers and two repeats against the first pass, the stored convolution state matched in **360/360** comparisons and the temporal state matched in **360/360**. The incoming QKVZ projection differed in 62/360 comparisons and the BA projection in 61/360. The measured state at this boundary is repeatable. The earliest operation changing a singleton activation remains open. [Raw requests, kernel timings and both eager traces](https://github.com/defai-digital/ax-tendem/releases/download/v0.2.18/qwen4-35b-marlin-evidence.tar.gz)

## Reproduce

Use the pinned SGLang source, target, CUDA environment, public drafter, ranked basis and prompt plans from the parent benchmark. Set `STUDY` to this directory's absolute path. The overlay is experimental and limited to non-EP NVFP4 Marlin on the tested single-request setup. Run the kernel test with the Python environment that imports that SGLang build.

```sh
git -C "$SGLANG_SRC" apply --check "$STUDY/stable-marlin.patch"
git -C "$SGLANG_SRC" apply "$STUDY/stable-marlin.patch"
export PYTHONPATH="$STUDY${PYTHONPATH:+:$PYTHONPATH}"
python "$STUDY/check_alignment.py"
export AX_TENDEM_STABLE_NVFP4_ROUTES=1
export AX_TENDEM_ORDERED_NVFP4_REDUCE=1
```

The first switch enables canonical route ordering. The second independently disables Marlin atomic addition for NVFP4, including singleton decode. Set these before starting the server. Use the parent benchmark's same-server crossover commands with these variables to evaluate the public and learned draft heads on this target configuration. The study keeps target arithmetic identical across competing heads.

For the offline replay, use the expert input directory produced by the v0.2.17 trace procedure. To capture the layer's packed weights on the same build, start a separate diagnostic direct server after applying `capture-weights.patch` to the pinned runner. Set `AX_TENDEM_CAPTURE_INPUTS` to the full path of the expert input directory and `AX_TENDEM_CAPTURE_WEIGHTS` to a new local file path. Send the six original prompt token sequences. The helper saves the effective arguments once, on a matching eager prefill. These arguments include model weights and stay on the measurement host. Remove that capture patch and unset both capture switches before measurement. For offline replay, also unset both target arithmetic switches to start from stock alignment.

```sh
python "$STUDY/replay_stages.py" "$WEIGHT_CAPTURE" "$EXPERT_INPUTS" > replay.json
```

The replay records the row and expert order consumed by the GEMMs, the gate/up projection, the gated activation, the down projection and the final expert output. It compares stock and fixed alignments, GEMM atomic flags, a full-sort reference and the Triton implementation on the same inputs. The copies and synchronizations in this diagnostic preclude latency claims.

## FP8 nomination on a repeatable target

On one RTX PRO 6000 Blackwell (SM120), Tendem used the public RadixArk drafter with its learned rank-512 readout. Only the first candidate search used FP8. All seven slots shared a pool of nominees, which the original BF16 head rescored. For each speculative launch, two independently captured public graphs, the BF16 learned head and the FP8 learned head shared the same target and server. A separate direct server ran each panel twice. Each route used canonical NVFP4 routing, ordered Marlin reductions and the fixed-order short-row hyperconnection. The bounded-QSA bypass was off.

| Frozen panel | Output limit | Public DFlash2, tokens/s | Tendem FP8, tokens/s | Gain over public (95% interval) | FP8 gain over learned BF16 |
| --- | --- | ---: | ---: | ---: | ---: |
| 24 prompts | Natural stopping | 292.39 | 300.01 | +2.61% (+2.13% to +3.02%) | +0.57% |
| 36 prompts | Natural stopping | 278.79 | 287.15 | +3.00% (+1.44% to +4.75%) | +0.51% |
| 24 prompts | Exactly 64 tokens | 239.45 | 250.91 | +4.79% (+3.32% to +6.84%) | +0.65% |
| 36 prompts | Exactly 64 tokens | 241.46 | 252.77 | +4.68% (+2.68% to +7.39%) | +0.70% |

Throughput is total output tokens divided by summed HTTP request time. The public column pools both public graphs and both launches. The FP8 head improved on each panel in each launch. Both frozen panels have been used in prior revisions. Intervals resample whole prompts within domains and are conditional on these launches. All 480 speculative output pairs matched across the two fresh launches. FP8 matched the learned BF16 head on all 240 requests across both launches and stopping policies. Against direct greedy decoding at natural stopping, FP8 matched 12/24 and 14/36 complete outputs per launch. Direct itself repeated all 60.

| Natural-stop task checks per launch | 24 prompts, FP8 / public / direct | 36 prompts, FP8 / public / direct |
| --- | --- | --- |
| Executable HumanEval | 1/8 · 1/8 · 1/8 | 1/12 · 1/12 · 1/12 |
| GSM8K final answer | 3/8 · 3/8 · 3/8 | 7/12 · 7/12 · 6/12 |
| English response count | 2/2 · 2/2 · 2/2 | 3/3 · 3/3 · 3/3 |

These short prompts cover batch-one greedy serving with a 1,024-token context. The chat score checks only specified English response counts. Host-to-host variation is unmeasured. The separate blinded language check below also scores intent and completeness. In the isolated candidate search and rerank, FP8 took 0.311–0.314 ms per block, BF16 took 0.395–0.396 ms and public took 0.705 ms. Rank 256 retained under 99% of the full head's top-16 IDs on the recorded calibration inputs. Rank 512 retained 99.27–99.34% and covered the top ID on every sampled slot. [Readout profile](../paired/fp8-profile.json) · [Serving metrics and task counts](serving-results.json) · [Raw requests and token IDs](https://github.com/defai-digital/ax-tendem/releases/download/v0.2.20/qwen4-35b-cuda-serving-evidence.tar.gz)

### One drafter per server

Four independent launches served Tendem FP8, public DFlash2, public DFlash2 and Tendem FP8. Each launch warmed its request shapes and served both panels in both stopping modes. This uses the ordinary SGLang inference path with one resident draft graph. The numbers below describe the same host, experimental target, batch size and context limit as the four-head experiment.

| Panel | Length | Public, tokens/s | Tendem FP8, tokens/s | Gain (95% interval) | Gain by launch pair |
| --- | --- | ---: | ---: | ---: | ---: |
| 24 | Natural | 275.60 | 294.96 | +7.02% (+4.06% to +9.75%) | +11.10%, +2.81% |
| 24 | 64 tokens | 224.61 | 245.23 | +9.18% (+6.61% to +11.57%) | +12.84%, +5.36% |
| 36 | Natural | 269.33 | 278.76 | +3.50% (+1.02% to +6.00%) | +3.81%, +3.18% |
| 36 | 64 tokens | 232.38 | 243.43 | +4.76% (+1.43% to +8.27%) | +5.08%, +4.41% |

Across the two configurations, 480/480 token streams matched the corresponding same-head, same-prompt outputs from the four-graph benchmark. The first standalone FP8 smoke also matched direct on 18/18 short requests. A prompt-bootstrap interval describes variation across prompts on this host. More independent hosts are required to estimate hardware and launch variability.

### Blinded language check

MiniMax M4, GLM 5.4 and Qwen4 Max independently scored the natural-stop answers to ten English chat and ten multilingual requests. Each judge saw 61 unique prompt–answer pairs in shuffled order, without model labels, covering four routes. Identical decoded answers to the same prompt received one score per judge. The rubric required a complete, usable answer that followed the requested language, intent and explicit constraints. The three judges agreed on 54/61 answers.

| Majority pass count | Direct | Public DFlash2 | Tendem FP8 | Tendem W4A16 |
| --- | ---: | ---: | ---: | ---: |
| English chat | 5/10 | 6/10 | 6/10 | 5/10 |
| Multilingual chat | 4/10 | 6/10 | 5/10 | 5/10 |

This exploratory model-judged screen provides a separate check on ten prompts per group. Direct, public and FP8 used the first stable four-head or direct launch. W4A16 used its first independent stable launch. The release includes the rubric, anonymized items, mapping and individual ballots. Human evaluation and a larger multilingual test remain open.

### Run the FP8 readout

Use the parent benchmark's pinned SGLang checkout, target, RadixArk draft checkpoint, tokenizer and server arguments. Set `BENCH` to the absolute path of the parent benchmark directory and `BASIS` to the released weights. Apply `ranked-head.patch`, `stable-marlin.patch` and `stable-hc.patch` once to the source imported by the server. The normal single-head SGLang server uses these settings.

```sh
export PYTHONPATH="$BENCH/stable:$BENCH${PYTHONPATH:+:$PYTHONPATH}"
export AX_TENDEM_STABLE_NVFP4_ROUTES=1 AX_TENDEM_ORDERED_NVFP4_REDUCE=1 AX_TENDEM_STABLE_HC=1
export AX_TENDEM_CUDA_BASIS="$BASIS" AX_TENDEM_CUDA_NOMINATION=fp8
```

As of v0.2.21, the FP8 loader packs at most 4,096 rows at a time using one scale for the whole vocabulary. On the RTX PRO 6000, attaching the readout to an already-loaded BF16 output head added a peak of **406.5 MiB** of live PyTorch allocations, down from **1,248.5 MiB** in v0.2.20. The corresponding incremental peak reserved by PyTorch fell from 1,270 MiB to 420 MiB. With a PyTorch allocation limit set 640 MiB above the initial reserved memory, v0.2.20 ran out of memory and v0.2.21 initialized successfully. Both produced the same packed table and scale with sufficient memory. These figures cover initialization on the pinned 248,320 × 512 table and exclude model loading, KV cache and graph capture.

The single-head path logs `TENDEM_FP8_RANKED_HEAD_ACTIVE rank=512` on initialization. For the four-head benchmark apply the parent's `paired/paired-graphs.patch` as well. The driver selects and checks its own controls. Set `PLANS` to the absolute path of `backends/mlx/benchmarks/qwen4-35b`.

```sh
python "$BENCH/stable/repeat_heads.py" --target "$TARGET" --parent "$DRAFT" --basis "$BASIS" \
  --paired-shortlist "$PLANS/tendem-multilingual-shortlist.json" --output ./cuda-four-heads \
  --plans "$PLANS/ranked-head-confirmation.json" "$PLANS/ranked-head-holdout.json"
python "$BENCH/stable/analyze_heads.py" ./cuda-four-heads \
  "$PLANS/ranked-head-confirmation.json" "$PLANS/ranked-head-holdout.json"
```

### Quantizing the five draft MLPs

The weight-only experiment packs all 15 gate, up and down projection matrices in the public drafter's five MLPs using AX Quant W4A16. The learned readout uses BF16 nomination in this experiment. The safetensors file shrank from 790,326,352 to 519,011,720 bytes (34.33%). Conversion on two hosts produced the same SHA-256, `9fdd116be15fa7caf7e6d0aa813147a770ad3f437ff642e27b5de42a8fe5bd49`. The target pack is identical between arms.

On the stable target, W4A16 served 314.26 vs 291.39 tokens/s on the 24 natural-stop prompts (+7.85%, 95% interval +5.52% to +10.52%). On the 36-prompt panel it served 285.09 vs 278.13 (+2.50%, −0.01% to +5.01%). The fixed-64 differences were +5.04% (+2.05% to +8.11%) and +2.43% (−2.19% to +7.24%). All its outputs repeated. Its holdout math score was 6/12, compared with public's 7/12 and direct's 6/12. On the original target its natural-stop gains were +3.19% and +7.80%, with a one-answer change between repeats on each math panel. These results support W4A16 as a smaller optional draft artifact. The benchmark pairs W4A16 weights with BF16 nomination. The combined W4A16 and FP8 experiment is reported below.

Use AX Quant revision `cbdeb5c7fa0f439f7e6ebf5f17ec29ef4b8d5beb`. Set `AXQUANT` to that checkout. The runner requires the import hook in the converter's `draft_quant` directory for the pinned SGLang version. It verifies the draft artifact and the quantization method of every fused MLP.

```sh
CONVERTER="$BENCH/../../results/rtx_pro_6000_tendem_nvfp4"
PYTHONPATH="$AXQUANT/src" python "$CONVERTER/nvfp4_drafter.py" \
  --source "$DRAFT" --config "$DRAFT/config.json" --out ./qwen35-w4a16 \
  --algo W4A16_NVFP4 --axquant "$AXQUANT"
export PYTHONPATH="$CONVERTER/draft_quant:$BENCH/stable:$BENCH${PYTHONPATH:+:$PYTHONPATH}"
python "$BENCH/stable/compare_drafters.py" --stable-target --target "$TARGET" --parent "$DRAFT" \
  --quantized ./qwen35-w4a16 --basis "$BASIS" --output ./cuda-weightonly \
  --plans "$PLANS/ranked-head-confirmation.json" "$PLANS/ranked-head-holdout.json"
python "$BENCH/stable/analyze_drafters.py" ./cuda-weightonly \
  "$PLANS/ranked-head-confirmation.json" "$PLANS/ranked-head-holdout.json" --stable-direct ./cuda-four-heads
```

Removing `--stable-target` reproduces the original-target experiment. Both experiments alternate independent Tendem, public, public and Tendem launches, with one resident drafter per server. Each measured request uses the same prompts and caps as the four-head experiment.

For a standalone FP8 crossover, pass `--fp8-head` in place of `--quantized ./qwen35-w4a16`, choose a fresh output directory, and select `--variant fp8` when running `analyze_drafters.py`. Each Tendem server verifies the rank-512 FP8 activation marker. The public controls use the original full head. Score natural stops with the parent quality command and `bounded/quality.py --layout fp8`; `--layout stable` selects the four-head data and `--layout weightonly` selects the W4A16 data.

### W4A16 drafter with FP8 nomination

Run the standalone comparison above with both `--quantized ./qwen35-w4a16` and `--fp8-head` and choose a new output directory. Use `--variant combined` in the analyzer and `--layout combined` in the task scorer. Keep the experimental hook on the server's Python path as for the weight-only run. The combined lane must report both its five W4A16 MLPs and its rank-512 FP8 readout. Each public control uses the pinned public weights and the stock head.

Use the same stable target, 24- and 36-prompt plans, natural stopping and fixed-64 controls, and candidate–public–public–candidate order as the earlier standalone comparisons. Report both launch pairs and the paired interval for each panel. Compare the combined route with the public drafter on this host. Estimating the marginal contribution of either component requires a same-host component control.

For two independent direct controls on the same host, run `stable/repeat_heads.py --direct-only` with the same target, parent, basis and two plans, and a fresh output directory. Pass this directory to the draft analyzer with `--stable-direct` to count exact output matches. Use the task scorer with `--layout direct` to score the direct answers.


### Combined CUDA results on a second RTX PRO 6000

The 16-prompt Evolution replication served 146.40 tokens/s with direct decoding, 315.91 with public DFlash2 and 323.89 with the FP8 head on public draft weights. FP8 gained 2.53% over public (paired 95% interval +1.52% to +3.44%). The previous host measured +3.25%. On the separate 384-token quality pass, direct passed 8/16 and both speculative routes passed 6/16. None reached the cap.

| W4A16 draft with FP8 nomination | Combined tokens/s | Public tokens/s | Paired gain (95% interval) |
| --- | ---: | ---: | ---: |
| 24 prompts, natural | 317.47 | 292.06 | +8.70% (+6.80% to +10.86%) |
| 36 prompts, natural | 288.37 | 278.47 | +3.55% (+1.03% to +6.06%) |
| 24 prompts, fixed 64 | 253.62 | 238.48 | +6.35% (+3.45% to +9.33%) |
| 36 prompts, fixed 64 | 248.74 | 240.40 | +3.47% (−0.99% to +8.11%) |

On natural stops, verification rounds across the two launches fell from 1,062 to 970 on the 24 prompts and rose from 1,960 to 1,984 on the 36 prompts. The largest reversal was multilingual, from 66 fewer rounds on the 24-prompt panel to 32 more on the 36-prompt panel. These measurements cover a single request at a time and a 1,024-token context limit.

In both launches the combined route matched the direct control's task counts on the graded coding, math and chat subsets of each panel. On the 36-prompt panel all three scored 1/12 on executable coding, and the combined route and direct scored 6/12 on math versus public's 7/12. The chat grader covered three explicit count constraints on this panel. The combined route matched direct token-for-token on 11/24 and 15/36 natural outputs per launch. Across both launches and stopping modes, its 240 output streams and verification counts also matched the archived stable W4A16 run with BF16 nomination. This cross-host comparison concerns output and round counts. The separate speed contribution of FP8 on the W4A16 draft still needs a same-host timing comparison.

The SGLang drafter load line reported 1.04 GB for W4A16 and 1.28 GB for public before graph capture. Peak serving memory was not measured. The combined route remains opt-in. [Per-panel results, direct controls, code and math grades and artifact digests](combined-host-results.json)

### What changed on the multilingual requests?

A separate untimed experiment captured the seven proposals and their top-16 candidate sets on every verification round. The ten multilingual requests reproduced the outputs, round counts and acceptance histograms from both earlier launches of each route. Per launch, combined W4A16 + FP8 saved 33 rounds on the four confirmation requests and used 16 more on the six holdout requests. Splitting each request's change in `output tokens × rounds per output token` symmetrically gives the following signed contributions.

| Multilingual subset | Change in rounds | From output length | From rounds per output token |
| --- | ---: | ---: | ---: |
| Confirmation, four prompts | −33 | −17.33 | −15.67 |
| Holdout, six prompts | +16 | +11.41 | +4.59 |

We also replayed identical input token IDs from direct-decoding prefixes every four tokens up to offset 44. These two-token probes use fresh prefills. On the holdout, both routes reproduced the direct anchor and next token at 57 of 65 offsets. Both pools contained the target at the same 43 offsets. Both selectors chose it at 31 offsets and only the combined selector chose it at two more. On confirmation, 36 of 38 offsets matched direct; the pools agreed on all 36, including 27 hits. The ten excluded probes agreed between draft routes but differed from the archived direct continuation. Results describe the first proposal slot on these short, selected prompts. Naturally diverging trajectories and later proposal slots can behave differently. [Per-request counts and input digests](multilingual-trace-results.json)

To reproduce, apply `stable/multilingual-trace.patch` to the stable SGLang checkout, then run `stable/multilingual_trace.py` with the same target, public parent, basis, quantized draft and plans as the combined experiment. Pass its archived direct control directory via `--direct` and a fresh `--output` directory. Run `stable/analyze_multilingual_trace.py TRACE_DIRECTORY COMBINED_DIRECTORY DIRECT_DIRECTORY`. The analysis checks the published response digests. Remove the diagnostic overlay before timing.

### FP8 nomination width experiment

With the target, W4A16 draft, learned basis, exact BF16 reranking and top-16 selector held fixed, compare 512 versus 1,024 nominees per slot. The narrower pool halves the rows gathered for reranking before duplicate masking. Use the original 24- and 36-prompt panels, natural stopping and fixed 64, in 512/1024/1024/512 fresh-server order. Require positive paired 95% lower bounds on both natural panels and matching outputs, verification counts and task scores before recommending this as a drop-in optimization. The released configuration uses 1,024. Run `stable/compare_nominees.py` with the same arguments as the combined comparison except `--stable-target` and `--fp8-head`, which are implicit.

| Panel and stopping rule | 512 nominees, tok/s | 1,024 nominees, tok/s | Paired change (95% interval) | Identical output pairs |
| --- | ---: | ---: | ---: | ---: |
| 24 prompts, natural | 321.74 | 319.62 | +0.66% (+0.37% to +0.96%) | 48/48 |
| 36 prompts, natural | 292.67 | 290.54 | +0.73% (+0.47% to +1.02%) | 70/72 |
| 24 prompts, fixed 64 | 255.64 | 254.46 | +0.46% (−0.06% to +1.02%) | 46/48 |
| 36 prompts, fixed 64 | 253.61 | 251.02 | +1.03% (+0.39% to +1.98%) | 70/72 |

Keep 1,024 nominees as the default. The narrower pool reproduced the released output in 234 of 240 paired comparisons across both launches and stopping rules. Both widths earned the same graded scores on both passes. Each fresh 1,024 control reproduced all 120 archived token streams and verification counts. These marginal speed changes use the released combined configuration as their baseline. The follow-up study will test projection rank and pool width together on fresh prompts. [Width results and raw run digests](nominee-width-results.json) · [Optuna study plan](optuna-plan.md)

## Preparing the independently fitted compact MTP for CUDA

The MLX compact release contains 31 BF16 tensors under Qwen's original `mtp.*` names. The NEXTN preparation command uses those same weight bytes. It copies the pinned unquantized Qwen config and sets `text_config.moe_intermediate_size` to 256, matching the fitted routed experts. The shared expert retains width 512. The pinned SGLang config normalizer maps the upstream architecture to Qwen4Exp and selects its one-layer MTP class when loading the draft. The single-GPU worker shares the target embedding and vocabulary head. This CUDA configuration therefore uses the target's vocabulary head and differs from the four-bit draft-only readout on MLX. Local verification covered 33 target shard hashes and all 31 BF16 MTP tensor names. Only the two routed expert tensors changed shape. CUDA load, greedy correctness, memory and throughput still require a live trial. The result compares the full serving configurations; attributing a speed difference to width alone also requires checking the effective full and compact draft kernels. [Checked tensor shapes and hashes](compact-preflight-results.json)

```sh
python "$STUDY/compact_mtp_bundle.py" --config "$QWEN_BF16/config.json" \
  --bundle "$RELEASED_COMPACT" --output "$WORK/compact-nextn"
python "$STUDY/native_mtp.py" --target "$TARGET" --plan "$PLAN" \
  --compact-draft "$WORK/compact-nextn" --output "$WORK/native-compact-crossover"
```

Use the unquantized config at Qwen revision `849378c8db0d4537b7c6731738147378729d8920` and the unpacked v0.3.5 compact release directory, including its notice and license. The compact trial also accepts the public CUDA target from AutomatosX at revision `a54dabc6b3116125647acbcc3f1ad2dfe9736064` or `62609692d6ce2d0844912a4295d58276d97ff300`. Their manifests differ in the README entry only. The trial checks the target config, index and every declared weight shard and records the selected target manifest. Both the source config and compact checkpoint are hash-checked. The trial holds target arithmetic, rank count and one proposal per verification fixed; it warms and repeats direct, full MTP and compact MTP in reverse order. The existing optional public and released DFlash2 arguments add those controls. It records natural stops and fixed-64 results separately. The compact arm requires its exact path and the native MTP class in the server log; a skipped tensor warning invalidates the run. [Upstream Qwen config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json) · [Fitted checkpoint](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.5)

The same crossover accepts the fitted 384-channel BF16 research checkpoint. Prepare it from the original MLX captures, then supply its two fitted files and the license and notice from the 256 release. Both widths come from the same Qwen revision and fitting procedure. The exporter checks separate hashes for the weight, provenance and config at each width. A cached export also verifies its source bundle. The native worker uses the CUDA target's vocabulary head, so the MLX timings do not predict the CUDA timings. [384-channel fit and MLX results](../../../../mlx/benchmarks/qwen4-35b/compact-width.md)

Local preparation verified 33 target shard hashes and all 31 MTP tensor bindings. The 29 tensors outside the two routed expert tensors matched the target byte for byte. Both width mismatches were rejected. A local CLI rehearsal checked the real target, tokenizer, both bundles, launch order and one-step settings with the server calls substituted. Actual CUDA loading, output equivalence, memory and throughput are outstanding. [Preflight receipt and raw MLX results](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.8/qwen4-35b-native-width-measurements.tar.gz)

```sh
mkdir -p "$WORK/width384-source"
cp "$WORK/width384/fitted/mtp.safetensors" "$WORK/width384/fitted/compact-mtp.json" "$WORK/width384-source/"
cp "$RELEASED_COMPACT/LICENSE" "$RELEASED_COMPACT/NOTICE" "$WORK/width384-source/"
python "$STUDY/compact_mtp_bundle.py" --channels 384 --config "$QWEN_BF16/config.json" \
  --bundle "$WORK/width384-source" --output "$WORK/width384-nextn"
python "$STUDY/native_mtp.py" --target "$TARGET" --plan "$PLAN" \
  --compact-draft "$WORK/compact-nextn" --wide-compact-draft "$WORK/width384-nextn" \
  --output "$WORK/native-width-crossover"
```

### Matched width and target precision

The standalone crossover accepts `--block-size 4` or `--block-size 8` (default).
Both the public control and Tendem use the selected width. Width four nominates
from three real hidden rows and width eight from seven. The FP8 projection pads
the row count to 16 for the matrix kernel, then removes padding before candidate
selection. The BF16 reranker only reads nominees from real positions.

Use `--paired-request-order` to give each pair of launches the same shuffled
prompt order and the same sequence of natural-stop and fixed-length requests.
The second pair uses a different shuffle and reverses which drafter runs
first. The four order IDs are saved in `regime.json` so they can be checked
against the per-request receipts.

Pass `--bf16-target` with the official Qwen4-35B-A3B snapshot at
`849378c8db0d4537b7c6731738147378729d8920` to check its config, tokenizer,
index and 33 source shard hashes. The default checks the existing AX Quant
NVFP4 target. Select drafter MLP precision separately with `--quantized`.
Each output directory records target precision, drafter precision, block size
and nomination precision in `regime.json`. Compare both widths against the
public drafter at the same target precision. Report generation results and
direct agreement before using a candidate as a default.

On a separate RTX PRO 6000, the first two requests in each of four domains from the
24-request confirmation panel ran at both widths. The target used the AX Quant
NVFP4 expert pack, both backbones used public BF16 weights, and Tendem used the
rank-512 FP8 readout with 1,024 nominees per position. Two mirrored launches
per lane used greedy natural stopping and concurrency one. Each request
contributed its full HTTP time including prefill.

| Width | Public tokens/s | Tendem tokens/s | Relative change (paired 95% interval) | Public / Tendem verification rounds |
| --- | ---: | ---: | ---: | ---: |
| 4 | 240.44 | 249.93 | +3.94% (+3.33%, +4.35%) | 440 / 440 |
| 8 | 262.01 | 266.84 | +1.84% (+0.86%, +2.43%) | 334 / 336 |

Width eight gave higher absolute throughput for both drafters. The four-row
lanes emitted 1,220 tokens each over both launches, versus 1,190 at width
eight. Both widths preserved their own outputs between launches. At width
four all eight Tendem streams matched the public drafter, and one matched
direct. At width eight, seven matched public and two matched direct. The
public and Tendem lanes first diverged from direct at the same output offset on
every request at a given width. Direct served 143.76 tokens/s. The intervals
resample the eight prompts within domain, conditional on these launches.
[Per-route measurements and capture hashes](qwen4-width-pro6000.json)

### Matched width-eight W4A16 confirmation on the same host

With the AX Quant NVFP4-expert target fixed, Tendem used W4A16 for the 15
draft MLP matrices and FP8 for nomination. Public DFlash2 used the BF16
drafter and the full head. Four fresh servers ran in Tendem, public, public,
Tendem order, with the same width, requests and stable target settings.
Rates aggregate output tokens and full request times, including prefill.

| Panel | Stopping rule | Public tokens/s | Tendem tokens/s | Change (paired 95% interval) |
| --- | --- | ---: | ---: | ---: |
| 24 confirmation | Natural | 294.52 | 322.94 | +9.65% (+7.55%, +12.09%) |
| 36 holdout | Natural | 281.60 | 293.06 | +4.07% (+1.46%, +6.70%) |
| 24 confirmation | Fixed 64 | 240.69 | 257.53 | +7.00% (+3.98%, +10.09%) |
| 36 holdout | Fixed 64 | 243.85 | 253.36 | +3.90% (−0.73%, +8.80%) |

Each lane reproduced its own streams for all 60 requests in both stopping modes.
On the 36 natural-stop requests, Tendem emitted 7,070 tokens in 1,984 verification
rounds over the two launches. Public emitted 7,050 in 1,960. On each launch,
Tendem solved 6/12 math problems and public solved 7/12. Both passed 1/12
coding tests and 3/3 scored chat checks. On the 24 requests their grades
agreed (1/8 coding, 3/8 math and 2/2 scored chat). These small task counts do
not establish quality equivalence. The paired intervals resample prompts
within domain on this host. Both natural-stop intervals fall below the 15%
research target. [Full measurements, grades and raw capture hashes](qwen4-combined-pro6000.json)

For a fully BF16 drafter control, pass `--bf16-head` to
`stable/compare_drafters.py` and omit `--quantized`. This keeps both the
backbone and the learned nomination in BF16. Add `--bf16-target` to run
against the pinned official BF16 target. Use `--variant bf16` for
`stable/analyze_drafters.py` and `--layout bf16` for `bounded/quality.py`.

### Crossing target precision with a fixed drafter

The official BF16 target ran the same eight width-eight development requests as
the AX Quant NVFP4-expert target. Each target ran direct, public and AX lanes
twice. Both draft backbones used the same BF16 checkpoint. AX used the same
rank-512 FP8 nomination in both packs. The complete target runs were sequential.

| Target | Direct tokens/s | Public tokens/s | AX tokens/s | AX vs public (paired 95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Official BF16 | 139.60 | 213.99 | 219.67 | +2.66% (+2.48%, +2.75%) |
| AX Quant NVFP4 experts | 143.76 | 262.01 | 266.84 | +1.84% (+0.86%, +2.43%) |

Two of the eight direct outputs agreed between target packs on each launch.
Relative to each target's own direct control, the public and AX lanes both
improved more on the NVFP4 target. These rates include prefill and HTTP time.
[Raw hashes, direct-normalized ratios and within-target agreement](qwen4-target-crossover.json)

### Qwen4 per-layer n-gram embeddings

The Qwen4-35B target hashes adjacent token pairs and triples at layer two. On
this host the official BF16 and AX Quant NVFP4 targets store byte-identical
payloads for all 137 PLE tensors. The 128 BF16 table shards alone occupy
40,960,917,504 bytes (38.15 GiB). Both server configurations placed this
table in pinned host memory. The compatible Tendem draft consumes downstream
target features at taps 19, 23, 27, 31 and 35. Direct, public and AX all
have access to the target's PLE through the same verifier. The experiments
above hold table precision and placement fixed within each CUDA comparison.

The published MLX MXFP4 pack has 128 MXFP8 table shards (group size 32).
The MXFP8 pack has 120 MXFP8 table shards and eight BF16 shards. These counts
come from the Qwen4-35B weight headers, scale keys and per-module quantization
settings. Whole-pack timing cannot identify the benefit of these precision
choices or a cache of recently used PLE rows.
[Target feature capture](../../../../mlx/benchmarks/qwen4-35b/README.md) ·
[Official Qwen4 configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json)

The MLX table weights and scales occupy 19.67 GiB in the MXFP4 pack and
20.82 GiB in the MXFP8 pack. Both counts exclude the other PLE tensors.

### PLE table placement on the RTX PRO 6000

On the same NVFP4-expert target, twelve fresh server launches compared
pinned host and GPU placement for the identical BF16 table. The first two
confirmation prompts in each of four domains ran twice per configuration,
reversing launch and prompt order on the second pass. Rates include prefill and
HTTP time, with one request at a time and a context limit of 1,024.

| Route | Pinned host tokens/s | GPU tokens/s | Change (paired prompt-bootstrap 95% interval) |
| --- | ---: | ---: | ---: |
| Direct | 145.95 | 145.03 | −0.64% (−1.07%, −0.35%) |
| Public DFlash2 | 260.84 | 261.98 | +0.43% (+0.30%, +0.56%) |
| Tendem FP8 nomination | 268.79 | 269.82 | +0.38% (+0.12%, +0.79%) |

Every route reproduced all eight token streams across placements in both
passes. The public route used 334 verification rounds in each placement and
Tendem used 336. Target weight memory reported by the runtime rose from
23.40 to 61.48 GB. For both speculative routes the scheduler's token pool
fell from 2,141,120 to 583,296. Pinned host storage leaves more memory for
serving. These eight prompts on one GPU measure placement only. The predictive
value of an explicit layer-two feature for the drafter remains open.
[Per-route timing, memory and capture hashes](ple-placement-results.json)

With the stable runtime patches above, set `PLAN` to the
[confirmation panel](../../../../mlx/benchmarks/qwen4-35b/ranked-head-confirmation.json).

```sh
python "$BENCH/stable/ple_placement.py" --target "$TARGET" --parent "$DRAFT" \
  --basis "$BASIS" --plan "$PLAN" --output ./ple-placement
python "$BENCH/stable/analyze_ple.py" ./ple-placement
```

### Training on reached verifier decisions

On the deployed NVFP4-expert target, an untimed diagnostic saved the final
draft hidden rows, selected path, top-16 pool and target greedy IDs from
width-eight verification. Reconstruct the response and its acceptance histogram
before selecting training rows. The loss uses reached slots through the first
rejection, trimmed at the output boundary. An out-of-pool target ID enters the
sampled loss as an extra class. Evaluation and serving only use real nominees.

The [frozen calibration panel](../../../../mlx/benchmarks/qwen4-35b/mlp-multilingual-calibration.json)
has 48 training and 12 multilingual validation requests. Fitting one scale
per hidden channel for three epochs changed 1,984 of the 2,048 BF16 entries
in the draft's final RMSNorm. No serving kernel was added. Among 660 reached
validation slots, the original selector accepted 269 proposals. Of its 391
first rejections, the target was inside the candidate pool 195 times and
outside it 196 times. With the candidate pool fixed, unary top-one matches
fell from 247 to 245 even though the sampled loss fell from 3.321 to 3.223.

Four fresh servers tested frozen, fitted, fitted and frozen weights. The fitted
candidate served 148.75 vs 146.13 tokens/s on the 12 validation requests
(+1.79%, prompt-bootstrap 95% interval −2.58% to +7.21%). It used 780 vs 794
verification rounds for the same 1,344 emitted tokens. Both reproduced their
own 12 streams, and none of the 12 streams matched between weights. This
pilot did not demonstrate a repeatable serving gain or quality parity.
[Training and live validation results](verify-norm-results.json)

Apply `verify-norm-trace.patch` to the pinned runtime for the diagnostic.
With `$BENCH` set to this Qwen4 benchmark directory, use the public parent,
verified W4A16 draft, rank-512 basis and the linked calibration file.

```sh
python "$BENCH/stable/capture_verify_norm.py" --target "$TARGET" --parent "$DRAFT" \
  --quantized "$W4" --basis "$BASIS" --calibration "$CALIBRATION" --output ./norm-capture
python "$BENCH/stable/fit_verify_norm.py" --capture ./norm-capture --target "$TARGET" \
  --draft "$W4" --output ./norm-fitted
python "$BENCH/stable/compare_verify_norm.py" --target "$TARGET" --parent "$DRAFT" \
  --quantized "$W4" --basis "$BASIS" --calibration "$CALIBRATION" \
  --fitted ./norm-fitted --output ./norm-dev
```

### PLE as a drafter input on verified prefixes

On the AX Quant NVFP4-expert target, we tested the BF16 PLE lookup for the
last token the target had consumed **before** the round's bonus anchor. At
the first draft round this is the final prompt token. The probe concatenates
the 16 bigram/trigram embedding rows (2,048 values). This is the raw lookup
before the target's gate and convolution.

We froze the actual 16 nominees, successor codebook, and replayed base
scores. A fixed random projection reduced each feature vector to 32
dimensions. A trained 32 × 256 matrix added a correction to the selector
query. Each seed used the same projection and optimization settings for
real PLE, PLE shuffled across distinct requests within each split, and draft
hidden features. Only training requests determined the centering, scaling
and updates. Training used first slots whose reference token occurred in
the fixed pool. Evaluation counted every reached first slot.

| First-slot input | Seed 42 correct / 397 | Seed 43 correct / 397 |
| --- | ---: | ---: |
| Frozen selector | 166 | 166 |
| Real PLE | 164 | 169 |
| Shuffled PLE | 167 | 163 |
| Draft hidden | 170 | 172 |

The 12 multilingual development requests were held out from the 48 training
requests. The frozen replay reproduced all 397 deployed validation choices.
The PLE correction recovered seven correct choices and lost nine at seed 42.
At seed 43 it recovered nine and lost six. This raw lookup probe gave no
consistent incremental benefit. The comparison measures first-slot choices
on the original serving histories. It does not measure new rollouts, a
post-gate target feature, or throughput.
[Per-request validation and training results](ple-selector-results.json)

```sh
python "$BENCH/stable/ple_selector.py" --capture ./norm-capture --target "$TARGET" \
  --draft "$W4" --calibration "$CALIBRATION"
```

### Full-vocabulary recall on the deployed draft trace

A replay on the same RTX PRO 6000 scored the 248,320-token vocabulary for
every reached draft slot. We used the unchanged BF16 language-model head,
FP32 accumulation and BF16 logit rounding. The rank interval allows all
tie-breaks at the cutoff. Of the 196 validation labels missing from the
served pool, zero were guaranteed to enter the full top 16 and two could
enter on a tie. At width 32, 42–45 labels were reachable. At width 64,
77–81 were reachable. The additional labels still need a selector that
can identify them from the actual prefix.

We kept the original 16 candidates, added full-head nominees, and replayed
the frozen predecessor-conditioned selector at the original reached
predecessors. Against the 660 serving choices, width 16 matched 658. Width
32 recovered five correct decisions and lost three. Width 64 recovered
four and lost six. These counts describe fixed histories, including the two
width-16 replay discrepancies. They do not establish an end-to-end benefit
from enlarging the lattice. [Full GPU replay](full-head-recall-results.json)

```sh
python "$BENCH/stable/full_head_recall.py" --capture ./norm-capture \
  --target "$TARGET" --draft "$W4" --device cuda
```

### BF16 target confirmation on the RTX PRO 6000

The official BF16 target and pinned host PLE ran two separate four-launch
crossovers on the same GPU. Each candidate and its public DFlash2 control
used width eight. All rates include prefill and request time.

| Natural-stop requests | AX BF16 draft / BF16 head | Public | AX W4A16 MLP / FP8 head | Public |
| --- | ---: | ---: | ---: | ---: |
| 24 confirmation | 246.59 (+2.09%) | 241.55 | 248.70 (+3.49%) | 240.32 |
| 36 holdout | 230.51 (+2.30%) | 225.33 | 232.13 (+3.16%) | 225.02 |

The holdout prompt-bootstrap 95% intervals were +1.98% to +2.63% for BF16
and +2.07% to +4.18% for the mixed draft. BF16 and public returned identical
token streams and verification counts for all 60 requests in both repeats,
with either stopping rule. The mixed draft matched public on 22/36 holdout
natural streams and rounds in each repeat. All four holdout routes passed
1/12 coding problems, 6/12 math problems and 3/3 graded chat constraints.
The 36-request fixed-64 throughput gains were +1.92% and +2.83%.
[Per-launch results, task scores and hashes](bf16-confirmation-results.json)

### Compare verifier supervision across target packs

We ran the same W4A16 draft and frozen FP8 nomination on both the official
BF16 target and the AX Quant NVFP4-expert target. The 48 train and 12
validation prompts and their order were identical. Each trace replayed
its own output stream and acceptance histogram.

On the multilingual validation set the two runs shared 153 reached prefixes.
The targets chose the same next token on 143. Of the 132 shared prefixes
that were also reached at the same draft slot, 123 had the same target choice,
and 116 had the same draft choice. Average draft hidden-state cosine was
0.9892 on these 132 slots. The BF16 draft decisions matched their own target
at nine positions where the NVFP4 decisions missed theirs. The reverse
occurred twice. These counts condition on prefixes that survived divergence.

On BF16 the raw pre-anchor PLE residual also failed to improve both seeds.
The frozen first-slot replay scored 176/377. Real PLE scored 171 and 173.
The shuffled control scored 175 and 170. [Same-prefix counts](cross-target-prefix-results.json) · [BF16 first-slot replay](ple-selector-bf16-results.json)

```sh
python "$BENCH/stable/cross_target_prefix.py" --bf16 ./bf16-capture --nvfp4 ./norm-capture
```

### Calibrating the W4A16 down-projection scales

Using the original BF16 draft's captured MLP activations on 48 training
requests, we fitted the five packed down projections with AX Quant's
[calibrated scale search](https://github.com/defai-digital/ax-quant/blob/fa4acf1/src/axquant/nvfp4_refinement.py).
It tries the two adjacent E4M3 codes on each side of each W4A16 block scale.
The selection minimizes weight error weighted by the training inputs'
per-channel second moments. It retains the original encoding on ties.

On separate activations from 12 requests (1,472 rows per layer), the sum of
squared projection-output errors over all five matrices fell **21.98%**.
This is a reconstruction measurement on activations captured with MLX.
Throughput and acceptance require fresh serving trials against public and
the original W4A16 route. The old and new files have the same tensor shapes
and data types. [Per-layer results, calibration and checkpoint hashes](refined-down-results.json)

```sh
PYTHONPATH="$AX_QUANT/src" python "$BENCH/stable/refine_draft_scales.py" \
  --parent "$DRAFT" --quantized "$W4" --traces "$MLP_TRACES" \
  --calibration "$MLX_BENCH/mlp-calibration.json" --output ./refined-w4a16
```

Use `--quantized ./refined-w4a16 --refined-scales` with
`stable/compare_drafters.py` for the matched public serving comparison.

For the scale-only control, run `stable/compare_scales.py` with the same
target, public parent, basis, W4A16 and refined checkpoints and the 24-request
confirmation plan. It starts four servers in original/refined/refined/original
order. The two ranked routes use the same FP8 nomination and kernel code.

### NVFP4 draft activation precision on SM120

The same AX Quant NVFP4-expert target compared three independent warm servers
in forward and reverse order. The eight development requests include two
each from coding, math, chat and multilingual tasks. The W4A4 and W4A16
drafts share all packed weight bytes, scale bytes, global weight scales and
the FP8 nomination head. Only the 15 input scale tensors and the declared
MLP kernel mode differ. Calibration used the BF16 drafter on the 48 training
requests, resetting all five MLP range buffers after graph capture. The
measured W4A4 worker loaded five ModelOpt FP4 MLPs.

| Drafter | Tokens/s | Verification rounds, two passes | Change vs public |
| --- | ---: | ---: | ---: |
| Public BF16 DFlash2 | 261.45 | 334 | Reference |
| W4A16 MLP + FP8 nomination | 287.53 | 292 | +9.97% |
| W4A4 MLP + FP8 nomination | 272.97 | 316 | +4.41% |

W4A4 lost 5.06% to W4A16 (prompt-bootstrap 95% interval −7.96% to −2.23%).
All routes repeated all eight outputs. The two quantized routes agreed
with each other on only two prompt outputs per pass. Precision changed the
trajectory and the verification work. Keep W4A16 for the larger comparison.
[Measurements and raw hashes](activation-precision-results.json) · [Five measured MLP ranges](draft-activation-ranges.json)

With the draft quantization hook on the worker's Python path, run
`stable/activation_precision.py calibrate` using the pinned target, BF16
parent, original W4A16 draft, basis, calibration and confirmation plan.
Convert with `nvfp4_drafter.py --algo NVFP4 --input-ranges <output>/ranges.json`
and the same parent and AX Quant checkout as the W4A16 conversion. Supply
the resulting directory as `--w4a4` to `stable/activation_precision.py measure`.
Use `stable/analyze_precision_controls.py <timing-directory> --study activations`
to reproduce the comparison.

### Timing the verifier at matched prefixes

Apply `verify-stage-clock.patch` after `verify-norm-trace.patch` in the pinned
runtime. Run `verify_stage_clock.py` with the same target, public parent, basis
and confirmation plan as the placement study. Supply the original W4A16 draft
with `--quantized` for the NVFP4 target, or use `--bf16-target` for the pure
BF16 route. The runner warms four independent servers at widths 4, 8, 8 and 4.
Eight fixed-length requests run per launch. Stage timing uses six CUDA events,
one final synchronization per round, single-stream static verification and the
draft and target graph paths. These instrumented stage times omit HTTP and
prefill. Compare end-to-end throughput separately on uninstrumented servers.

`analyze_stage_clock.py DIRECTORY` reconstructs each emitted response and its
acceptance histogram. It reports all rounds and the intersection of identical
request, committed prefix and first four verifier input IDs across the four
launches. Width eight includes four additional input rows. A common prefix
can be easier to predict than an unmatched one. Read its sample count alongside
the full distributions before attributing a difference to verifier width.

### Isolating the layer-two PLE contribution

Apply `verified-ple-trace.patch` after `verify-norm-trace.patch` and pass
`--verified-ple` to both `capture_verify_norm.py` and `ple_selector.py`.
On each width-eight verification graph, the probe records the input to the
PLE addition, the PLE contribution after gating and convolution, and the sum
used by the model. It averages each vector over the four hyper-connections
and checks the eight target input IDs against the draft. The experiment fits
the existing first-slot selector correction on each feature separately using
the previous round's last consumed input. Prefill and the current round's
verification labels cannot supply that feature. The shuffled-contribution and
draft-hidden controls use the same requests, capacity and training budget.
Benchmarking a serving change requires a separate run without capture.

### Serving with calibrated W4A16 scales

On the same RTX PRO 6000, four warmed width-eight servers per target ran
Tendem, public DFlash2, public DFlash2 and Tendem in order. Tendem used the
five calibrated draft down projections and FP8 nomination. The public control
used its original draft and head. Both kept the target PLE in pinned host
memory at BF16. Rates include localhost HTTP and prefill with one request in
flight. Intervals resample prompts within domains, retaining both launches.

| Target | Panel | Stop | Public tokens/s | Tendem tokens/s | Gain (95% interval) |
| --- | --- | --- | ---: | ---: | --- |
| BF16 | 24 | Natural | 241.40 | 247.24 | +2.42% (+1.15%, +3.57%) |
| BF16 | 36 holdout | Natural | 225.42 | 231.79 | +2.82% (+1.97%, +3.74%) |
| BF16 | 24 | Fixed 64 | 196.60 | 200.67 | +2.07% (+1.10%, +3.06%) |
| BF16 | 36 holdout | Fixed 64 | 200.38 | 204.73 | +2.17% (+0.94%, +3.35%) |
| NVFP4 experts | 24 | Natural | 295.00 | 312.88 | +6.06% (+3.88%, +8.46%) |
| NVFP4 experts | 36 holdout | Natural | 281.85 | 286.08 | +1.50% (−0.55%, +3.43%) |
| NVFP4 experts | 24 | Fixed 64 | 241.00 | 255.94 | +6.20% (+1.59%, +12.43%) |
| NVFP4 experts | 36 holdout | Fixed 64 | 243.74 | 255.32 | +4.75% (+1.61%, +8.16%) |

All arms repeated their own token streams. On the natural-stop holdout the
BF16 target needed 1,914 Tendem versus 1,902 public rounds across both runs.
The NVFP4 target needed 2,052 versus 1,960. On NVFP4, Tendem solved 6/12
GSM8K tasks and public solved 7/12. On BF16 both solved 6/12. All four
arms solved 1/12 HumanEval tasks and met 3/3 graded chat constraints. No
speed result qualifies for the 15% objective. The 21.98% reduction in
projection error measures reconstruction, and the public comparison changes
both the drafter precision and the nomination head. Use the scales-only
crossover for a causal comparison with the original W4A16 packing.
[Timing, cross-arm token agreement, grades and file hashes](refined-serving-results.json)

Four additional servers isolated the down-projection scales on the NVFP4
target, keeping the W4A16 kernels, FP8 head, prompts and target fixed. On
24 natural-stop requests the original round-to-nearest scales delivered
320.60 tokens/s and the calibrated scales delivered 310.98 (−3.00%, paired
95% interval −5.23% to −0.70%). The calibrated scales needed 1,016 rounds
across two runs versus 970. At fixed length the rates were 254.58 versus
256.04 (−0.57%, −6.40% to +7.36%). Both arms reproduced all 24 outputs
within arm; 11/24 matched between arms in each pass at each stopping rule.
Retain the original scales for this route.
[Scales-only crossover](scale-isolation-results.json)

For an isolated PLE precision experiment, add `--precision` to both
`ple_placement.py` and `analyze_ple.py`. The runner keeps the table in
pinned memory for every arm and makes a temporary model view with only the
text configuration's PLE dtype changed to E4M3. SGLang downcasts the original
BF16 weights on load at unit scale. The analyzer checks each target load log
and pairs direct, public and Tendem within the same storage configuration.
This experiment changes target numerics and requires separate task scoring.

### PLE table reconstruction on reached prefixes

AX Quant replayed the 377 first-slot lookups from 12 held-out multilingual
requests on the BF16 target. The 361 distinct trigram windows include repeat
observations at their measured frequency. Each n-gram head has a 128-channel
table row. E4M3 uses the CUDA loader's unit scale. MXFP8 and MXFP4 use the
MLX quantizer and one scale per 32 channels. For each comparison, only the
table rows change. The same original key and value weights project both sets
of rows with FP32 accumulation.

| Table representation | Lookup relative RMSE | Key projection relative RMSE | Value projection relative RMSE |
| --- | ---: | ---: | ---: |
| E4M3, unit scale | 2.66% | 1.28% | 2.49% |
| MXFP8, group 32 | 2.66% | 1.28% | 2.49% |
| MXFP4, group 32 | 11.55% | 5.59% | 10.82% |

Relative RMSE is the norm of the reconstruction error divided by the norm
of the BF16 reference. It measures the lookup and its two projections before
gating. Token quality, verification rounds and serving speed require a live
target comparison. The score describes these reached rows, and the observed
extrema and per-request figures are included in the receipt.
[Raw metrics](ple-table-precision.json) · [AX Quant reproduction script](https://github.com/defai-digital/ax-quant/blob/6e7023e/scripts/measure_qwen4_ple_precision.py)

### Stage times at matched verifier prefixes

Four independent launches per configuration alternated widths 4/8/8/4 on the
eight development prompts. All reported rounds reproduced the returned tokens
and acceptance histogram. The table uses the intersection of identical
request prefix and first four target input IDs across all four launches.
Each entry averages the two launch means. BF16 uses the BF16 drafter and
nomination. NVFP4 experts use W4A16 drafter MLPs and FP8 nomination.

| Target | Width | Common prefixes | Draft forward ms | Target forward ms | Target share of measured stage time |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 4 | 157 | 1.488 | 8.897 | 83.0% |
| BF16 | 8 | 157 | 1.572 | 11.740 | 86.0% |
| NVFP4 experts | 4 | 41 | 1.290 | 6.907 | 80.9% |
| NVFP4 experts | 8 | 41 | 1.361 | 8.257 | 82.8% |

Workload composition changes with width. Each width-four launch needed 207
rounds on BF16 and 215 on NVFP4, compared with 169 and 175 at width eight.
The intervals measured by CUDA events omit prefill, HTTP time and the
sampling overhead of the instrument. [BF16 stage times](stage-clock-bf16.json) ·
[NVFP4 stage times](stage-clock-nvfp4.json)

On the separate recorded NVFP4 calibration trajectories, we held the measured
width-eight draft and other stage costs fixed and substituted the measured
width-four target time when a round was shortened. A threshold fitted on 48
training requests shortens verification after at most one accepted proposal
in the preceding round, including the initial round. On 12 held-out multilingual
requests it retains 651/660 logged commits and estimates an 11.41% gain over
the full width-eight Tendem route. Always shortening retains 647 and estimates
13.39%. A hindsight choice on these same logged rounds retains all 660 and
estimates 15.16%. These are conditional cost-model estimates on the original
prefixes. They omit changed later histories, scheduling overhead, and HTTP.
A live width experiment is needed to determine throughput. [Counts and costs](width-budget-nvfp4.json)

```sh
python "$BENCH/stable/width_budget.py" --capture ./norm-capture --clocks ./stage-clock-nvfp4.json
```

### Can the drafter use the verified PLE contribution directly?

On the RTX PRO 6000, two target-specific captures each used 48 multilingual
requests for fitting and 12 held out. For the last committed input of each
round, the runtime saved the layer-two hidden state before PLE, its additive
contribution after the gate and convolution, and the resulting hidden state.
Each of these three vectors averages the hyper-connection streams.
Only the *next* round of the same request can use that observation. The first
round is excluded. Each probe reorders the same 16 first-slot candidates.
Counts are correct first proposals on already recorded prefixes.

| Target | Eligible rounds | Frozen | PLE contribution, seeds 42 / 43 | Shuffled contribution | Draft hidden control |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 365 | 169 | 171 / 170 | 168 / 167 | 173 / 167 |
| NVFP4 experts | 385 | 162 | 161 / 160 | 156 / 155 | 166 / 167 |

The aligned contribution beat shuffled features on both targets. Against
the deployed selector, it gained one or two hits on BF16 and lost one or
two on NVFP4. Keep the deployed selector. This comparison tests the extra
predictive value of the feature for this reranker. The target's own PLE
stayed active in every arm. [BF16 per-request results](ple-features-bf16-result.json) ·
[NVFP4 per-request results](ple-features-nvfp4-result.json)

To study the five downstream taps together, apply `fusion-taps.patch` after
`verify-norm-trace.patch` and `verified-ple-trace.patch` on the pinned SGLang
tree. Use `capture_verify_norm.py --verified-ple` with a fresh capture
directory. With pinned SpecForge and AX Quant on PYTHONPATH, run:

```sh
python "$BENCH/stable/fusion_replay.py" --canonical "$CANONICAL" --target "$TARGET" \
    --draft "$W4A16" --capture "$CAPTURE" --calibration "$CALIBRATION" \
    --seed 42 --output ./fusion-seed42
```

The replay checks prompt IDs, anchors, accepted rows, checkpoint identity
and finite features. It reconstructs all 15 deployed W4A16 MLP matrices
and freezes them. A rank-eight update to the existing fusion projection
is folded into its BF16 weights. Evaluation uses both the original nominees
and a freshly computed full-head top 16. Prefix counts end at the first
error or the last available reference position. Request-level serving
comparisons are needed to measure actual acceptance and latency.

### PLE storage precision during serving

On the AX Quant NVFP4-expert target, twelve fresh launches measured the same
eight development requests twice per route at concurrency one. Both PLE tables
used pinned host memory. The FP8 view converts only the 128 BF16 lookup shards
to E4M3 at unit scale in memory. The configuration controls were checked in
every server log.

| Route | BF16 table tokens/s | FP8 table tokens/s | Identical token streams across precisions, each pass |
| --- | ---: | ---: | ---: |
| Direct | 146.14 | 146.68 | 1/8 |
| Public DFlash2 | 260.35 | 271.62 | 0/8 |
| Tendem FP8 nomination | 244.58 | 283.65 | 0/8 |

Using **the same FP8-table target for both drafters**, Tendem gained 4.43%
over public DFlash2 (prompt-bootstrap 95% interval +2.00% to +5.98%).
The within-Tendem comparison between different target precisions gave
+15.97%, with different outputs, 294 versus 336 verification rounds, and a
slow second BF16-table launch (225.04 versus 267.84 tokens/s on the first).
Every arm reproduced all eight of its own outputs. Every launch passed
0/2 coding and 1/2 math cases. This panel has little power to detect
a task-quality regression. Keep the BF16 table as the CUDA reference.
[Per-pass speed, token agreement and same-target comparisons](ple-storage-precision-results.json) ·
[Task grades](ple-storage-precision-grades.json)

On the original 377 BF16 lookup positions, AX Quant also evaluated one
symmetric INT8 code per channel with one BF16 scale per 128-channel row.
Relative RMSE was 0.663% at lookup, 0.315% after key projection and
0.623% after value projection. MLX's eight-bit affine representation with a
128-channel group gave 0.793%, 0.381% and 0.741% respectively. Symmetric
INT8 uses 130 bytes per row versus 256 for BF16 and 128 for unit-scale FP8,
before allocator padding. The opt-in CUDA experiment uses a pinned code
table and a separate pinned array of scales. Run `check_ple_row_kernel.py`
on the patched runtime before testing `ple_placement.py --row-int8`. Use
`analyze_ple.py --row-int8` and task scoring with `bounded/quality.py
--layout ple_int8`. [Relative errors by request](ple-table-precision.json) ·
[AX Quant implementation](https://github.com/defai-digital/ax-quant/blob/bbefdc6/scripts/measure_qwen4_ple_precision.py)

### Fitting the existing five-layer fusion input

Four training runs on the RTX PRO 6000 folded a rank-eight update into the
existing 2,048-by-10,240 fusion projection. Each used 48 training requests
and one update per request. On 12 held-out multilingual requests per target,
the frozen replay reached mean hidden-state cosine 0.99992 on both targets.
Using the full vocabulary for fresh nomination, the frozen replay matched
the deployed first choice at 646/660 reached slots on BF16 and 639/660 on
NVFP4. On BF16, the frozen replay predicted 288 correct tokens and the
folded model predicted 285 and 287 across two seeds. On NVFP4 the counts
were 269 frozen and 269 and 271 folded. These are predictions at reached
positions conditioned on recorded histories. Keep the original fusion weights.
[Per-request results and artifact hashes](fusion-replay-results.json)

### Actual verification widths on multilingual requests

Eight independently started servers ran the same 12 multilingual development
requests on the NVFP4-expert target. Each configuration ran twice with the
launch and prompt order reversed. Each request used its natural stop, and
the timing includes HTTP and prefill. Tendem uses W4A16 draft MLPs and FP8
nomination. DFlash2 uses the public BF16 drafter.

| Verification width | Public DFlash2 tokens/s | Tendem tokens/s | Tendem vs same-width public |
| --- | ---: | ---: | ---: |
| 4 | 156.50 | 164.45 | +5.08% (+1.13%, +8.42%) |
| 8 | 141.06 | 145.81 | +3.37% (−1.20%, +7.85%) |

Width four improved Tendem by 12.78% and public DFlash2 by 10.95%. The
cross-width comparison of Tendem at four against public at eight was +16.58%.
On the BF16 target with BF16 draft and nomination, physical width four
improved Tendem by 18.81% and public DFlash2 by 17.70%. All four arms
produced identical tokens on all 12 requests in both passes. Width four
took 770 rounds across two passes versus 756 at width eight. At the same
width both drafters needed exactly the same number of rounds.

| BF16 verification width | Public DFlash2 tokens/s | Tendem tokens/s | Tendem vs same-width public |
| --- | ---: | ---: | ---: |
| 4 | 135.80 | 139.75 | +2.91% (+2.68%, +3.13%) |
| 8 | 115.38 | 117.63 | +1.95% (+1.82%, +2.08%) |

On NVFP4, each arm repeated all 12 of its own outputs. At width four one
of 12 Tendem outputs matched public DFlash2 in each pass, with a median
common prefix of 23 tokens. Both target panels reached the 56-token cap
on every request. The panel has 12 languages across two topics. The
reported intervals resample requests on this host. The eight mixed-domain
development prompts previously favored width eight overall.
[NVFP4 results](multilingual-width-nvfp4-results.json) ·
[BF16 results](multilingual-width-bf16-results.json)

### Mixed-domain verifier supervision protocol

The supervised training panel draws 48 coding prompts from sanitized MBPP
train, 48 math prompts from GSM8K train and 32 chat prompts from one
UltraChat training shard. An additional eight per source are held out.
Use the Qwen4 AX Quant MLX pack's chat tokenizer with thinking disabled.
The preparation script checks the source bytes and removes exact prompt-ID
matches with the 24- and 36-request speed panels. The source row numbers and
tokenizer hash are retained. The runner pins the digest of the resulting
152-request plan. Outputs are freshly generated by each deployed target.

Apply `soft-teacher.patch` on top of the fusion capture patches. In a diagnostic
TP1 verifier round, record the top 32 target IDs and their log probabilities,
plus the log probability of all other tokens combined. Each row conditions
on the actual preceding proposal tokens. The last reserved row is the bonus
and has no draft prediction. Train with the existing capture and replay tools:

```sh
python "$BENCH/stable/capture_verify_norm.py" --soft-teacher --bf16-target \
    --parent "$DRAFT" --target "$BF16_TARGET" --basis "$BASIS" \
    --calibration "$MIXED" --output ./bf16-teacher
python "$BENCH/stable/fusion_replay.py" --canonical "$CANONICAL" --target "$BF16_TARGET" \
    --draft "$DRAFT" --capture ./bf16-teacher --calibration "$MIXED" \
    --objective soft --seed 42 --output ./bf16-soft-42
```

The NVFP4 target uses `--quantized "$W4A16"` in the capture command,
the same W4A16 draft in replay and FP8 nomination during deployment.
BF16 uses the BF16 draft and nomination. Each fitted model changes only the
fusion projection. At full vocabulary, `hard` trains on the actual target
argmax and `soft` preserves the teacher's top probabilities plus tail mass.
Both use reached positions. With `soft_branch`, up to one quarter of those
positions are exchanged for valid post-rejection rows within the same
request; the verifier labels follow that draft's own history. The number of
gradient positions and optimizer updates stays equal across these three
objectives. All validation metrics still use the original reached positions.
The student scores the full vocabulary during training and uses the actual
shortlist at inference. New weights require an independent serving comparison.


The prespecified live comparison uses the reached soft objective, seed 42, on
both targets. Run `compare_drafters.py --folded-fusion "$FIT"` with the
existing BF16 or combined setup, width eight, and the original confirmation
and holdout plans. The runner validates the original target, draft and fit
hashes, then builds a temporary candidate from the original weights with
only `fc.weight` replaced. The public lane loads the original public
checkpoint. Compare natural stops and fixed 64 tokens separately, and grade
the resulting answers with the same task evaluator.


The opt-in INT8 pinned gather matched the BF16 reconstruction of the stored
codes and row scales exactly on the RTX PRO 6000, in eager mode and after
CUDA graph replay with changed IDs. The eight-row fixture includes repeated
IDs, out-of-shard IDs, a zero row and global IDs above 32 bits. Target
generation and task quality need separate validation.
[CUDA kernel receipt](ple-row-kernel-result.json)

### Target predictions at identical prefixes

The four launches on one RTX PRO 6000 used the same NVFP4 experts and
eight development requests. Thirty prefixes had a reference next token
at the selected offsets. Only the pinned PLE table format changed.

| PLE table | Next-token choices matching BF16 | Mean grouped total variation | Mean change in reference-token NLL (nats) |
| --- | ---: | ---: | ---: |
| BF16 repeat | 30/30 | 0 | 0 |
| Unit-scale FP8 | 28/30 | 0.06638 | +0.05454 |
| Row-scaled INT8 | 26/30 | 0.08525 | +0.09544 |

Row INT8 had lower average grouped variation than FP8 on four of eight
requests. The means in the table weight each prefix equally. On one math
prefix INT8 changed the most likely token despite a 2.0-nat gap between
the two leading tokens in BF16. Lookup reconstruction error alone misses
this effect. Keep BF16 as the target fidelity reference. Wider sampling
is needed to rank compressed formats across workloads. [Per-prefix scores](ple-prefix-distributions.json)

`ple_prefix_logits.py` isolates the effect of table precision on the
target's next-token distribution. Supply the BF16-table direct reference
from the FP8 storage study (`direct-03-bf16.json`) and the confirmation
plan. Each of four launches scores the same prompt followed by 0, 8, 16 or
32 of the recorded reference tokens, when that continuation is long enough.
The sequence of pinned tables is BF16, FP8, row INT8 and BF16 again.
For each prefix the runner records the reference's 32 most likely token IDs,
the candidate target's probability for those IDs, and the probability of
the next recorded token. The grouped total variation includes the remaining
mass as a single category and lower-bounds full-vocabulary total variation.
The BF16 top-two log-probability margin shows how close the leading tokens
were before compression. Each row also reports the gap from the most likely
token to the original decoded token under both tables. A positive gap on
the BF16 reference identifies a difference already present when scoring a
fixed prefix instead of continuing the original decode.
The last BF16 launch measures repeatability. These diagnostic requests use
untruncated sampling at temperature one; the protocol compares the returned
distributions. The sampled token has no effect on later prefixes.

### Row-scaled INT8 PLE in serving

On one RTX PRO 6000 the AX Quant NVFP4-expert target served the same eight
development requests in twelve launches. Each route and table precision ran
twice in mirrored order, at concurrency one. The INT8 table uses 130 bytes
per row including the BF16 scale, compared with 256 for BF16. Both tables
reside in pinned host memory. The compatible Tendem route used the public
BF16 draft weights and a rank-512 FP8 nomination head at width eight.

| Route | BF16 PLE tokens/s | INT8 PLE tokens/s | Identical outputs across table precisions in each pass |
| --- | ---: | ---: | ---: |
| Direct | 145.00 | 146.65 | 0/8 |
| Public DFlash2 | 258.77 | 261.24 | 1/8 |
| Tendem | 267.54 | 274.87 | 1/8 |

Within the same INT8 target, Tendem gained 5.22% over public (paired prompt
bootstrap 95% interval +3.60% to +6.27%). With both using BF16 PLE on the
same NVFP4-expert target the gain was 3.39% (+2.81% to +3.84%). Public
used 334 verification rounds with either table across the two passes.
Tendem used 336 with BF16 and 328 with INT8, on different continuations.
Every route reproduced all eight outputs at its own precision; all six
BF16 control launches also reproduced the corresponding eight outputs from
the earlier FP8 storage study. Each launch solved 0/2 coding and 1/2 math
tasks. This sample is too small to establish task-quality equivalence.
The 15% matched-target serving goal remains open for both target regimes.
[Timings, repeatability and capture hashes](ple-row-int8-serving.json) ·
[Task grades](ple-row-int8-grades.json)

### Locating first rejections in the mixed-domain teacher capture

`proposal_support.py --capture CAPTURE --calibration CALIBRATION` reconstructs
the consumed draft prefixes and counts the first rejection in each round
that reached a mismatch before the output cap. It checks whether the target
token was in the deployed slot's 16 nominees, only in another position's
nominees, or absent from all seven positions. The teacher distribution also
bounds the probability assigned to the local shortlist. The lower bound sums
known probabilities in the teacher's top 32. Missing entries can contribute
at most the smaller of the remaining mass and their count times the 32nd
probability. Candidate coverage measures whether selection was possible on
the recorded prefix. A changed selection requires a new live rollout.

### Measuring expert use during target verification

Apply `verify-expert-routes.patch` on top of `verify-stage-clock.patch` on
the pinned SGLang worker. Run `verify_stage_clock.py --expert-routes` with
the same other arguments and checkpoint as its original stage-clock control.
Each of two width-eight launches records the eight routed expert IDs for
every input row in each of the 40 target layers. Both passes score the same
eight requests. The second reverses their order. Shared experts are excluded.

`analyze_expert_routes.py DIRECTORY --controls CLOCK_DIRECTORY` reconstructs
the responses and requires the same proposals, accepted lengths and bonus
tokens as the respective original width-eight launches. It counts distinct
expert IDs separately per layer across the first four, all eight, and the
accepted prefix plus its anchor. A row can add computation while reusing
weights already selected by another row. These counts describe the work
submitted to the verifier. Measuring DRAM traffic or predicting the speed
of a different verifier requires separate hardware measurements.
The expert trace clears the capture buffer to a sentinel before each target
forward. On the first measured round of each pass it also records CUDA
activity durations by name with PyTorch's profiler. The corresponding
uninstrumented target wall time comes from the control trace. CUDA activities
can overlap; their sum cannot be interpreted as wall time or DRAM bytes.

The BF16 PRO 6000 launch used the Triton 3.6.0 tuning table under
Triton 3.8.0 for the 256-expert, 512-channel MoE. To test the gate/up
projection tile, run `verify_moe_tiles.py` with the BF16 target, public
parent, basis, confirmation plan, output directory, and `--config-root`
pointing to the serving installation's `moe_runner/triton_utils` directory.
The four launches use default, candidate, candidate and default tiles. At
eight rows the candidate uses the upstream four-row tile. Other row counts
retain their original choices. Compare token IDs, verification counts and
aggregate request throughput for each pass. Pass `--public-control` to
interleave public DFlash2 and Tendem at both tile settings across eight
fresh launches. The second half reverses the launch and request orders.
Measure Tendem against public under each common tile setting and report
the tile change within each drafter. The NVFP4 Marlin path requires a separate kernel study.

### BF16 verifier tile in serving

Eight fresh servers on an RTX PRO 6000 ran two requests per domain at width
eight and concurrency one. We reversed launch and request order on the second
pass. The target, pinned BF16 PLE table, draft weights and token budget were
fixed. Both drafters ran under each gate/up tile.

| BF16 target tile | Tendem tokens/s | Public DFlash2 tokens/s | Paired throughput gain (95% interval) |
| --- | ---: | ---: | ---: |
| Default | 190.97 | 187.45 | +1.88% (+1.39%, +2.17%) |
| Width-four tile used at eight rows | 192.37 | 188.17 | +2.23% (+1.98%, +2.50%) |

Changing just the tile improved Tendem by 0.73% and public by 0.39%. Each
configuration emitted 1,190 tokens in 312 verification rounds over two
passes. All eight streams matched across configurations and launches.
Each launch scored 0/2 coding and 1/2 math at the tested output caps. The
intervals resample prompts within domains on this host. Keep the default
tile pending a larger panel. [Timings, comparisons and grading](bf16-moe-tile-serving.json)

### Mixed-domain distributional training

Both captures used 128 training and 24 held-out coding, math and chat requests.
On the held-out BF16 prefixes, 195 of 268 first rejections had the correct
token in the deployed shortlist. On NVFP4, 218 of 288 did. At least 173 of
those 195 and 191 of those 218 had teacher odds of at least two to one over
the selected proposal. Across all misses, including missing candidates,
pooling candidates from other positions could supply at most another 13
and 14 target tokens respectively. [Counts and teacher mass by domain](mixed-proposal-support.json)

The RTX PRO 6000 completed twelve rank-eight fusion fits across the two packs.
With the hard, soft and draft-branch objectives respectively, the two BF16
seeds gave 1,060/1,057, 1,058/1,060 and 1,059/1,058 correct choices. The
frozen full-head replay had 1,056 of 1,327. On NVFP4 the pairs were
1,081/1,083, 1,084/1,085 and 1,081/1,079 against 1,085 of 1,374.
These choices use fresh full-head nominees at the original reached
positions. The live comparison uses the prespecified soft fit at seed 42.
[All twelve replay summaries and checkpoint identifiers](mixed-teacher-fusion-results.json)

The separate `distill_selector.py` screen keeps the captured 16 nominees at
every reached position. For each covered target token it chooses the highest
scoring frozen rival and fits a rank-eight update to the hidden projection
from the teacher's odds for that pair. A rival outside the teacher top 32 has
a bounded probability; training stops penalizing that pair once its lower
odds bound is reached. Each seed folds into the original BF16 matrix.
On the 24 held-out requests, the two fits reduced correct prefix counts from
1,059 to 1,051/1,048 on BF16, and from 1,081 to 1,060/1,071 on NVFP4.
Frozen replay reproduced 1,327/1,327 original BF16 choices and 1,368/1,374
NVFP4 choices. The screen used CPU replay and does not qualify a serving
checkpoint. [Paired results and folded matrix hashes](selector-odds-results.json)

Repeating the fit with `--rivals all` compares the winner with every other
nominee at the same positions, averaging the pairwise losses per request.
Seed 42 reduced training loss from 0.0689 to 0.0671 on BF16 and from 0.0659
to 0.0636 on NVFP4. Yet correct *training* prefix totals also fell, from
5,405 to 5,404 and from 5,628 to 5,609. Validation prefixes fell on both
seeds: 1,053/1,052 versus 1,059 on BF16, and 1,080/1,079 versus 1,081
on NVFP4. This fit improved its probability objective without improving the
consecutive token decisions needed by the verifier.

A third objective (`--objective prefix`) maximizes the sum of products of
the student's conditional probabilities along each known correct prefix.
Missing nominees and unreached slots end the product. It uses the recorded
predecessor at reached positions. The continuous score improved on held-out
requests for both seeds: from 3.324 to 3.327/3.337 on BF16 and from 3.108 to
3.114/3.113 on NVFP4. Greedy correct prefix counts fell to 1,043/1,050 and
1,055/1,057 respectively. Retain the original selector for serving.

AX Quant compared the two captured teacher distributions only when the
entire committed prefix, anchor and all seven proposed IDs matched. Forty
blocks from 13 of the 24 held-out requests met that criterion. The BF16 and
NVFP4 teachers agreed on the greedy token at 204 of the 210 positions
reached by both, and at 267 of 280 total proposed positions. The same
inputs can therefore need different labels across packs.
[Cross-pack probability bounds](mixed-teacher-packs.json) ·
[AX Quant comparison](https://github.com/defai-digital/ax-quant/blob/6ebf02f/scripts/compare_qwen4_draft_teachers.py)

### Replacing the seventh draft token with a sibling

The width-eight trace contains one anchor and seven proposed tokens. On the
24 held-out requests per target, we asked how many extra tokens could be
committed at the *logged round starts* if the verifier could keep the chain
or replace its seventh proposal with one alternate leaf branching at one of
the first six positions. A correct sibling earns at most one token. The
calculation clips at each request's actual end and checks every logged
round boundary against the emitted token count.

| Trace counts | BF16 | NVFP4 experts |
| --- | ---: | ---: |
| Logged rounds | 361 | 375 |
| Committed tokens after the first anchor | 1,402 | 1,443 |
| Extra tokens with perfect branch placement and any token in that slot's top 16 | 186 (13.27%) | 208 (14.41%) |
| Extra tokens with perfect placement and the first nominee other than the chosen token | 68 (4.85%) | 80 (5.54%) |
| Seventh tokens lost if a sibling always replaces that position | 75 | 69 |

The first two extra-token counts allow the original chain whenever it would
do better. They assume knowledge of the verifier's answer and keep the
original round starts. A live tree would change later starts and incur
branch verification and recurrent-state costs. The simple first-alternative
rule has little headroom even with free placement. Keep the chain as the
serving reference. [Train and validation counts by domain](mixed-proposal-support.json)

### Soft-teacher fusion in serving

On the RTX PRO 6000, four mirrored launches per target compared the preselected rank-eight fusion trained with soft labels (seed 42) against public DFlash2. Each deployment used width eight, one request at a time and a pinned BF16 PLE table. The BF16 target used BF16 draft weights and a BF16 ranked readout. The NVFP4-expert target used W4A16 draft MLP weights and FP8 nomination in Tendem. Natural-stop holdout results cover 36 requests per launch.

| Target | Tendem tokens/s | Public tokens/s | Paired gain (95% interval) | Total verification rounds, Tendem / public |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 229.88 | 225.60 | +1.90% (+1.26%, +2.58%) | 1,902 / 1,902 |
| NVFP4 | 289.46 | 281.73 | +2.74% (-0.07%, +5.40%) | 2,024 / 1,960 |

Intervals resample prompts within domains on this host. The total round counts include both launches.

On BF16, 36/36 and 36/36 natural outputs matched public in the two passes. The executable coding scores were 1/12 for Tendem and 1/12 for public. Math scores were 6/12 and 6/12. Relative to the previously recorded original Tendem arm on the same host and target, the fitted model used the same number of verification rounds in both passes. That historical comparison was collected separately.

On NVFP4, 15/36 and 15/36 natural outputs matched public in the two passes. The executable coding scores were 1/12 for Tendem and 1/12 for public. Math scores were 7/12 and 7/12. Relative to the previously recorded original Tendem arm on the same host and target, the fitted model used 20 additional verification rounds in each pass. That historical comparison was collected separately.

The fit did not reach the 15% serving goal on either target. Keep the original fusion. [Both panels, exact matches and task scores](mixed-teacher-serving.json)

### Predicting verification width from the current draft

The first draft hidden row is available after drafting and before target
verification. We fitted one linear score per target to estimate how many
committed tokens a width-four round would lose relative to width eight.
Ninety-six mixed-domain training requests fitted the ridge regression.
A separate 32 training requests selected the cutoff. Evaluation used the
existing 24 held-out coding, chat and math requests. The score consumes no
current-round verifier output.

| Policy | BF16 modeled gain | NVFP4-expert modeled gain |
| --- | ---: | ---: |
| Always four | −10.11% | −16.48% |
| Previous acceptance | +2.89% | 0.00% |
| Current draft row | +7.26% | +2.04% |
| Best four/eight choice with known outcomes | +15.59% | +9.32% |

Each figure compares with width-eight Tendem on the recorded trajectories,
holding draft and other stage costs fixed and substituting the target times
previously measured on the PRO 6000. The policy shortened 197/361 BF16 rounds
and 219/375 NVFP4 rounds. The estimated savings vanish at **0.879 ms per
round** of added overhead on BF16 and **0.187 ms** on NVFP4. Changing width
can also change future proposals and rounds. End-to-end evaluation requires
physical four-row and eight-row verification, and the same width options on
the public control. [Scores, controls and timing source hashes](mixed-width-and-retrieval.json)

Using the same splits, a nearest-neighbor memory tried replacing the first
proposal with a verified successor from training. It searched by draft
hidden-state cosine similarity within the same anchor token. The calibrated
gate changed zero held-out BF16 proposals. On NVFP4 it changed four, fixed
one first rejection and broke two accepted prefixes. The two broken prefixes
cost five logged tokens, for a conservative net of −4 after crediting one
for the rescue. BF16 and row-INT8 memory keys gave the same counts. Keep
this correction off the serving path.

```sh
python "$BENCH/stable/predict_verify_width.py" "$CAPTURE" "$PLAN" --save-policy width-policy.safetensors
python "$BENCH/stable/retrieve_first_proposal.py" "$CAPTURE" "$PLAN"
```

### Fusing the gathered shortlist projection on SM120

Set `AX_TENDEM_CUDA_GATHERED_PROJECTION=1` before launching the ranked
drafter to multiply each hidden row by the nominated BF16 target head rows
inside one Triton kernel. Both BF16 and FP8 nomination use this BF16
reranker. Sorting, duplicate masking and top-k selection still use the
same code. It accepts the three and seven draft positions used at physical
verification widths four and eight.

On an RTX PRO 6000, 24 first draft blocks from the BF16 mixed-domain
validation requests supplied 168 rows for a full-logit comparison. All
BF16-rounded logits matched the original gather and dense projection in
each of four tile configurations. On the last pool replayed repeatedly
inside CUDA graphs, the 64-by-64 configuration took 0.0103 ms for the
projection versus 0.0266 ms for the original. This timing excludes
nomination, sorting, selection, target verification and HTTP.

On the same 24 BF16-target blocks, BF16 and FP8 nomination both reproduced
the original ordered top-16 IDs and scores at all 72 three-slot positions
and all 168 seven-slot positions. The separate verification-width predictor
matched all 2,208 CPU decisions over three passes and took a mean 0.0251 ms
on BF16-target inputs and 0.0248 ms on NVFP4-target inputs, including
synchronous host readback under the serving PyTorch build. Width switching
and target execution were outside that timer. [GPU measurements](gathered-projection-sm120.json)

### Gathered projection in serving

On a second RTX PRO 6000, four fresh servers compared the W4A16 drafter,
FP8 nomination and fused BF16 projection with public DFlash2. Both arms
used the same AX Quant NVFP4-expert target, pinned BF16 PLE and width eight.
The launch order was Tendem, public, public, Tendem.

| Panel and stop condition | Tendem tokens/s | Public tokens/s | Paired gain (95% interval) |
| --- | ---: | ---: | ---: |
| 24 confirmation, natural | 256.30 | 252.99 | +1.31% (−1.65%, +4.42%) |
| 36 holdout, natural | 237.15 | 245.17 | −3.27% (−6.08%, −0.43%) |
| 24 confirmation, fixed 64 | 202.53 | 204.97 | −1.19% (−5.29%, +2.96%) |
| 36 holdout, fixed 64 | 197.33 | 207.09 | −4.71% (−8.36%, −0.99%) |

On the natural holdout Tendem used 1,984 verification rounds across two
passes versus 1,960 for public. The arms agreed on 16/36 complete outputs
in each pass. Both scored 1/12 on coding, and Tendem scored 6/12 on math
versus 7/12 for public. All 480 request observations across both arms and
stopping conditions reproduced the token IDs and verification counts of
their respective previously recorded routes on another host.

The comparison measures the complete candidate against public. Isolating
the fused projection's incremental time would require switching just that
kernel on the same host. Keep it opt-in. [Timings, task scores and hashes](gathered-projection-serving.json) · [Raw requests for BF16 and NVFP4](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.62/qwen4-serving-v0.3.62.tar.gz)

### Diagnosing the NVFP4 holdout

Replaying the four v0.3.62 request receipts gives the following changes for
Tendem relative to public DFlash2. Each column uses summed token counts,
wall time and verification counts across the same two passes.

| 36-request holdout | Output tokens per verification | HTTP elapsed per verification | Throughput |
| --- | ---: | ---: | ---: |
| Natural stopping | −0.93% | +2.42% | −3.27% |
| Fixed 64 tokens | −0.43% | +4.49% | −4.71% |

HTTP elapsed includes prefill, drafting, target execution and host overhead.
On the 11/36 natural-stop requests with identical output IDs and round counts
in both passes, elapsed per verification was 6.86% higher. This subset is
selected using the observed outputs. It does not identify a kernel cost.

At fixed 64, coding lost 12.97% throughput and math lost 8.05%. Coding
request 120 took 158 ms longer and needed 14 more verifications per pass.
Multilingual requests gained 6.72% at fixed 64 but lost 0.89% at natural
stopping. A rule fitted on fixed-64 confirmation timings chose Tendem for
multilingual and public for the other domains. Replaying that rule on the
36 disjoint holdout inputs gained 1.78% over always using public. Even
choosing the faster arm separately for each holdout prompt with hindsight
gained only 2.68% at fixed 64, using both launches together. This calculation
assumes free routing between the two measured arms on this panel.
[Domain and request diagnostics](gathered-projection-breakdown.json)

On the earlier host using the original projection, the NVFP4 holdout had
the same yield loss (−0.93%), but HTTP elapsed per verification fell 4.80%
and throughput rose 4.07%. The difference between the two measured speedups
therefore lies in elapsed time. The host and projection changed together.
On that earlier host with the BF16 target, the same W4A16/FP8 draft had
nearly unchanged yield (−0.11%), 3.16% lower elapsed per verification
and 3.16% higher throughput.

Reproduce the analysis with `stable/analyze_drafters.py DIRECTORY CONFIRMATION
HOLDOUT --variant combined --breakdown`. To isolate the kernel, run
`stable/compare_nominees.py --compare-projection` with the NVFP4 target,
public parent, quantized drafter, basis, both frozen plans and a fresh output
directory. All four servers use pinned PLE, width eight, the same W4A16
drafter, FP8 rank 512 and 1,024 nominees per slot. The projection order is
fused, original, original, fused. Adjacent launches share request and stop-mode
order. The second pair uses a different ordering. Each server warms up before
timing. New receipts retain SGLang’s server-reported request latency alongside
the client timer. Historical receipts have only the client timer. Analyze with
`--variant projection --breakdown` and grade the
responses with `bounded/quality.py --layout projection`. Check all paired
IDs and verify counts, task scores, and both natural-stop paired intervals
before drawing a conclusion about the fused projection.

### What happens after a forced stop

On the second RTX PRO 6000, one of the 12 holdout coding requests accounted
for 14 of the 17 extra verification rounds per pass at fixed 64 tokens.
With natural stopping, both routes returned the same 23 tokens on HumanEval
120, including EOS, in four rounds. The fixed-length test forced both to
emit 41 more tokens. The full requests took 28 Tendem rounds and 14 public
rounds in each pass. The other 11 coding requests still took 127 vs 124
rounds per pass, with 9.17% lower Tendem throughput over the two passes.

On 31 of the 36 holdout prompts neither route generated tokens beyond a
stop. Across both launches, these requests took 1,082 vs 1,066 rounds and
Tendem throughput was 5.61% lower. The groups depend on both routes' observed
outputs. Elapsed time and verification counts cover whole requests. The
receipts do not measure time or rounds spent exclusively after EOS.

The natural-stop math scores remain 6/12 for Tendem and 7/12 for public.
On GSM8K 121 both produced 27. The request required a numeric ending.
Tendem appended “fruits.” after the number and the frozen grader rejected
that ending on both passes. [Request counts, grades and source hashes](fixed64-stop-audit.json)

To reproduce the timing groups, run the analyzer above with
`--variant combined --breakdown` on the v0.3.62 NVFP4 receipts. For fixed
64-token requests, an explicit null marker or a stop at position 64 means
zero tokens after the stop. Missing metadata is reported as unknown.

### Choosing verify width from the request limit

Before verification, the scheduler knows how many tokens a request can
still return. We replayed a four-row verifier whenever that limit fell to
four or fewer, and otherwise kept the frozen draft-row score. The output
cap comes from the request plan. The remaining budget excludes the anchor
token already emitted. Historical EOS and future accepted tokens are used
only to evaluate the outcome.

| Target | Frozen score | Request limit alone | Limit or frozen score | Retained commits with combined rule |
| --- | ---: | ---: | ---: | ---: |
| BF16 | +7.26% | +1.34% | +8.03% | 1,333 / 1,402 |
| NVFP4 experts | +2.04% | +0.84% | +2.32% | 1,356 / 1,443 |

These are modeled throughput changes against width-eight Tendem using the
same 24 held-out prompts for each target. The request limit alone shortened
23 rounds per target and retained every logged commit. Adding it to the
score shortened 11 additional BF16 rounds and seven additional NVFP4 rounds
with the same retained counts as the frozen score. The replay charges for
the full draft, substitutes the measured target stage time, and assumes free
width selection and fixed future trajectories. The scorer export contains
the learned score and threshold. Applying the request limit and switching
the actual verifier width require scheduler support. Run
`stable/predict_verify_width.py CAPTURE PLAN` to reproduce the three policies.
[Calibration, validation and source hashes](request-cap-width-replay.json)

### Same-host precision and verification-width comparison

One RTX PRO 6000 ran the public DFlash2 drafter and Tendem with the AX Quant
W4A16 draft MLP, FP8 nomination and original projection. Each adjacent pair of
servers received the same request and stop-mode order. Two launches per route
used 24 confirmation and 36 holdout prompts, on both the official BF16 and
AX Quant NVFP4-expert targets, with pinned BF16 PLE tables and one request at
a time. Each width used its own four-launch ABBA. Width comparisons span
different sets of launches. HTTP throughput includes prefill.

| Target and verifier rows | Tendem tok/s | Public tok/s | 36 natural, gain (95% interval) | 24 natural, gain | 36 fixed-64, gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16, four | 162.60 | 163.36 | −0.46% (−3.73%, +2.94%) | +1.48% | −1.06% |
| BF16, eight | 181.87 | 185.65 | −2.03% (−4.96%, +0.92%) | −0.26% | −1.68% |
| NVFP4 experts, four | 201.33 | 176.51 | +14.06% (+8.84%, +19.37%) | +3.55% | +19.12% |
| NVFP4 experts, eight | 217.64 | 197.06 | +10.44% (+6.61%, +14.42%) | +13.96% | +15.30% |

At four rows on NVFP4 the two natural-stop holdout pairs yielded +6.39% and
+22.03%. Across both pairs Tendem took 2,556 verification rounds and public
took 2,506. Tendem had 1.65% fewer tokens per verification but 13.93% less
server elapsed time per verification. These times cover full requests.
The bootstrap resamples prompts within domains, conditional on these four
launches. It does not capture host-to-host or launch-to-launch variation.
The +19.12% fixed-64 result describes forced output lengths.

Eight rows gave the highest absolute natural-stop holdout throughput for
both drafters on each target. On NVFP4, the eight-row holdout gain was
+10.44% over public. Tendem's original projection also ran earlier in the
projection-only study, where the same route served 240.36 tokens/s compared
with 217.64 here. All 240 outputs and verification counts matched across
the two studies. Elapsed time varied on the same host. Comparing adjacent
launches helps control this variation. The time difference alone cannot
identify a kernel as the cause.

A separate width-eight comparison changed only the shortlist projection in
fused, original, original, fused order. Both implementations returned the
same IDs, verification counts and finish reasons for all 240 paired requests.
Natural-stop holdout measured 242.15 vs 240.36 tokens/s (+0.74%, interval
−0.61% to +2.27%). Confirmation measured +0.02%. The fixed-64 holdout
measured −1.02%. This crossover isolates the projection within Tendem.

- BF16, four: 36/36 and 36/36 exact Tendem/public streams, coding 1/12 vs 1/12, math 6/12 vs 6/12 on each pass.
- BF16, eight: 36/36 and 36/36 exact Tendem/public streams, coding 1/12 vs 1/12, math 6/12 vs 6/12 on each pass.
- NVFP4 experts, four: 19/36 and 19/36 exact Tendem/public streams, coding 1/12 vs 1/12, math 7/12 vs 7/12 on each pass.
- NVFP4 experts, eight: 16/36 and 16/36 exact Tendem/public streams, coding 1/12 vs 1/12, math 6/12 vs 7/12 on each pass.

The separate width-selection screen uses the earlier, separately timed
width-eight Tendem projection controls. On fixed-64 confirmation the faster
width for each of four domains was eight. On holdout a free hindsight width
choice per request yielded at most 1.41% relative to always using eight
in those timings. It cannot establish live adaptive-width throughput.

Run `stable/compare_nominees.py --compare-projection` for the projection
study. For each matched public comparison use `stable/compare_drafters.py`
with `--paired-request-order --stable-target --ple-placement pinned --quantized
W4A16 --fp8-head --block-size 4` or `8`, adding `--bf16-target` for the
official BF16 snapshot. Use `stable/analyze_drafters.py` with `--breakdown`
and the appropriate `--variant projection` or `combined`. Grade the natural
outputs with `bounded/quality.py` and the corresponding layout. The released
archive contains the individual timings, token IDs, finish reasons, task
scores and GPU samples. [Results and input receipt hashes](matched-width-serving.json)
