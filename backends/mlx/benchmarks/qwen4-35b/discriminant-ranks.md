# Qwen4 readout rank on new chat requests

On one M2 Ultra, reducing the independent Qwen4 drafter from 128 to 64 coordinates reduced the checkpoint from 2,113,768 to 1,065,184 bytes. The smaller head had no demonstrated throughput advantage at either matched admission margin. It beat both DFlash2 routes on this panel and finished below direct decoding and native Qwen MTP. The evidence supports retaining the existing deployment defaults.

## Fresh chat results

Each of 48 previously unused short English UltraChat questions ran twice in mirrored route and request order. All nine routes produced the same 2,304 direct output tokens per pass. Every answer reached its 48-token cap. Throughput includes prefill and decode and excludes process startup. The rank comparisons share the same v0.3.34 verifier to isolate the head and margin changes. The v0.3.35 singleton optimization has a separate benchmark. [Verifier measurements](trained-abstention.md)

| Route | Margin | Tokens/s | Rounds per pass | Accepted / proposed per pass |
| --- | ---: | ---: | ---: | ---: |
| Direct | | 47.74 | | |
| Nested rank 64 | 12 | 46.29 | 2,077 | 179 / 256 |
| Nested rank 128 | 32 | 46.22 | 2,096 | 160 / 240 |
| Standalone rank 128 | 32 | 46.15 | 2,093 | 163 / 245 |
| Nested rank 128 | 12 | 46.38 | 2,002 | 254 / 400 |
| Nested rank 64 | 32 | 46.10 | 2,148 | 108 / 160 |
| Native affine4 MTP | | 48.16 | | |
| Public DFlash2 | | 39.72 | | |
| Compatible Tendem | | 41.68 | | |

The selected rank-64 policy at margin 12 gained 0.15% against nested rank 128 at its selected margin 32 (paired 95% interval −0.20% to +0.51%). At fixed margin 12, the rank-64 change was −0.21% (−0.73% to +0.35%). At fixed margin 32 it was −0.26% (−0.66% to +0.14%). Holding rank 64 fixed and lowering the margin from 32 to 12 improved throughput by 0.41% (+0.12% to +0.72%). Relative to direct, the selected policy was 3.04% slower (−3.48% to −2.57%). Its gains against public DFlash2 and compatible Tendem were 16.52% and 11.05%.

Peak process footprints overlapped at about 21.1 GiB for direct and the learned heads. The benchmark initializes the standalone bundle before replacing the readout, so the smaller checkpoint does not establish a lower peak load footprint. Native affine4 MTP used 22.23–22.28 GiB. This study covers single-request greedy inference on one host. Natural stopping, long context and production concurrency need separate measurements.

The runtime and the independent MLX replay agreed on rounds, copies, proposals and acceptances for each trained configuration on every request in both timed passes. The trace check also compares the exact proposed token or abstention, copy source, acceptance decision and position. The separate instrumented build reproduced all 10,416 ordered actions on 240 model–request comparisons. At common positions with copying disabled by the policy, increasing the margin suppressed 103 rank-64 proposals and 174 rank-128 proposals.

## Can the proposed token help set the threshold?

On 32 chat, 12 mixed and 16 code validation requests, a separate screen estimated the probability of a correct proposal from the top-two score gap and the proposed token ID. The Fisher weights and copy mask were frozen. The table shrank each token estimate toward its gap-bin rate with a weight of 16 observations. Each of four folds held out complete prompts, with identical tokenized inputs assigned to the same fold. Each request was scored only with a table fitted on the other folds. Two fold assignments measured sensitivity to the split.

Using measured singleton, accepted and rejected verification times, the admission threshold was 61.46%. This one-step estimate prices the saved singleton target step on a hit. The replay also charges 0.36 ms for each head call actually made. Adding token identity reduced estimated cost by 0.23% and 0.31% against the gap-only table on the two splits. Both missed the registered 1% advancement threshold. These are point estimates from replays on existing validation requests with a fixed verifier cost model. Both splits reuse the same requests and do not establish an upper confidence bound on the possible gain. A different admission policy changes which positions the drafter visits. The screen includes that change of trajectory. Grouping by exact prompt IDs allows related questions or shared templates in different folds. Wall-clock throughput and table lookup time require independent live measurements.

## Reproduce the comparison

The training inputs are the v0.3.32 chat trajectories and the earlier code and mixed trajectories. The standalone Fisher control and its deployable bundle come from v0.3.33. Each nested model uses its own readout fitted to the first coordinates of the same supervised rank-512 basis. Repeating the fit on the same host reproduced all four checkpoints and the validation JSON byte for byte. [Training data and prior models](discriminant-student.md#run-or-reproduce) · [Registered selection and serving protocol](discriminant-followup.md)

For the serving comparison, start with the v0.3.34 copy-mask research checkout. Apply `discriminant-rank.patch` and build `qwen4_expert_precision` as RANK. For the independent action check, apply `discriminant-rank-trace.patch` to that checkout and rebuild the executable as TRACE. Trace logging runs outside the timed crossover. PANEL is the comparator executable used by the copy-mask study. The capture in the archive provides the direct target features and reference outputs for all 48 requests.

```sh
B=backends/mlx/benchmarks/qwen4-35b
BASE=discriminant/fisher-bundle
python "$B/discriminant_rank.py" --protocol rank-study/plan.json --plan chat-scale/plan.json \
  --rows chat-scale/rows --original "$ROWS" --extra "$EXTRA" --study study \
  --fisher discriminant/models/fisher.safetensors --wide "$BASE/ids.json" \
  --released folded/bundle/ids.json --output fitted
python "$B/discriminant_rank_live.py" serve --engine "$RANK" --comparator "$PANEL" \
  --target "$TARGET" --public "$PUBLIC" --tendem "$TENDEM" --four "$FOUR" \
  --folded folded/bundle --base "$BASE" --models rank-study --plan rank-study/fresh.json \
  --capture rank-study/capture --output measured
python "$B/discriminant_rank_audit.py" --trace-engine "$TRACE" --target "$TARGET" \
  --base "$BASE" --models rank-study --fisher discriminant/models/fisher.safetensors \
  --plan rank-study/fresh.json --capture rank-study/capture --timed measured --output audit.json
python "$B/admission_reliability.py" --protocol rank-study/admission/plan.json --plan chat-scale/plan.json \
  --rows chat-scale/rows --original "$ROWS" --extra "$EXTRA" --study study \
  --fisher discriminant/models/fisher.safetensors --wide "$BASE/ids.json" \
  --costs rank-study/admission/cost.json --output admission.json
```

[Study archive](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.36)
