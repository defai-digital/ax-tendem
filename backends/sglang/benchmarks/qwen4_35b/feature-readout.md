# Independent Qwen4 feature drafter in PyTorch

The v0.3.28 AX proposal head can now run in PyTorch with its released weights. On an M2 Ultra CPU it made the same decision as the MLX reference at all 653 recorded positions from 16 Python requests. Both proposed 209 tokens, including 175 correct nonterminal predictions, and abstained at 444 positions. This comparison covers the head on frozen inputs. CUDA serving speed, target-state capture and verification are separate experiments.

## Input and result

At a greedy target step that selects token A, pass the 2,048-wide final mixer row that produced A and the target embedding of A. Provide both tensors on the device used to load the head. For each row, the result contains a proposed token ID or the integer -1 for abstention, together with the gap between the two highest shortlist scores. A gap of at least 1.5 admits the best candidate. A caller must handle abstention before indexing any token array. The verifier decides every emitted token.

The encoder computes in FP32. The 2,333-row readout uses BF16, followed by the original FP32 bias. The loader checks the three weight and vocabulary hashes. The PyTorch port accepts batches with a shared trailing width of 2,048. [MLX model and calibration](../../../mlx/benchmarks/qwen4-35b/confidence-student.md)

## Numerical comparison

The reference uses MLX 0.32.4 on one row at a time. It follows the Rust operator order on archived direct target features. The test uses all within-request transitions from the v0.3.26 code test capture. Live copy decisions and accepted pairs can skip positions, so the 175 correct candidates measure next-token accuracy at these anchors.

| PyTorch 2.14.1 CPU batch size | Candidate or abstention differences | Largest absolute difference in logit gap |
| ---: | ---: | ---: |
| 1 | 0 / 653 | 0.03125 |
| 32 | 0 / 653 | 0.03125 |

For replay, extract the v0.3.26 code archive and v0.3.27 folded model archive. Download and unpack the v0.3.29 measurements for the reference JSON. The replay writes disagreement details and returns a failing status on any changed decision. Use the real CUDA device option on a BF16-capable GPU to check its kernels. [Direct captures](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.26) · [Model weights](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.27) · [MLX reference and CPU results](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.29)

```sh
B=backends/sglang/benchmarks/qwen4_35b
for batch in 1 32; do
  python "$B/feature_replay.py" --capture study/rows/test.bin --bundle folded/bundle \
    --reference feature-replay/reference.json --device cpu --batch-size "$batch" \
    --output "cpu-$batch.json"
done
python "$B/feature_replay.py" --capture study/rows/test.bin --bundle folded/bundle \
  --generate-mlx-reference --output regenerated.json
```

## Connecting a CUDA target

In the SGLang source inspected for this project, the Qwen4 forward path retains both the widened pre-mixer streams (4 × 2,048) and the final mixed output (2,048). Native MTP consumes the widened tensor. The released AX head requires the final mixed row and the embedding of the verified anchor. Before connecting a live verifier, capture those two tensors for known direct prefixes on the deployed CUDA target and check their token positions and request mapping through prefill and decode. Compare results within that same quantized target. The released replay fixes MLX inputs and cannot establish this correspondence.

## Use independently trained output rows

`FeatureReadout` also accepts the content-addressed JSON manifest exported by the MLX training tools. It authenticates the five recorded files, checks the target and readout metadata, and loads the trained margin. The head takes aligned target states and verified-token embeddings. A serving caller can read `model.copy_mask` to apply the same request-local copy policy before consulting the head. An omitted mask uses 234 and an explicit zero disables copying. All proposed tokens require verification by the active target. [Trained weights and capture](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.33)

```python
from pathlib import Path
from feature_readout import FeatureReadout

model = FeatureReadout(Path(manifest), device)
token_ids, margins = model.propose(final_mixed_hidden, verified_token_embedding)
```

The trained replay uses the 64-request v0.3.33 capture. The reference runs MLX on one row at a time. The replay compares every proposal or abstention for the specified PyTorch device and batch size and records the pinned reference hash. Exact ties at a zero threshold choose the first shortlist index. Nonfinite scores make the head abstain and return a nonfinite gap, which causes numerical validation to fail. The threshold is compared inclusively in FP32. The numerical comparison covers the head on already captured input rows.

```sh
BENCH=backends/sglang/benchmarks/qwen4_35b
CAPTURE=discriminant/capture/features.bin
MANIFEST=discriminant/confirmation/frozen-0.5/ab3722ea042f034dc7ddd1ceddb5c1d3cc64be256b122d196c9a0a24cd686170.json
python "$BENCH/feature_replay.py" --manifest "$MANIFEST" --capture "$CAPTURE" \
  --generate-mlx-reference --output mlx-reference.json
SHA=$(shasum -a 256 mlx-reference.json | cut -d' ' -f1)
python "$BENCH/feature_replay.py" --manifest "$MANIFEST" --capture "$CAPTURE" \
  --reference mlx-reference.json --reference-sha256 "$SHA" \
  --device cpu --batch-size 32 --output torch-replay.json
python backends/mlx/benchmarks/qwen4-35b/trained_head_schedule.py \
  --capture discriminant/capture --report torch-replay.json --reference mlx-reference.json \
  --serving discriminant/live --output schedule.json
```

For CUDA replay, supply `--device cuda` to PyTorch and use the reference generated on Apple Silicon. The output identifies the GPU, CUDA runtime and matrix multiplication precision settings. The schedule audit replays copies and accepted pairs on each direct request, counts differing actions and, for the blended model, compares counters to both archived MLX serving passes at mask 234. The schedule follows the recorded target outputs. Running the active CUDA target and measuring its end-to-end verification require a separate serving benchmark.

## Trained head results

The v0.3.33 capture contains 64 chat requests. Every within-request anchor with a successor contributes one row. The MLX reference uses singleton inference. Each PyTorch row below uses the same frozen inputs.

| Head and copy mask | CPU batch | Changed proposals or abstentions / anchors | Largest absolute margin difference | Matching request schedules |
| --- | ---: | ---: | ---: | ---: |
| Blended, 128 | 1 | 0 / 3008 | 0.12500 | 64 / 64 |
| Blended, 128 | 32 | 0 / 3008 | 0.12500 | 64 / 64 |
| Fisher, 224 | 1 | 0 / 3008 | 0.12500 | 64 / 64 |
| Fisher, 224 | 32 | 0 / 3008 | 0.12500 | 64 / 64 |

- frozen-reference.json SHA-256 is `4a626f664c8c049a34b6578e8f40a1ef8c7b694f4fe3ff0e2cc6d6d85030208d`.
- fisher-reference.json SHA-256 is `0fdaeb0eada168b0c7f52dd82560536ef1577c47c419b3dd181e3a677647a3aa`.

The two blended replays also use mask 234 for comparison with actual MLX serving on these 64 requests. At each CPU batch size, all 128 archived per-request counter sets matched. The comparison covers rounds, copies, proposals and accepted tokens. [References, raw reports and schedule audit](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.34)


## NVIDIA RTX PRO 6000 replay

The two trained heads made the same candidate or abstention decision as the MLX reference at all 3,008 eligible positions from the 64 chat requests. Each head ran at batch sizes 1 and 32 on one RTX PRO 6000 Blackwell Server Edition (SM120) with driver 595.112.07 and PyTorch 2.8.0+cu129. The largest absolute gap discrepancy was 0.0625 for Fisher at both batch sizes, and 0.0625 and 0.015625 for the blended head at batch sizes 1 and 32, respectively.

Replaying those GPU decisions reproduced all 64 reference request schedules for each model and batch size. The blended model also reproduced all 128 recorded serving counter sets at mask 234 for each batch size. These results use final target rows and embeddings captured on MLX. Timing and correctness of the live CUDA target require a separate measurement. The command above reproduces the run with `--device cuda`. Use the published per-model reference hashes. [CUDA measurements and schedule receipts](trained-feature-sm120.json)

## Substituting the CUDA target embedding

The CUDA target has separate BF16 embedding and vocabulary tables. We verified the index and the SHA-256 of the 3,983,571,640-byte shard that holds them. Applying its output table to each of the 3,072 captured MLX target hidden rows reproduced every recorded anchor ID, at batches 1 and 32. Some top scores tied exactly.

The input embeddings differed. Looking up those same anchor IDs in the CUDA pack gave zero bit-identical rows out of 3,072. The maximum absolute element difference was 0.00390625. Holding the hidden state fixed and substituting only that embedding changed **12 of 3,008** Fisher proposal decisions and **1 of 3,008** blended decisions at batch 32. Device arithmetic on identical inputs had changed zero. A live CUDA adapter must use the active target's own anchor embeddings, then evaluate the resulting schedules against that target's direct generations. [Raw substitution results](trained-feature-sm120-embedding.json)

```sh
python backends/sglang/benchmarks/qwen4_35b/feature_target_alignment.py \
  --target "$CUDA_TARGET" --models discriminant --references copy-admission/replay \
  --output cuda-embedding-alignment.json
```

## Contrastive head

The v0.3.37 tail head changed 4/3,008 proposal decisions across four of 64 chats and 2/1,504 across two of 32 chats when we substituted the CUDA pack's verified-token embedding. Each affected chat also changed its sequence of scheduled actions. This CPU replay held the final MLX target hidden states fixed. On the 64-chat capture, the Fisher and blended control heads reproduced the 12 and one changed decisions measured on the RTX PRO 6000. Live CUDA acceptance and serving speed remain unmeasured for the tail head. [Raw reports and checkpoint references](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.38)

Use the v0.3.33 discriminant archive, the v0.3.34 copy-admission archive and the v0.3.37 contrastive archive. The replay verifies the target shard, capture and checkpoint hashes.

```sh
python backends/sglang/benchmarks/qwen4_35b/contrastive_embedding.py \
  --target "$CUDA_TARGET" --models discriminant --contrastive contrastive \
  --references copy-admission/replay --output embedding.json
```

## Independent native tool encoders on the M2 Ultra

We downloaded both v0.3.46 research checkpoints and replayed 1,764 verified anchor positions from the 32 native tool validation requests. With margin 32, seed 7351 nominated 414 tokens and seed 7352 nominated 481. All proposal IDs and abstentions from singleton MLX agreed with the PyTorch CPU adapter at batch sizes 1 and 32. The largest absolute score-margin differences were 0.50 and 0.25 respectively. These counts include all anchored positions before applying the tool schema, stop-token and generation-budget rules. CUDA target execution and end-to-end request time require separate measurements. [Weights, capture regeneration and validation protocol](../../../mlx/benchmarks/qwen4-35b/native-tool-schema-results.md)

For this capture, pass `--capture-sha256 cae0869edb2357179d12000f3381cc94b66b46d181baae47489be68376d7e01c` to both the MLX reference and PyTorch replay commands above. Use the selected seed's manifest from `native-tool-schema/neural/fit` and the regenerated `validation/features.bin`. The reference digest is unique to the selected manifest and capture.
