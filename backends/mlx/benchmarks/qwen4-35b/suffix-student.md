# Train and run a Qwen4 successor table

The table is a small independent drafter for the Qwen4-35B-A3B MXFP4 target. It learns which token usually follows a verified suffix across training requests. At inference, the released request-local copy policy gets the first proposal. If it abstains, the runtime looks up the longest matching suffix in the frozen table. If both abstain, the target takes one direct step. The target verifies every proposal. The drafter needs neither a DFlash2 checkpoint nor the native MTP sidecar.

## Train on your own target completions

Use Python 3.10 or later. The trainer uses the Python standard library and runs on a CPU. Each JSON receipt contains the index hash of the measured target, the tokenized input requests and the corresponding direct greedy output IDs. For example, the following illustrates the file shape with synthetic IDs.

```json
{
  "target_index": "015a6456b0b0b5bbc7ec9ede9f9e3b4134931dd5b4dd7121174de62a7e09306d",
  "requests": [{"token_ids": [10, 11], "max_new_tokens": 3}],
  "output_ids": [[12, 13, 14]]
}
```

Use complete direct responses without an emitted EOS ID. The trainer interprets a short response as a natural stop and a response ending at its cap as having an unknown successor. Use different prompts for training and validation. Repeating `--train-receipt` combines training files.

```sh
BENCH="$PWD/backends/mlx/benchmarks/qwen4-35b"
python3 "$BENCH/suffix_student.py" train \
  --train-receipt train.json --validation-receipt validation.json --output my-model
```

For each verified suffix of one to five IDs, each training request contributes at most one vote. Within-request ties and natural stops count toward the denominator without nominating a token. The trainer selects support and purity thresholds on complete validation trajectories, minimizing verifier rounds, then proposals and table entries. The resulting `suffix.json` can be passed directly to the buffered MLX CLI.

## Run the opt-in route

Build the buffered CLI using the existing [target pack and engine preparation instructions](prefix-copy-cli.md#build-and-run), using this release's `prepare_copy_cli.py`. The same executable supports direct decoding, the previously released copy and MTP modes, and the new table. The supported envelope is one greedy text request, up to 128 output tokens and 512 total tokens.

```sh
"$BIN" target --try-suffix-copy my-model/suffix.json < request.json
```

A successful response identifies the route as `suffix-copy`. Its `copied` counter counts request-local copies. Subtract it from `proposed` to obtain the number of table proposals. An invalid table takes the existing buffered fallback path. To use a public DFlash2 fallback before direct decoding, supply the public drafter directory after the table path.

The deployed CLI reproduced the independently replayed counters for both trained tables. It also passed one-, two- and three-token cap checks on a known table hit. A deliberately duplicated table key triggered the direct fallback and reproduced the expected output.

## Study design

The base table uses 96 general training requests. We also trained a table with 48 additional Python edits from 48 source modules at AX Tendem commit `0155d39`, reusing the base table's validation-selected thresholds (two supporting requests and 75% agreement). The base table has 332 entries and the augmented table 650. All training labels came from direct Qwen4 decoding. Held-out prompts were checked for exact tokenized overlap. Some prompt families and output formats recur.

Each serving arm ran twice on one M2 Ultra. The second pass reversed the route and request order. Rates divide all emitted tokens by total request time including prefill. Model loading is excluded. The initial external-disk preflight was retired during model loading. The reported crossover uses a byte-verified copy of the same target on local SSD. Ordered runs on one machine do not qualify M5, CUDA, concurrency or long-context serving.

## Measured serving on M2 Ultra

Rates are output tokens per second. The two suffix tables are compared with request-only copy, the released 1.5 MiB feature student with copy, direct decoding and the 560 MB Qwen MTP.

| Workload | Requests | Copy | Base table | +48 edits | Feature + copy | Direct | Qwen MTP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python edits | 8 | 43.33 | 43.36 | 43.42 | 40.37 | 41.88 | 44.56 |
| Function generation | 6 | 44.12 | 44.38 | 44.72 | 38.67 | 46.65 | 50.70 |
| Mixed confirmation | 12 | 38.30 | 38.61 | 38.50 | 34.52 | 39.99 | 41.51 |
| Multiturn chat | 8 | 31.30 | 31.34 | 31.28 | 27.91 | 32.05 | 32.64 |

Across the six function-generation requests the edit-augmented table made 30 extra proposals at copy abstentions, of which 26 were accepted. It reduced verification rounds from 445 to 419 per pass and improved throughput by 1.35% over request-only copy (paired prompt bootstrap 95% interval +1.04% to +1.75%). Direct and native MTP were both faster on this workload. Across eight multilingual chats the same table made one extra proposal, which was rejected.

The initial token comes from prefill. Direct throughput includes this token and its prefill time. The six routes each reproduced all 1,527 direct output tokens on both passes. For each of 34 requests on both passes we compared rounds, proposals, copies and acceptances against an independent Python replay for all three table/copy policies. A one-token cap can therefore have zero verification rounds.

On four previously measured panels, among all nonterminal copy abstentions with room to propose, the base table predicted the gold token on 150 of 1,348 positions. The frozen neural student already predicted 146 of these 150. The table makes a subset of familiar transitions inexpensive. The difficult neural prediction errors remain a separate training problem. Full prompt-level results and raw hashes are available in the [measurement record](suffix-student-results.json).

## Public and Tendem DFlash2 comparison

A separate mirrored crossover on the same M2 Ultra compared the two suffix tables against the public RadixArk DFlash2 backbone and the Tendem affine8 readout, with fresh direct and native MTP controls. All six routes reproduced every greedy output on both passes.

| Workload | Public DFlash2 | Tendem affine8 | Base table | +48 edits | Direct | Qwen MTP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Six functions, tokens/s | 43.33 | 44.14 | 44.48 | 44.66 | 46.94 | 50.49 |
| Eight multilingual chats, tokens/s | 27.99 | 29.04 | 31.16 | 31.29 | 32.05 | 32.52 |

Compared with public DFlash2, the augmented table measured +3.06% on functions (paired 95% interval +1.75% to +4.04%) and +11.78% on chats (+8.16% to +15.68%). Relative to Tendem affine8 the differences were +1.18% (−0.23% to +2.19%) and +7.73% (+5.21% to +10.39%). The chat comparison measures the benefit of spending little time drafting on this host. The first crossover measured zero correct additional table proposals on those chats. Both direct and native MTP led the augmented table in the comparator run, so it remains opt-in.

## Reproduce the study

The release archive includes the small trained tables, the five direct receipts, the source metadata for the 48 additional training edits, and the raw measurements. The same receipts reproduce both tables without target weights, MLX or a GPU.

```sh
python3 "$BENCH/suffix_student.py" study --original receipts --extra receipts \
  --edits receipts/edits.json --output rebuilt
cmp rebuilt/suffix.json models/suffix.json
cmp rebuilt/suffix-edits.json models/suffix-edits.json
```

For the timed research binary, start with the [v0.3.24 serving engine](recurrent-student.md#reproduce) before the state-audit overlay. Apply `suffix-table.patch` and then `suffix-student.patch`. Rebuild `qwen4_expert_precision` with the same release flags. Set PRIOR_LIVE and PRIOR_MODELS to the live and model directories from the v0.3.24 archive. ORIGINAL and EXTRA contain the original and expanded direct capture receipts. The comparator executable is the [Qwen4 prompt-cache panel](compact-pair.md#text-context-diagnostic). PUBLIC and TENDEM identify the pinned public and released affine8 readout configurations from that study.

```sh
python "$BENCH/suffix_student_live.py" --engine "$ENGINE_BIN" --target "$TARGET" \
  --models rebuilt --parent "$PARENT" --four "$FOUR" --edits receipts/edits.json \
  --previous "$PRIOR_LIVE" --output live
python "$BENCH/suffix_comparators.py" --engine "$ENGINE_BIN" --comparator "$PANEL_BIN" \
  --target "$TARGET" --public "$PUBLIC" --tendem "$TENDEM" --four "$FOUR" \
  --models rebuilt --live live --output comparators
python "$BENCH/suffix_student_gaps.py" --original "$ORIGINAL" --extra "$EXTRA" \
  --prior-models "$PRIOR_MODELS" --models rebuilt --output gaps.json
python "$BENCH/suffix_cli_smoke.py" --engine "$BIN" --target "$TARGET" \
  --models rebuilt --live live --output smoke.json
```
