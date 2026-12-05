# Folded vocabulary readout for the Qwen4 feature drafter

An independent AX encoder produces a 128-dimensional coordinate for the next token. The earlier route expanded this into 2,048 features and applied the target's full vocabulary head. This release precomputes the affine projection of the decoder and bias into token scores. A second version retains 2,333 vocabulary IDs seen in the 96 original training requests or their completions, including terminal IDs. The target still checks each proposed token. The 96 MBPP adaptation prompts and the evaluation panels contributed no shortlist IDs.

## End-to-end measurements

Each route ran twice in fresh processes on one M2 Ultra, in mirrored order with reversed prompt order on the second pass. Rates include prompt processing at concurrency one. All eight routes reproduced the direct output on each of the 34 requests in both launches.

| Tokens/s | MBPP code, 16 | Prior functions, 6 | Mixed confirmation, 12 |
| --- | ---: | ---: | ---: |
| Direct | 41.97 | 46.87 | 39.97 |
| Native MTP | 44.36 | 50.31 | 41.02 |
| Verified copy | 39.74 | 44.00 | 38.23 |
| Frozen AX student | 37.15 | 38.78 | 34.44 |
| Frozen AX + full folded head | 37.96 | 39.91 | 35.50 |
| Frozen AX + shortlist | 37.18 | 39.71 | 35.09 |
| Code AX student | 38.63 | 41.04 | 33.82 |
| Code AX + shortlist | 39.57 | 42.59 | 35.34 |

With the code-trained encoder, changing only its readout on the 16 MBPP prompts measured +2.44% (paired 95% interval +1.74% to +3.11%). The readout changes floating-point rounding. The verifier retained final token identity in these greedy tests.

In a separate five-route crossover on the MBPP panel, the code-trained shortlist reached 39.61 tokens/s, public DFlash2 38.74, compatible Tendem 39.41, direct 42.05 and native MTP 44.67. Relative to public DFlash2 the difference was +2.24% (paired 95% interval -0.56% to +5.14%). These intervals condition on one host and these short requests.

## Which nominations change?

The projected weights use BF16, the offsets use FP32 and the coordinate is cast to BF16 for scoring. The full readout has 248,320 rows. The shortlist adds 606,724 bytes of weight tensors and an ID map to the encoder bundle. The target continues to use its full output head.

At 394 nonterminal held-out code positions where copying abstained, the frozen encoder with its original readout nominated 142 correct tokens. The shortlist contained 309 of the 394 gold tokens and nominated 141 correctly. The folded full head agreed with the original at 392/394 positions and the shortlist at 389/394. These statistics use the same direct prefixes at every eligible position. The serving tables include only events actually visited. For the original encoder with its original, full folded and shortlisted heads, the four offline counters matched live on each of the 12 mixed and 16 MBPP requests in both passes.

## Run the opt-in CLI

Use the pinned target and AX Engine toolchain from the [buffered MLX build instructions](prefix-copy-cli.md#build-and-run), using the preparation script from this release. Download and extract the release archive. The bundle contains the all-code encoder from v0.3.26, the readout, and its sorted token map.

```sh
gh release download v0.3.27 --repo defai-digital/ax-tendem --pattern qwen4-35b-folded-feature-and-measurements.tar.gz
tar -xzf qwen4-35b-folded-feature-and-measurements.tar.gz
"$BIN" "$TARGET" --try-folded-feature folded/bundle < request.json
```

The response contains the selected route, output token IDs and proposal counts. Supplying a public DFlash2 directory as the final argument enables public fallback. Direct decoding handles requests that exhaust the available routes. The loader checks the encoder, target index, actual vocabulary shard, decoder basis, readout tensor and sorted ID map. The buffered CLI was exercised with caps 1–3, a complete request, an incompatible basis and a corrupted map. The measured deployment envelope is short greedy text requests on M2 Ultra.

## Reproduce the comparison

Use the [v0.3.25 research engine and live archive](suffix-student.md#reproduce-the-study) and [v0.3.26 code training archive](code-student.md#reproduce). Set PREVIOUS to the v0.3.25 live directory, ROWS and EXTRA to the original feature capture directories, PARENT to the released 1.5 MiB frozen student, and FOUR to the affine4 MTP. Each output directory must be new.

```sh
git -C "$ENGINE" apply "$BENCH/folded-student.patch"
cp "$BENCH/folded_readout.rs" "$ENGINE/crates/ax-engine-mlx/src/"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
python "$BENCH/folded_student.py" --original "$ROWS" --extra "$EXTRA" --target "$TARGET" --parent "$PARENT" --output readouts
python "$BENCH/folded_student_eval.py" --original "$ROWS" --extra "$EXTRA" --target "$TARGET" --parent "$PARENT" --models readouts --code-plan study/plan.json --code-rows study/rows --output offline.json
python "$BENCH/folded_student_live.py" --engine "$ENGINE_BIN" --target "$TARGET" --parent "$PARENT" --four "$FOUR" --adapted folded/bundle --models readouts --previous "$PREVIOUS" --offline offline.json --code-plan study/plan.json --code-rows study/rows --output live
python "$BENCH/folded_comparators.py" --engine "$ENGINE_BIN" --comparator "$PANEL_BIN" --target "$TARGET" --public "$PUBLIC" --tendem "$TENDEM" --four "$FOUR" --bundle folded/bundle --plan study/plan.json --rows study/rows --output controls
python "$BENCH/folded_cli_smoke.py" --engine "$BIN" --target "$TARGET" --bundle folded/bundle --live live --output smoke.json
```

The first eight-route timing used the research prototype. The final implementation shares the nominal scoring operation with the buffered CLI and checks the target shard when opening the model. The five-route comparison used this final implementation. [Counters, percentiles, intervals and per-request replay parity](folded-student-results.json) · [Checkpoint and raw measurements](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.27)
