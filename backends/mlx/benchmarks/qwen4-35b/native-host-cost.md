# Timing the Qwen4 host readout with live target features

Load the released v0.3.48 seed-7351 encoder and readout. Use the 256 most frequent output tokens from the original native tool training split, with ascending token ID as the tie-breaker. At model load, use the target embedding implementation to gather and normalize their rows. At runtime gather other token embeddings through the target. Score each verified prefix using the current target hidden state and the same BF16 rounding points, token order, margin 32 and stop rule as the validated MLX head. Time the complete synchronous nomination, including feature access, on the original validation panel in forward and reverse request order. Retain all abstentions in timing. Compare every direct output and every decision with the frozen reference and report mean time separately on the cheap policy's abstentions. The embedding cache is fitted exclusively on training requests. Report its memory, alongside the host-side weight copies.

After a correct run, substitute the measured component cost into the existing validation replay, select a margin separately for each seed, then score the three known evaluation panels at that margin. A positive result on known requests motivates a measured comparison against the cheap policy on independent requests. Keep model selection separate from end-to-end timing and retain all negative results.

The first integration showed slower calls for missing embedding rows. The target stores its embedding as MXFP8, with four E4M3 values per little-endian word and one E8M0 scale per group of 32. Before measuring a second implementation, we reconstructed 5,124 training rows and 1,796 validation rows from the pinned target shard. Every feature value agreed with the target capture. The second implementation retains the identical training cache and decodes missing rows directly from the contiguous target weights on the host. Apply the same mirrored measurements, per-position correctness checks and replay rule to both seeds.

## Results on M2 Ultra

On M2 Ultra, direct access to the target’s packed input embeddings brought the independent readout to 0.134 and 0.131 ms per call for two trained checkpoints at the cheap policy’s abstentions. The earlier all-MLX measurement was 0.392 ms for the first checkpoint. Each implementation and checkpoint ran 32 validation requests in two opposite orders. All direct outputs and all 13,976 nominations or abstentions matched their frozen references. Each pair of passes contained 480 cache hits and 250 misses at the positions where the existing policy needed a candidate. The two checkpoints ran in separate sessions on one machine. These are component timings.

Lower times are better. The final three columns give modeled time changes against the existing schema-and-anchor policy, with margins chosen only on validation. Negative changes indicate less time.

| Seed | Uncached embedding source | Cache hit (ms) | Cache miss (ms) | Combined (ms) | Selected margin | Test | Confirmation | Known v0.3.47 |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 7351 | MLX gather | 0.115 | 0.387 | 0.208 | disabled | +0.000% | +0.000% | +0.000% |
| 7352 | MLX gather | 0.130 | 0.415 | 0.228 | disabled | +0.000% | +0.000% | +0.000% |
| 7351 | Direct MXFP8 | 0.131 | 0.138 | 0.134 | disabled | +0.000% | +0.000% | +0.000% |
| 7352 | Direct MXFP8 | 0.129 | 0.134 | 0.131 | 32 | -0.057% | -0.029% | +0.118% |

Seed 7351 selected the cheap policy alone. Seed 7352 selected margin 32. Its modeled time changed by -0.057% on test, -0.029% on confirmation and +0.118% on the known v0.3.47 panel.

On the previously evaluated v0.3.47 panel, the two learned top-1 predictions can save at most 1.51% and 1.45% of modeled time even with a free call, perfect admission and no margin requirement. A hypothetical perfect successor can save 5.55% within the same one-proposal schedule. Improving the predicted token or changing the schedule offers more room than further reducing readout time alone. No new end-to-end throughput or CUDA result was measured.

## Reproduce the comparison

Use the [v0.3.48 target, engine and direct feature captures](native-tool-ranking.md#reproduction) and extract its published checkpoint archive as RANKING. MODEL contains the original native tool training, validation and test receipts. EXTRA and PLAN are the v0.3.47 expanded capture and request plan. B is the absolute path to this benchmark directory. Start from the v0.3.48 research checkout with its folded timing patch applied.

```sh
git -C "$ENGINE" apply "$B/native-host-cost.patch"
cp "$B/host_folded_readout.rs" "$ENGINE/crates/ax-engine-mlx/src/"
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --features qwen4-context-probe --bin qwen4_expert_precision)
python "$B/native_embedding_parity.py" --target "$TARGET" --model "$MODEL" --capture "$CAPTURE"
for seed in 7351 7352; do
  for mode in host packed; do
    python "$B/native_folded_cost.py" --"$mode" --engine "$RUNTIME" --target "$TARGET" \
      --source "$TOOLACE" --capture "$CAPTURE" --model "$MODEL" \
      --bundle "$RANKING/fit/rank-$seed" --output "$mode-$seed"
    python "$B/native_host_screen.py" --seed "$seed" --target "$TARGET" --source "$TOOLACE" \
      --model "$MODEL" --release "$RANKING" --capture "$CAPTURE" --extra "$EXTRA" \
      --plan "$PLAN" --measurement "$mode-$seed" > "screen-$mode-$seed.json"
  done
done
```

The cache payload is 2 MiB for 256 normalized FP32 embedding rows. Encoder, readout, bias and token-ID vectors add about 4.09 MiB of payload. These figures exclude allocator overhead, temporary buffers and resident target weights. Total process memory and startup time were outside this measurement.

For an upper bound on the benefit of a better invocation policy, a separate replay gives the policy perfect knowledge of future tokens, makes the neural call free and allows any nonterminal top-1 nominee regardless of margin. It optimally chooses which correct nominations to use along the trajectory. A second bound supplies the correct token at every legal abstention. Both keep the measured verifier costs, existing cheap proposals, one-proposal limit and output cap. The difference estimates how much time is unavailable to a change in dispatch alone under this cost model.

The [v0.3.49 measurement archive](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.49/qwen4-35b-native-host-readout.tar.gz) contains the raw passes, four replay reports and embedding checks. SHA-256 is `871206e0754686afb26ab97e58826b121932484428df7d504df45fb77d0775bb`. Reuse the v0.3.48 weights.

## Post-release candidate coverage

We downloaded the release archive and replayed the same four panels with both checkpoints. Adding `--rank-bounds` to the screen command reports the best attainable modeled time savings if a free policy could identify a correct successor anywhere in the top K. Ties follow serving token-ID order and tokens outside the shortlist never qualify. On the 32 known v0.3.47 requests the bounds were:

| Seed | Top 1 | Top 2 | Top 4 | Top 16 | All 4,207 shortlist IDs | Any target token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7351 | 1.51% | 1.87% | 2.11% | 2.48% | 4.09% | 5.55% |
| 7352 | 1.45% | 1.88% | 2.10% | 2.63% | 4.09% | 5.55% |

Even ideal selection from the existing top 16 would save under 2.7% of modeled time on this panel, before paying for any selector or readout. This limits the case for further work on dispatch alone. A larger gain would require improved candidate coverage, a different proposal schedule, or a cheaper verifier. All bounds assume the same per-round costs and singleton fallback.
