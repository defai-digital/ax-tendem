# Timing the Qwen4 host readout with live target features

Load the released v0.3.48 seed-7351 encoder and readout. Use the 256 most frequent output tokens from the original native tool training split, with ascending token ID as the tie-breaker. At model load, use the target embedding implementation to gather and normalize their rows. At runtime gather other token embeddings through the target. Score each verified prefix using the current target hidden state and the same BF16 rounding points, token order, margin 32 and stop rule as the validated MLX head. Time the complete synchronous nomination, including feature access, on the original validation panel in forward and reverse request order. Retain all abstentions in timing. Compare every direct output and every decision with the frozen reference and report mean time separately on the cheap policy's abstentions. The embedding cache is fitted exclusively on training requests. Report its memory, alongside the host-side weight copies.

After a correct run, substitute the measured component cost into the existing validation replay, select a margin separately for each seed, then score the three known evaluation panels at that margin. A positive result on known requests motivates a measured comparison against the cheap policy on independent requests. Keep model selection separate from end-to-end timing and retain all negative results.

The first integration showed slower calls for missing embedding rows. The target stores its embedding as MXFP8, with four E4M3 values per little-endian word and one E8M0 scale per group of 32. Before measuring a second implementation, we reconstructed 5,124 training rows and 1,796 validation rows from the pinned target shard. Every feature value agreed with the target capture. The second implementation retains the identical training cache and decodes missing rows directly from the contiguous target weights on the host. Apply the same mirrored measurements, per-position correctness checks and replay rule to both seeds.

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
