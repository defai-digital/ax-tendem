# Training the native Qwen4 encoder against its strongest competing token

Compare the two released 172-request cross-entropy encoders against new encoders trained from the identical v0.3.39 parent on exactly the same rows, minibatch indices, optimizer, frozen readout and 96 updates. Use seeds 7351 and 7352. Keep the v0.3.47 base loss intact. For each in-shortlist nonterminal teacher label, add 0.5 times the positive part of 32 minus the teacher token's score advantage over the highest-scoring *different* token. Average the extra loss over all minibatch rows. Stop labels and out-of-shortlist labels retain only their existing objectives. All logits used to train the encoder are computed using the existing FP32 training path. Deployment scoring uses the existing BF16 path.

Reuse the validation-selected cost rule, the fixed margin 32 comparison, the two-anchor baseline, the three historical evaluation panels and the invocation costs of v0.3.47. The 32 previously fresh requests have since been analyzed and are a known panel. Compare the two new models with their respective published 172-request controls. For each seed record covered-token ranking errors, correct low-confidence predictions, calls, actual verifier rounds by replay and modeled cost. Require both seeds to reduce validation-selected modeled time against both their matched controls and the cheap baseline on all three evaluation panels before conducting a new live trial on independent requests. Preserve negative results. A change in confidence calibration alone may change the number of nominations at margin 32.

## Validating the neural invocation cost

Measure the first registered ranking checkpoint on the 32 native validation requests. Walk direct target trajectories and time a single call to the Rust folded readout at each legal anchor, after synchronizing the target logits. Include lookup of the verified token embedding, feature normalization and projection, BF16 readout, synchronization, host scan and threshold decision. Keep teacher advancement outside the timer. Run the requests twice in opposite orders, excluding a four-token warm-up per launch. Report costs for all calls and, separately, only the positions where the existing schema-plus-anchors control visits and abstains. Check direct IDs, selected positions and nominations against the reference. Treat this as a component measurement with a resident target. Use the validation mean as a sensitivity check on the fixed 0.4 ms screening assumption; it cannot establish end-to-end gains.

## Matched training results

The v0.3.47 training recipe reproduced both control bundles byte for byte. At a fixed margin of 32, training against the strongest competing token increased the number of correct proposals for both seeds on all four panels. The table shows correct proposals divided by all neural proposals along each replayed trajectory. Each panel contains 32 requests.

| Panel | Seed 7351 control → ranking | Seed 7352 control → ranking |
| --- | --- | --- |
| Validation | 25/41 → 28/45 | 27/38 → 31/46 |
| Test | 15/24 → 17/25 | 13/24 → 18/26 |
| Confirmation | 24/38 → 28/44 | 28/42 → 33/46 |
| Previously evaluated v0.3.47 panel | 19/32 → 27/40 | 23/36 → 29/46 |

With the registered 0.4 ms invocation cost, validation selected the cheap schema-and-anchor policy alone for every checkpoint. The best validation break-even costs among the tested margins were 0.122 ms per encoder invocation for seed 7351 (margin 64) and 0.157 ms for seed 7352 (margin 32). These are model estimates derived from complete replayed schedules with unchanged verifier costs.

The Rust measurement reproduced every direct output and all 3,494 neural nominations, including abstentions, across two opposite request orders. The baseline needed a candidate at 365 positions per pass. Calls at those positions averaged 0.392 and 0.393 ms, or 0.392 ms pooled (median 0.378, p95 0.478). Replacing the original 0.4 ms assumption with the observed mean still selected the cheap policy alone for both seeds and their matched controls. A new end-to-end trial was therefore outside the registered promotion rule. This experiment measures one checkpoint on one M2 Ultra.

## Reproduction

Follow the [v0.3.47 data and engine preparation](native-tool-anchor-results.md#reproduction). Use the released v0.3.47 `training/fit` directory as `CONTROLS`. The rank comparison uses the same parent, teacher, splits and update budget.

```sh
python "$B/native_tool_scale_fit.py" --ranking --model "$MODEL" --parent "$EXPANDED" \
  --controls "$CONTROLS" --capture "$CAPTURE" --plan training-plan --extra extra \
  --target "$TARGET" --source "$TOOLACE" --timing "$TIMING" --output rank-fit
git -C "$ENGINE" apply "$B/native-folded-cost.patch"
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --features qwen4-context-probe --bin qwen4_expert_precision)
python "$B/native_folded_cost.py" --engine "$RUNTIME" --target "$TARGET" --source "$TOOLACE" \
  --model "$MODEL" --capture "$CAPTURE" --bundle rank-fit/rank-7351 --output measured
```

The [v0.3.48 checkpoints and raw measurements](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.48/qwen4-35b-native-tool-ranking.tar.gz) contain 4,332,286 bytes. SHA-256 is `42da860c0a35036295346fee32a0f975f7ddbcf5bc90f23af46adc029ea3d693`. The archive includes both trained bundles, the four-panel replay and both measured passes.

## Post-release host-resident readout

On the same M2 Ultra, NumPy linked to Apple Accelerate evaluated the downloaded seed-7351 checkpoint at all 365 validation positions where the cheap policy abstained. Inputs were already in host memory. The timer includes both feature normalizations, both matrix products, rounding coordinates and scores to BF16, and the top-two margin decision. Mean times were 0.056 and 0.055 ms in opposite request orders. All 730 decisions matched the measured MLX calls, including abstentions. Synchronizing the live hidden state, obtaining the verified token embedding and any effect on subsequent target work are outside this timing. An integrated measurement is needed to decide whether to change dispatch.

```sh
VECLIB_MAXIMUM_THREADS=1 python "$B/native_host_readout.py" --capture "$CAPTURE" \
  --release native-tool-ranking
```
