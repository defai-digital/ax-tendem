# Direct target steps when the trained Qwen4 head abstains

The buffered `--try-trained-feature` route now advances the target directly when it has no candidate. Previously it passed an unused token ID and a one-token budget to the pair verifier. Both routes commit one target token in this case. Direct execution avoids the verifier's candidate-related work. The trained model, its copy policy, and the verification of actual proposals use the same weights and settings.

## End-to-end measurements

| Route | 32 chat requests, tokens/s | 16 Python requests, tokens/s |
| --- | ---: | ---: |
| Direct decoding | 46.70 | 43.91 |
| Trained head with previous singleton path | 45.04 | 43.75 |
| Trained head with direct singleton path | 46.03 | 44.07 |

On chat, the change was **+2.20%** against the same trained drafter (paired 95% interval +1.88% to +2.43%). It remained 1.44% below direct decoding (−1.99% to −0.93%). On Python, the change was +0.72% against the previous path (−0.44% to +1.51%) and +0.35% against direct (−1.20% to +1.68%).

Each pass on the chat requests had 1,376 rounds with no proposal out of 1,452 total. The verifier accepted 52 of 76 proposals. Measured singleton verification time fell from 18.17 to 17.63 ms on average across the two passes. Each Python pass had 431 singletons out of 602 rounds and 135 accepted proposals out of 171. The mean singleton time fell from 18.23 to 17.83 ms. In both panels the per-request counts of rounds, copies, proposals and acceptances matched the v0.3.34 references.

Measurements use the v0.3.33 blended head at margin 6 with copy mask 128 and the MXFP4 target on one M2 Ultra. Each process warmed up separately. Direct, previous and new routes each ran twice, reversing route and request order on the second pass. Throughput includes prefill and decode and excludes model startup. All outputs matched direct, including the 1,536 chat and 744 Python tokens per pass. These are the earlier 48 transfer requests. All chat requests reached the 48-token cap. The 16 Python outputs retain the previously measured 6/16 task score. [v0.3.34 reference panel, task scores and raw inputs](discriminant-copy-results.md)

## Buffered endpoint checks

The rebuilt CLI matched the recorded direct output and the trained-route counters on one chat, one Python and one workflow request that each exercised both accepted proposals and singletons. Additional calls covered output caps of one and two, the Fisher head with copying disabled, the blended head with its default mask and fallback to direct for an invalid manifest. A ninth call forced abstention throughout a Python answer with a 64-token limit. It emitted the same 37 tokens as direct and required 37 post-prefill rounds, including the final step that predicted EOS.

## Use and reproduce

Rebuild the opt-in buffered endpoint with `prepare_copy_cli.py` as in the trained model instructions. Existing v0.3.33 manifests select the same weights and margin. The change applies to the trained feature route when the head abstains or the remaining budget allows only a singleton. [Build and run the trained drafter](discriminant-student.md#run-or-reproduce)

To reproduce the timed research comparison, use the v0.3.34 copy-mask benchmark binary as OLD. Apply `trained-abstention.patch` to that same research checkout and rebuild `qwen4_expert_precision` as NEW. The trained model is in the v0.3.33 archive. The reference panel is in the v0.3.34 archive. The v0.3.35 asset also supports the audit command without loading any model.

```sh
B=backends/mlx/benchmarks/qwen4-35b
python "$B/trained_abstention.py" serve --engine "$OLD" --candidate "$NEW" \
  --target "$TARGET" --bundle discriminant/confirmation/frozen-0.5 \
  --reference copy-admission/serving --output measured
python "$B/trained_abstention.py" audit --live abstention/live --reference copy-admission/serving
```

[Raw timings and buffered endpoint checks](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.35) · [Weights and manifest](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.33)
