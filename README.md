<div align="center">

<img src="docs/images/ax-tendem-banner.svg" alt="" width="100%">

# AX Tendem

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![MLX](https://img.shields.io/badge/MLX-Apple%20Silicon-111111)](docs/README.md#repository)
[![CUDA](https://img.shields.io/badge/CUDA-SGLang-76B900?logo=nvidia&logoColor=white)](https://github.com/defai-digital/ax-engine-sglang)

</div>

AX Tendem trains and evaluates speculative drafters for MLX and SGLang.
A drafter proposes one or more tokens at a time. The target model verifies
the proposals and decides which tokens to emit.

The published BF16 Qwen3.8-27B drafter is the starting point for serving
on NVIDIA. The 4-bit 27B drafter and the Qwen4-35B studies are experimental.
Apple M5 and later are the primary MLX deployment target. The M2 results
below are development measurements.

[Quick start](#quick-start) · [Components and workflow](#components-and-workflow) · [Measured throughput](#measured-throughput) · [Prepare a workspace](#prepare-a-workspace) · [Documentation](docs/README.md)

**Qwen4 matched-width serving.** On one RTX PRO 6000 and 36 natural-stop holdout requests, Tendem reached 217.64 tokens/s vs public DFlash2’s 197.06 on the AX Quant NVFP4-expert target at width eight (+10.44%). At width four the relative gain was +14.06% and Tendem served 201.33 tokens/s. The official BF16 target measured −2.03% at width eight and −0.46% at four. Neither target met the 15% natural-stop goal. [Both panels, task scores and projection crossover](backends/sglang/benchmarks/qwen4_35b/stable/README.md#same-host-precision-and-verification-width-comparison)

**Qwen4 stopping behavior.** One coding request accounted for 14 of 17 extra NVFP4 verification rounds when the benchmark forced 64 output tokens. With natural stopping, both routes completed that request in four rounds with identical output. A separate replay tested shortening verification near the request limit on both target precisions. [Stop audit and width replay](backends/sglang/benchmarks/qwen4_35b/stable/README.md#what-happens-after-a-forced-stop)

**Qwen4 serving on a second RTX PRO 6000.** With the same tuned BF16 verifier tile, Tendem served 192.37 tokens/s against public DFlash2's 188.17 (+2.23%, eight development requests). On the AX Quant NVFP4 target, the W4A16 drafter with FP8 nomination and fused projection served 237.15 vs 245.17 tokens/s (−3.27%, 36 natural-stop holdout requests). The two NVFP4 hosts reproduced the same outputs and verification counts per route. Elapsed time accounts for the reversal in throughput. Neither candidate reached the 15% speed target. [Cross-host timing analysis](backends/sglang/benchmarks/qwen4_35b/stable/README.md#diagnosing-the-nvfp4-holdout) · [BF16 tile comparison](backends/sglang/benchmarks/qwen4_35b/stable/README.md#bf16-verifier-tile-in-serving) · [NVFP4 holdout and quality](backends/sglang/benchmarks/qwen4_35b/stable/README.md#gathered-projection-in-serving)

**Qwen4 shortlist projection on RTX PRO 6000.** The opt-in SM120 kernel reproduced the ordered top 16 token IDs and scores at all 480 tested positions across BF16 and FP8 nomination and verification widths four and eight. On one repeatedly replayed candidate pool, the projection took 0.0103 ms versus 0.0266 ms. This measures one draft operation. The 15% end-to-end target remains open for both BF16 and NVFP4. [GPU measurements](backends/sglang/benchmarks/qwen4_35b/stable/README.md#fusing-the-gathered-shortlist-projection-on-sm120) · [Alternate-token upper bounds](backends/sglang/benchmarks/qwen4_35b/stable/README.md#replacing-the-seventh-draft-token-with-a-sibling)

**Qwen4 teacher-supervised fusion.** On a 36-request holdout, a fusion update trained from each target’s own verifier achieved 229.88 vs 225.60 tokens/s on BF16 (+1.90%) and 289.46 vs 281.73 on NVFP4 experts (+2.74%, interval includes zero). The BF16 pair used the same number of verification rounds. The NVFP4 candidate needed 64 more over two passes. The original fusion remains the reference. [Both targets, task scores and source data](backends/sglang/benchmarks/qwen4_35b/stable/README.md#soft-teacher-fusion-in-serving)

**Qwen4 PLE compression.** On one RTX PRO 6000 with NVFP4 experts, row-scaled INT8 reduced the pinned lookup payload from 256 to 130 bytes per row. With both drafters on this table, Tendem served 274.87 tokens/s and public DFlash2 served 261.24 (+5.22%) on eight requests. Direct decoding changed all eight outputs relative to the BF16 table in both passes. On 30 fixed prefixes from those eight requests, the next-token choice matched the BF16 table at 26 positions with row INT8 and 28 with FP8. The BF16 repeat matched all 30. BF16 remains the CUDA reference. [Fixed-prefix scores](backends/sglang/benchmarks/qwen4_35b/stable/README.md#target-predictions-at-identical-prefixes) · [Paired timings and task scores](backends/sglang/benchmarks/qwen4_35b/stable/README.md#row-scaled-int8-ple-in-serving)

**Qwen4 multilingual CUDA verification.** On 12 multilingual requests, shortening verification from eight tokens to four improved both Tendem and public DFlash2. With both at width four, Tendem gained 2.91% on BF16 (139.75 vs 135.80 tokens/s) and 5.08% on NVFP4 (164.45 vs 156.50). All 12 outputs matched public on BF16 and one matched on NVFP4 in each pass. [Matched settings and token counts](backends/sglang/benchmarks/qwen4_35b/stable/README.md#actual-verification-widths-on-multilingual-requests)

**Qwen4 verifier cost and PLE.** On the RTX PRO 6000, the target forward pass took 86.0% of measured stage time on BF16 and 82.8% on NVFP4 at width eight. Giving the Tendem selector an explicit layer-two PLE contribution gained one or two correct first tokens on BF16 and lost one or two on NVFP4 across two seeds and 12 held-out multilingual requests. [Matched-prefix timing and feature experiments](backends/sglang/benchmarks/qwen4_35b/stable/README.md#stage-times-at-matched-verifier-prefixes)

**Qwen4 draft scale calibration.** AX Quant calibration reduced draft projection error by 21.98%. In serving, the calibrated Tendem route beat public DFlash2 by 2.82% on the BF16 target and 1.50% on the NVFP4-expert target across 36 natural-stop requests. The NVFP4 interval includes zero, and Tendem solved one fewer math task. [Both panels, stopping rules and task scores](backends/sglang/benchmarks/qwen4_35b/stable/README.md#serving-with-calibrated-w4a16-scales)

**Qwen4 BF16 target.** On one RTX PRO 6000, Tendem with BF16 draft weights and BF16 nomination reached 230.51 tokens/s against public DFlash2’s 225.33 on 36 natural-stop requests (+2.30%). All 36 token streams and verification counts matched across both launches. On the same target, the W4A16 draft MLP and FP8 head gained 3.16%. [Results and task scores](backends/sglang/benchmarks/qwen4_35b/stable/README.md#bf16-target-confirmation-on-the-rtx-pro-6000)

**Qwen4 PLE memory placement.** On eight requests run twice on one RTX PRO 6000, moving the target's BF16 n-gram table from pinned host memory to the GPU raised Tendem throughput from 268.79 to 269.82 tokens/s (+0.38%) and used about 38 GiB more GPU memory. All eight outputs matched across placements in each pass. [Direct, DFlash2 and Tendem comparison](backends/sglang/benchmarks/qwen4_35b/stable/README.md#ple-table-placement-on-the-rtx-pro-6000)

**Qwen4 CUDA joint precision.** On one RTX PRO 6000 with an AX Quant NVFP4-expert target, a W4A16 draft MLP and FP8 nomination delivered 293.06 tokens/s against public DFlash2's 281.60 on 36 natural-stop requests (+4.07%, paired 95% interval +1.46% to +6.70%). The 24-request confirmation panel gained 9.65%. On the 36 requests Tendem solved 6/12 math problems and public solved 7/12. Both routes reproduced their own outputs across launches. [Timing and task scores](backends/sglang/benchmarks/qwen4_35b/stable/README.md#matched-width-eight-w4a16-confirmation-on-the-same-host)

**Qwen4 joint precision study.** On 32 M2 Ultra tool requests, 227 of the independent drafter's 330 additional verification rounds relative to native MTP corresponded to the difference in accepted children outside tool calls. On an RTX PRO 6000, AX Quant NVFP4 reduced the two learned matrices of a separate feature drafter from 2,125,568 to 597,824 bytes. Correct gated predictions fell on both seeds. This CUDA replay measured weight precision on captured prefixes. [Measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/native-joint-precision.md)

**v0.3.50 trains an independent request-conditioned Qwen4 pointer.** The request-conditioned pointer recovered correct tokens outside the fixed 4,207-token readout. On 32 new longer tool requests, 93 of 160 missing successor tokens were available from the request. The two state-conditioned models ranked 34 and 32 of those tokens first, including the option to abstain. The gains in modeled decode time varied by training seed. On the same 32 requests, the existing independent drafter served 35.74 tokens/s on M2 Ultra, against 30.26 for DFlash2, 34.94 for direct decoding and 36.20 for native Qwen MTP. A matched predecessor-conditioned scoring experiment also missed its two-seed threshold. [Training, results and reproduction](backends/mlx/benchmarks/qwen4-35b/native-request-pointer.md)

**v0.3.49 measures the live CPU readout for Qwen4.** On M2 Ultra, direct access to the target’s packed input embeddings brought the independent readout to 0.134 and 0.131 ms per call for two trained checkpoints at the cheap policy’s abstentions. The earlier all-MLX measurement was 0.392 ms for the first checkpoint. The four known panels do not support enabling this readout by default. [Results and reproduction](backends/mlx/benchmarks/qwen4-35b/native-host-cost.md)

**v0.3.48 measures the cost of independent Qwen4 candidate ranking.** On M2 Ultra, the neural readout averaged 0.392 ms at positions where the cheap drafter needed help. The two trained encoders needed at most 0.122 and 0.157 ms per call to break even on validation. Both found more correct tokens on every evaluated panel. The serving default stays with the existing policy. [Results, checkpoints and reproduction](backends/mlx/benchmarks/qwen4-35b/native-tool-ranking.md)

**v0.3.47 measures two learned token pairs and a larger independent training set.** On one M2 Ultra, the two-entry fallback improved throughput over the existing schema drafter by 1.08% on 32 short tool requests (paired 95% interval +0.35% to +1.85%). The change on 16 larger catalogs was +0.71% (−0.36% to +1.96%). All 384 outputs matched direct decoding. Increasing neural training from 96 to 172 requests at fixed compute produced mixed results across two seeds. [Measured throughput, checkpoints and reproduction](backends/mlx/benchmarks/qwen4-35b/native-tool-anchor-results.md)

**v0.3.46 speeds up Qwen4 tool-schema decoding on larger catalogs.** On 16 tool requests on M2 Ultra, taking a direct target step when the schema drafter abstained raised throughput from 37.68 to 37.92 tokens/s (+0.63%, paired 95% interval +0.42% to +0.85%). All 128 outputs matched direct. An independent parameter-position model correctly added 13 proposals across two held-out splits and saved six verifier rounds. Two independently trained feature encoders improved candidate accuracy on validation, but their estimated cost favored leaving them disabled. [Timings and remaining prediction gaps](backends/mlx/benchmarks/qwen4-35b/native-tool-schema-results.md)

**v0.3.45 speeds up the independent Qwen4 tool drafter when it has no candidate.** On one M2 Ultra, direct target steps in those rounds raised throughput from 45.44 to 45.94 tokens/s on 32 tool requests (+1.09%, paired 95% interval +0.29% to +1.95%). On 16 new requests with 1,024–1,364 input tokens, the original independent schedule reached 37.43 tokens/s, direct decoding 36.72 and Qwen native MTP 38.34. All five routes reproduced the direct output on this longer panel. [Measurements, task quality and CLI instructions](backends/mlx/benchmarks/qwen4-35b/suffix-tool-context.md)

**v0.3.44 measures two-token chains from the independent Qwen4 drafter.** The two-token chain delivered 45.85 tokens/s on 32 Qwen4 tool requests on one M2 Ultra. It used 1,605 verification rounds per pass, compared with 1,742 for the same table limited to one child. The paired throughput change was +0.42% (-0.20% to +1.05%) versus that single-child control and -2.27% (-3.16% to -1.38%) versus Qwen native MTP. [Measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/native-tool-chain-results.md)

**v0.3.43 adds an experimental SGLang worker for the independent Qwen4 drafter.** In CPU replay of 32 tool requests, the learned table reduced stock NGRAM verification rounds from 1,782 to 1,701 (4.55%). Across two mixed CUDA trace panels the change was close to zero. CUDA serving speed remains unmeasured. [Results and reproduction](backends/sglang/benchmarks/qwen4_35b/native-suffix.md)

**v0.3.42 checks tool-schema proposals in live Qwen4 decoding.** The opt-in drafter gained 50 correct proposals on 32 tool requests and used 26 fewer verification rounds. The tool-schema route produced 47.09 tokens/s, compared with 46.77 for the same independent drafter with schema proposals disabled. Its paired change was +0.68% (95% interval -0.02% to +1.44%). [Measurements and buffered serving](backends/mlx/benchmarks/qwen4-35b/native-tool-candidate-results.md)

**v0.3.41 compares the independent drafter with DFlash2 and native MTP on new tool requests.** The independently trained table delivered 46.98 tokens/s on 32 fresh Qwen4 tool-call requests on M2 Ultra. Its paired change versus direct was +2.49% (+0.55% to +4.34%), versus DFlash2 +20.53% (+18.31% to +22.69%) and versus Qwen native MTP -2.55% (-3.63% to -1.38%). [Weights, verifier counts and serving results](backends/mlx/benchmarks/qwen4-35b/native-tool-replication-results.md)

**v0.3.40 measures an independent Qwen4 drafter on native tool prompts.** A 51 KB table trained on 96 requests reached 43.62 tokens/s on M2 Ultra. Across 32 distinct tool requests its paired change versus direct decoding was +2.78% (+1.38% to +4.06%). Native Qwen MTP reached 44.72 tokens/s. [Weights, tool quality and timing](backends/mlx/benchmarks/qwen4-35b/native-tool-results.md)

**v0.3.39 evaluates the independent drafter on unseen tool names.** The expanded Qwen4 drafter reached 34.51 tokens/s on 32 new ToolACE requests on M2 Ultra. Its paired change against the released tail was +0.36% (-0.18% to +0.90%) and against direct decoding -0.32% (-1.04% to +0.44%). [Model, task scores and seven-route comparison](backends/mlx/benchmarks/qwen4-35b/toolcall-results.md)

**v0.3.38 measures the independent readout on Python and structured workflows.** The v0.3.37 drafter reached 45.03 tokens/s on 16 Python tasks and 39.55 on 18 workflows on M2 Ultra. Against direct decoding the paired changes were +2.58% (+1.70% to +3.56%) and -0.62% (-1.10% to -0.13%). All four routes matched direct in both passes. [Task results and intervals](backends/mlx/benchmarks/qwen4-35b/contrastive-tasks.md)

**v0.3.37 trains the independent Qwen4 readout against competing tokens.** On 32 new chats on M2 Ultra, the selected trained drafter reached 47.14 tokens/s, its parent 46.65, direct decoding 47.20 and native Qwen MTP 47.73. All 34 Python and workflow transfer outputs matched direct. [Weights, paired timings and reproduction](backends/mlx/benchmarks/qwen4-35b/contrastive-results.md)

**v0.3.36 measures the cost of halving the independent Qwen4 readout.** On 48 new chats on M2 Ultra, the smaller drafter reached 46.29 tokens/s, direct decoding 47.74 and native Qwen MTP 48.16. At equal proposal thresholds, the two readout sizes had indistinguishable throughput. On RTX PRO 6000, both trained heads reproduced MLX decisions on identical captured inputs. Substituting the actual CUDA target embeddings changed a small number of proposals. [MLX results and weights](backends/mlx/benchmarks/qwen4-35b/discriminant-ranks.md) · [CUDA embedding comparison](backends/sglang/benchmarks/qwen4_35b/feature-readout.md#substituting-the-cuda-target-embedding)

**v0.3.35 speeds up the trained Qwen4 drafter when it declines to propose a token.** On M2 Ultra, using a direct target step in those rounds raised chat throughput from 45.04 to 46.03 tokens/s (+2.20%, paired 95% interval +1.88% to +2.43%). Direct decoding reached 46.70. The 16-task Python comparison was inconclusive. All 48 requests reproduced the direct output, with the same number of proposals and acceptances as the previous trained route. [Benchmark, CLI and reproduction](backends/mlx/benchmarks/qwen4-35b/trained-abstention.md)

**v0.3.34 measures when the independent Qwen4 drafter should copy a token.** On one M2 Ultra, a stricter suffix rule changed the blended drafter from 43.99 to 44.88 tokens/s on 32 chat requests, +2.02% (paired 95% interval +1.21% to +2.76%). Direct decoding reached 46.87 tokens/s. The release also includes 16 Python tasks, 18 workflow requests, and a PyTorch loader for trained heads. [Measurements and task results](backends/mlx/benchmarks/qwen4-35b/discriminant-copy-results.md) · [PyTorch replay](backends/sglang/benchmarks/qwen4_35b/feature-readout.md#trained-head-results)

**v0.3.33 trains the independent Qwen4 drafter to rank newly covered tokens.** On 64 new chat questions on M2 Ultra, the fitted readout correctly proposed 28 tokens from the added rows. Its parent proposed zero correctly. End-to-end speed rose from 44.23 to 44.58 tokens/s, +0.81% (paired 95% interval +0.45% to +1.18%). Direct reached 47.22 and Qwen affine4 MTP 47.60. [Weights, timings and reproduction](backends/mlx/benchmarks/qwen4-35b/discriminant-student.md)

**v0.3.32 tests how much distinct chat training data helps the independent Qwen4 drafter.** On one M2 Ultra, the 1,024-request model reached 44.75 tokens/s on 32 held-out chat questions, compared with 44.73 for 128 training requests and 47.43 for direct decoding. The paired change from 128 to 1,024 requests was +0.03% (paired 95% interval -0.32% to +0.39%). The new opt-in inference command loads trained checkpoints and verifies their selected weights. [Data, code transfer and vocabulary results](backends/mlx/benchmarks/qwen4-35b/chat-scale.md)

**v0.3.31 compares Qwen4's four pre-mixer streams with its final mixed feature.** On 16 code and 18 workflow prompts the four-stream AX drafter reached 42.53 and 38.24 tokens/s, compared with 42.49 and 38.41 for the released feature model. [Training, raw measurements and scope](backends/mlx/benchmarks/qwen4-35b/stream-student.md)

**v0.3.30 measures the independent drafter on Python generation and longer retrieval requests.** Adding a learned suffix table improved the gated student by 0.79% on 16 new Python tasks. The combined route remained 2.22% below direct decoding. On twelve longer retrieval requests all five routes matched direct, and three answers met the strict JSON requirement. [Results and reproducible experiment](backends/mlx/benchmarks/qwen4-35b/cascade-student.md)

**v0.3.29 adds a PyTorch port of the independent Qwen4 feature head.** Its CPU proposals and abstentions matched MLX on all 653 recorded code positions at batch sizes 1 and 32. CUDA serving remains unverified. [Inputs, replay and measurements](backends/sglang/benchmarks/qwen4_35b/feature-readout.md)

**v0.3.28 lets the independent Qwen4 drafter skip uncertain proposals.** On 16 new Python prompts on one M2 Ultra it reached 42.57 tokens/s compared with 40.77 for the previous student (+4.44%). Direct reached 43.74 and native MTP 45.46. All six routes matched the 737 direct tokens in each of two passes. [Opt-in CLI, training controls and workload results](backends/mlx/benchmarks/qwen4-35b/confidence-student.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.28)

**v0.3.27 adds a compact output head for the independent Qwen4 drafter.** Replacing the code-trained student’s original readout with 2,333 precomputed token rows raised it from 38.63 to 39.57 tokens/s on 16 MBPP prompts on M2 Ultra (+2.44%, paired 95% interval +1.74% to +3.11%). Direct decoding reached 41.97 and native MTP 44.36. All eight routes matched the direct output on 34 requests in both passes. [Opt-in CLI, checkpoint and measurements](backends/mlx/benchmarks/qwen4-35b/folded-student.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.27)

**v0.3.26 improves the independent Qwen4 feature drafter on held-out Python tasks.** On 16 MBPP requests on M2 Ultra, code-miss training raised throughput from 36.89 to 38.84 tokens/s (+5.29%). Direct reached 41.97 and native Qwen MTP 44.84. All seven routes returned the same tokens. Both training seeds reduced code verification rounds and increased rounds on mixed prompts. [Weights, controls and task quality](backends/mlx/benchmarks/qwen4-35b/code-student.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.26)

**v0.3.25 adds a CPU-trainable Qwen4 drafter for MLX.** On six function-generation requests, adding a frozen 650-entry suffix table to request-local copying raised throughput from 44.12 to 44.72 tokens/s on one M2 Ultra. Direct decoding reached 46.65 and native Qwen MTP reached 50.70. In a second crossover the augmented table ran 3.06% faster than public DFlash2 on functions and 11.78% faster on chats, while direct and MTP led both panels. [Train and run the opt-in drafter](backends/mlx/benchmarks/qwen4-35b/suffix-student.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.25)

**v0.3.24 tests verified token history in the independent Qwen4 drafter.** On one M2 Ultra, a 64-channel recurrent adapter reached 40.02 tokens/s on eight Python edits and 38.55 on six function-writing requests. The released student reached 40.45 and 38.83 respectively. All seven routes reproduced direct decoding on both passes. [Controlled study and reproduction](backends/mlx/benchmarks/qwen4-35b/recurrent-student.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.24)

**v0.3.23 locates a prediction gap in the independent Qwen4 feature drafter.** At 273 eligible positions where copying abstained, native MTP predicted 256 next tokens and the small student predicted 44. The student's existing output layer could express the correct token at 193 of the 213 MTP-only positions when given a supervised coordinate. Doubling the weight of copy abstentions during training left live performance at 40.32 tokens/s against 40.31 for the released student on eight M2 Ultra edits. The existing models remain available. [Matched-prefix audit, training and live results](backends/mlx/benchmarks/qwen4-35b/student-misses.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.23)

**v0.3.22 makes verified copying available in the Qwen4 MLX CLI.** The target can copy a token on its own or use the independent 1.5 MiB feature student when copying abstains. On eight new Python edits on one M2 Ultra, target-only single copy reached **42.53 tokens/s**, native MTP **43.91**, and direct decoding **40.01**. A stricter two-token policy reached 42.37. All ten measured routes returned identical tokens. Six of eight outputs met the raw-function requirement and passed their fixed behavioral examples. [Build, usage and measurements](backends/mlx/benchmarks/qwen4-35b/prefix-copy-cli.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.22)

**v0.3.21 tests how many tokens to copy on Qwen4 code edits.** On five historical Python edits, proposing two tokens reduced verification rounds from 225 to 169, but throughput fell from 53.54 to 52.04 tokens/s on one M2 Ultra. On six new edits the released single-token copy route led at **40.03 tokens/s**, against 39.49 for staged two-token copying, 39.05 for deferred copying and 36.25 for direct decoding. All eight routes returned the same 259 tokens per pass and passed the 14 behavioral examples. Single-token copying remains the preferred opt-in editing route on this host. [Results and reproduction](backends/mlx/benchmarks/qwen4-35b/prompt-spans.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.21)

**v0.3.20 measures verified copying on five historical Python edits.** On one M2 Ultra, target-only copy reached **53.30 tokens/s**, against 51.85 for native Qwen MTP, 51.63 for the copy-assisted independent student and 48.20 for direct decoding. All six routes produced identical tokens. Four edits matched the committed Python syntax trees. The fifth reproduced a target error. The measured advantage applies to these short, single-request edits. [Results and reproduction](backends/mlx/benchmarks/qwen4-35b/repository-edits.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.20)

**v0.3.19 adds verified prefix copying to the independent Qwen4 feature drafter.** On one M2 Ultra, the feature model improved from 25.94 to 31.73 tokens/s on nine retrieval tasks (+22.29%). Direct reached 32.49 and native MTP 34.08. On six new JSON edits, a target-only copy proposer reached **38.24 tokens/s**, against 35.23 direct and 37.70 native MTP. On six derived-answer tasks it reached 25.86 versus 26.46 direct. All six routes returned identical tokens on the twelve new workflows. The research release includes the trained eight-bit policy and engine patches. [Results and reproduction](backends/mlx/benchmarks/qwen4-35b/feature-prefix-copy.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.19)

**v0.3.18 measures where native Qwen4 spends time on retrieval requests.** On nine six-record tasks on one M2 Ultra, the released native MTP reached **33.88 tokens/s**, direct decoding 32.34, compatible Tendem 30.90 and public DFlash2 30.43. Native reproduced all 432 direct tokens per pass. On separate single-identifier tasks, the target took 80–88% of request time to produce the first token and initial draft setup took at most 1%. Shortening draft history offered no consistent speed benefit. The 560 MB v0.3.16 checkpoint remains opt-in. [Measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/native-prompt-history.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.18)

**v0.3.17 compares the released native Qwen4 MTP with four alternatives on 12 new graded requests.** On one M2 Ultra the 560 MB native checkpoint reached **24.09 tokens/s**, direct decoding 23.58, compatible Tendem 22.77 and public DFlash2 22.27. Native was 2.16% faster than direct (paired 95% interval +0.32% to +4.00%). All five routes produced identical tokens and solved 10 of 12 tasks per pass. The larger mixed-precision candidate reached 24.06 and offered no reproducible speed gain on a separate 18-task panel. The v0.3.16 checkpoint remains the opt-in MLX model. [Measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/mtp-mixed-experts.md) · [Calibration experiments](backends/mlx/benchmarks/qwen4-35b/affine4-expert-recovery.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.17)

**v0.3.16 publishes a 560 MB native Qwen4 MTP checkpoint for MLX.** It keeps all 512 expert channels and stores their weights at four bits. On twelve multilingual requests on one M2 Ultra it reached **47.00 tokens/s**, ahead of the 748 MB fitted 384-channel model at 45.97 (+2.23%, paired 95% interval +0.34% to +4.37%). Full-width affine8 reached 47.40 and direct decoding 48.51. The new model lowered peak process footprint by 0.32 GB versus fitted 384 and reproduced all 1,152 direct tokens per pass. On 18 workflow tasks it reached 41.34 tokens/s versus 39.80 direct (+3.87%), with identical outputs. [Checkpoint and CLI instructions](backends/mlx/benchmarks/qwen4-35b/original512-affine4-model-card.md) · [Measurements](backends/mlx/benchmarks/qwen4-35b/original512-affine4.md) · [First-rejection analysis](backends/mlx/benchmarks/qwen4-35b/compact-packed-width-ranks.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.16)

**v0.3.15 measures the cost of reading a native Qwen4 verification decision on M2 Ultra.** On 24 short requests, moving the token and score-margin reduction to the CPU gave 42.14 tokens/s versus 42.12 for the existing native route (+0.06%, paired 95% interval −0.28% to +0.40%). Each pass reproduced all 768 direct tokens and used the same 433 native verification rounds. The existing opt-in route remains the serving choice. [Measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/compact-host-target.md) · [Release and raw data](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.15)

**v0.3.14 tests native Qwen4 drafters on twelve new topics across twelve languages.** On one M2 Ultra, the full-width 512-channel MTP reached **46.96 tokens/s** against **44.93** for fitted 384 (+4.52%, paired 95% interval +3.00% to +6.09%). Direct reached 46.63 and the faster route changed between launches. All routes reproduced 1,152 tokens per pass. A separate 384-channel readout trained on deployed target decisions improved its fixed training margins but saved no verification rounds on 24 held-out requests. [Results and reproduction](backends/mlx/benchmarks/qwen4-35b/compact-diagonal-readout.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.14)

**v0.3.13 measures the full-width Qwen4 native MTP at the same expert precision as the fitted model.** On 24 multilingual requests on one M2 Ultra, restoring the original 512 channels cut verification rounds from 1,360 to 1,299 and raised throughput from 48.55 to 49.97 tokens/s (+2.93%, paired 95% interval +2.04% to +3.85%). Direct reached 51.27. On 18 workflow tasks the two widths measured 41.77 and 41.81 tokens/s with identical outputs. The 512-channel research export requires 214 MB more disk space and about 0.36 GB more peak process footprint. [Measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/original512-prepacked.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.13)

**v0.3.12 compares five Qwen4 decoding routes on 18 new, exactly graded workflow requests.** On one M2 Ultra the existing opt-in native model reached **41.68 tokens/s**, the v0.3.11 margin candidate 41.47, direct 39.59, compatible Tendem 36.67 and public DFlash2 35.64. All five routes returned identical tokens and passed the same 5 of 18 JSON tasks. The existing native schedule remains preferable on this panel, while direct was faster on the earlier longer multilingual panel. Archived calibration traces now receive the same timing, coverage and counter checks as live records. [Workflow results](backends/mlx/benchmarks/qwen4-35b/compact-workflow.md) · [Draft-token rank analysis](backends/mlx/benchmarks/qwen4-35b/compact-width-attribution.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.12)

**v0.3.11 tests when to verify a Qwen4 native MTP proposal one token at a time.** On 48 longer multilingual requests, choosing the verification order from the draft’s top-two score gap raised throughput from 48.12 to 48.65 tokens/s on one M2 Ultra (+1.10%). Direct decoding reached 51.35 tokens/s. All 4,374 output tokens matched direct. One of the four topics slowed down, and the 24-request short panel showed no clear speed difference. The new policy is available in the research runner. [Results and reproduction](backends/mlx/benchmarks/qwen4-35b/compact-margin-verify.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.11)

**v0.3.10 trims the last step of buffered Qwen4 native MTP decoding.** On one M2 Ultra, two-token requests took 213.16 ms on short inputs (previously 215.06 ms) and 474.31 ms on 499-token inputs (previously 479.07 ms). At a 32-token cap, the latency change was within measurement noise. Both versions reproduced the same 402 direct tokens and per-request verification counts on 51 cases. The opt-in command uses the v0.3.9 checkpoint. [Measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/compact-buffered-tail.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.10)

**v0.3.9 publishes the prepacked 384-channel Qwen4 native MTP for MLX.** Loading the 748 MB checkpoint reduced peak process memory from 24.69 GB to 23.10 GB on one M2 Ultra. The prepacked and startup-packed routes produced all 768 direct output tokens on each pass and matched every request’s proposal and acceptance counts. On 48 longer multilingual requests, the downloaded checkpoint reached 46.27 tokens/s and direct reached 50.68. The new `--try-prepacked-mtp` command is opt-in. [48-request validation](backends/mlx/benchmarks/qwen4-35b/compact-prepacked-holdout.md) [Weights and quick start](backends/mlx/benchmarks/qwen4-35b/compact-prepacked-model-card.md) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.9)

**v0.3.8 measures how much expert width matters for the native Qwen4 drafter.** On a separate set of 48 requests covering four topics in twelve languages, the 384-channel model reached 47.42 tokens/s against 45.60 at 256 channels (+3.99%, paired 95% interval +3.19% to +4.80%). It saved 125 verification rounds per pass and reproduced all 4,374 direct output tokens. Direct reached 48.85 tokens/s on the same M2 Ultra. The wider model added about 0.67 GB at process peak and remains a research option. [Measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/compact-width.md) · [Research release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.8)

**v0.3.7 measures why the native Qwen4 compact MTP misses multilingual tokens.** On 372 matched positions the full Qwen MTP with BF16 readout predicted 261 correctly, against 222 for the released half-width compact with affine4 readout. Full MTP recovered 54 of compact’s 150 misses and shared the other 96. A mixed-language refit improved multilingual throughput by 0.41% and slowed a separate confirmation panel by 1.72%. A switch to direct decoding after early rejections gained 1.09% on multilingual requests, with a paired interval crossing zero. Both studies retain the v0.3.6 inference settings. [Measurements and reproduction](backends/mlx/benchmarks/qwen4-35b/compact-native-followup.md) · [Research release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.7)

**v0.3.6 speeds up the opt-in Qwen4 compact MTP on M2 Ultra.** Batching the drafter's prompt projections raised throughput from 42.17 to 42.76 tokens/s on 88 requests (+1.40%, paired 95% interval +1.27% to +1.53%). Direct reached 41.84. On twelve new questions about repository code, compact reached 48.12, up from 46.72; direct reached 44.27. Every compact output matched direct in both passes. The existing checkpoint works with the updated inference command. The CUDA bundle passed local tensor and hash checks; GPU serving remains to be measured. [Results](backends/mlx/benchmarks/qwen4-35b/compact-pair.md#batched-draft-prompt-projections) · [Run on Apple Silicon](backends/mlx/benchmarks/qwen4-35b/compact-model-card.md) · [CUDA trial](backends/sglang/benchmarks/qwen4_35b/stable/README.md#preparing-the-independently-fitted-compact-mtp-for-cuda) · [Release and raw measurements](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.6)

**v0.3.5 publishes the fitted Qwen4 compact MTP checkpoint and an opt-in inference command with fallback.** The Qwen-derived native drafter delivered **49.67 tokens/s** against 48.84 direct, 43.22 public DFlash2 and 44.74 released AX affine8 on a separate 36-prompt M2 Ultra panel. All four emitted the same 3,890 tokens in both passes. The standard CLI loads the downloaded checkpoint alongside the target trunk. [Model card and quick start](backends/mlx/benchmarks/qwen4-35b/compact-model-card.md) · [Independent panel](backends/mlx/benchmarks/qwen4-35b/compact-pair.md#replication-on-the-projection-panel) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.5)

A subsequent M2 Ultra verifier-depth experiment retained the v0.3.5 setting of 36 staged proposal layers. On a fresh 88-request crossover it matched direct decoding in overall speed (41.88 vs 41.89 tokens/s, paired change −0.02%, 95% interval −0.61% to +0.61%). The multilingual subset favored direct by elapsed time. Compact MTP remains opt-in. A separate nine-request retrieval diagnostic produced identical short answers on all four routes. At roughly 1,900 input tokens, direct median latency was 1.67 seconds and compact MTP took 1.92 seconds. [Depth comparison and panel results](backends/mlx/benchmarks/qwen4-35b/compact-pair.md#proposal-depth-before-verification) · [Text context diagnostic](backends/mlx/benchmarks/qwen4-35b/compact-pair.md#text-context-diagnostic)

**v0.3.4 measures conditional verification for Qwen4-35B compact MTP on M2 Ultra.** Skipping the final proposal tile on rejection delivered 42.35 tokens/s on 88 requests, compared with 41.68 for eager verification and 42.03 for direct decoding. The change vs eager was +1.62% [+1.27, +1.98]. Both passes reproduced all 3,225 direct tokens. The route remains opt-in. [Verifier study](backends/mlx/benchmarks/qwen4-35b/compact-pair.md#conditional-final-verification-tile) · [Release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.4)

**v0.3.3 measures a Qwen4-35B compact MTP with Affine4 draft readout on M2 Ultra.** Across 88 short-input requests the selected route delivered **41.27 tokens/s** against 41.91 for direct, 37.00 for public DFlash2 and 38.21 for released AX affine8. The 3,225 output tokens matched direct in both passes. The release includes the calibration activations to reconstruct the fitted MTP and the per-request measurements. [Compact MTP study](backends/mlx/benchmarks/qwen4-35b/compact-pair.md) · [v0.3.3 release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.3)

**v0.3.2 publishes the 1.5 MiB independent Qwen4-35B feature drafter as an opt-in MLX research checkpoint.** AX fitted the student on 96 greedy requests against the pinned Qwen target, whose embeddings and output head it shares. It accepted 292/1,256 proposals on the two historical short panels. Direct decoding was faster on M2 Ultra. The archive includes trained BF16 weights, the loader metadata, a model card and a runnable example. [Model card](backends/mlx/benchmarks/qwen4-35b/feature-model-card.md) · [Distillation experiments](backends/mlx/benchmarks/qwen4-35b/feature-distill.md) · [Download](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.2/qwen4-35b-feature-drafter-bf16.tar.gz)

**v0.3.1 adds independent Qwen4-35B drafter training and two-token verification experiments.** On M2 Ultra, retaining the first token’s checkpoint while interleaving groups of 12 target layers sped up full Qwen MTP by **9.35% on 16 prompts and 6.28% on a separate 36**. Relative to direct decoding, the same runs were **1.79% faster and 1.91% slower**, respectively. Both panels together reproduced all 1,635 direct output tokens in each pass. The same verifier slowed AX’s independent 1.5 MiB drafter by 23.08% and 21.58% on those panels. It accepted 260 of 1,290 proposals. [Verification experiment](backends/mlx/benchmarks/qwen4-35b/native-pair.md) · [v0.3.1 release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.1)

Qwen4-35B Native Evolution is the primary research track. It keeps the public RadixArk DFlash2 backbone and tests AX changes to candidate selection, precision and output readout. On a second RTX PRO 6000, the smaller W4A16 drafter with FP8 candidate selection ran **3.55% faster** than public DFlash2 on the 36-prompt natural-stop holdout. This route is opt-in. The published BF16 27B checkpoint remains the recommended NVIDIA quick start. [Release notes](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.0) · [Qualification criteria](backends/mlx/benchmarks/qwen4-35b/evolution-protocol.md)

A follow-up CUDA test halved the FP8 nomination pool. It gained 0.73% on the 36-prompt natural-stop panel and changed one response in each repeat. The experimental route keeps 1,024 nominees by default. [Paired results](backends/sglang/benchmarks/qwen4_35b/stable/README.md#fp8-nomination-width-experiment) · [Optuna tuning plan](backends/sglang/benchmarks/qwen4_35b/stable/optuna-plan.md)

The half-width Qwen4 MTP with recoverable two-token verification reproduced all **3,225 greedy output tokens** in each pass over 88 M2 Ultra requests. With its shared BF16 vocabulary head, it delivered **40.18 tokens/s**, compared with **37.06** for public DFlash2 and **41.30** for direct decoding. Relative to direct, it gained 4.17% on 12 requests with a 128-token output cap and lost 13.30% on 12 multilingual requests capped at 32. [Matched verifier and draft precision study](backends/mlx/benchmarks/qwen4-35b/compact-pair.md)

On M2 Ultra, a compact student derived from Qwen4’s native MTP reduced the dedicated checkpoint by **46.9%** and reproduced direct decoding on 52 short requests in both passes. Its throughput matched full MTP within 0.02% on both panels. The student was 7.62% slower than direct on the 16-prompt panel. The 36-prompt direct baseline varied between launches. CUDA native MTP stream agreement remains under investigation. A separately trained 1.5 MiB feature drafter also matched all 52 direct outputs and ran 6.6–6.8% slower than direct on M2 Ultra. [Independent drafter results](backends/mlx/benchmarks/qwen4-35b/native-mtp.md)

A subsequent M2 Ultra study doubled the independent feature drafter's training set from 48 to 96 requests. Acceptance on 52 serving prompts rose from 20.16% to 23.25%. Across three paired panels the student still ran 6.27–7.01% slower than direct decoding. [Training and serving results](backends/mlx/benchmarks/qwen4-35b/feature-basis.md)

## Quick start

Serve the [published BF16 drafter](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2)
on Linux with Python 3.11 or 3.12, a CUDA 13 driver, and a
[supported NVIDIA GPU](https://github.com/defai-digital/ax-engine-sglang#supported-platforms).
The target and drafter use about 20.1 GB and 3.7 GB of weights respectively.
Allow additional GPU memory for caches and CUDA graphs.

Install the AX Engine for SGLang 0.6.4 wheel used in the published study.
This wheel installs SGLang 0.5.23 with the add-on.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install \
  https://github.com/defai-digital/ax-engine-sglang/releases/download/v0.6.4/ax_engine_sglang-0.6.4-py3-none-any.whl

ax-engine-sglang serve RadixArk/Qwen3.8-27B-NVFP4 \
  --host 127.0.0.1 --port 30000 \
  --speculative-algorithm FC1_DFLASH_TREE \
  --speculative-draft-model-path AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2 \
  --speculative-num-draft-tokens 16
```

Keep the explicit 16-token draft length. The checkpoint was trained with
that length and shares a config that declares eight. The
[measured launch](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2#the-measured-launch)
also pins the target revision, two request slots, context length, and
CUTLASS FP4 backend.

Once the server is ready, send a greedy request from a second terminal.

```bash
curl -fsS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "RadixArk/Qwen3.8-27B-NVFP4",
    "temperature": 0,
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false},
    "messages": [{"role": "user", "content": "Write a function that merges two sorted arrays."}]
  }'
```

| Other route | What to use |
| --- | --- |
| Experimental 4-bit Qwen3.8-27B drafter | The published NVFP4 checkpoint with its opt-in SGLang load hook. [Model card](https://huggingface.co/AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2-NVFP4#quick-start) |
| Qwen3.8-27B BF16 on Apple Silicon | Use the published BF16 file where AX Engine expects the public DFlash2 drafter. The recorded check used M2 Ultra. [MLX record](backends/mlx/benchmarks/results/ax-draft-scale/TENDEM-DFLASH2-MLX.md) |
| Qwen4-35B experiments | Use the matched target and reproduction recipes. The published 27B drafter pairs with 27B. [CUDA](backends/sglang/benchmarks/qwen4_35b/stable/README.md) · [MLX](backends/mlx/benchmarks/qwen4-35b/README.md) |

<a id="how-a-token-is-chosen"></a>

## Components and workflow

![AX Tendem develops a drafter offline. During inference, it proposes tokens, the target verifies them, and committed context feeds the next round.](docs/images/ax-tendem-components.svg)

The CUDA line retrains or adapts the public DFlash2 drafter. The MLX
research also explores an independently initialized shortlist head, a
separate resident drafter, and a smaller fitted copy of the target's MTP
block. The serving runtime loads the drafter alongside a compatible target.
[Drafter designs and execution requirements](docs/README.md#repository)

## Measured throughput

Speed compares Tendem with public DFlash2 on the same target, route, host
and prompts. The task-quality check compares against direct target
decoding on the same prompts. Prompt-resampling intervals are conditional
on the measured setup. [How to read a number](docs/README.md#how-to-read-a-number)

### Qwen3.8-27B published drafter

On the second holdout of 200 prompts, the published BF16 checkpoint
(`B16L42`) was **3.5%, 5.9%, and 3.8%** faster than public DFlash2 on
three RTX PRO 6000 hosts. These runs used one request at a time and a
256-token output budget. The first host's interval included zero. The
checkpoint passed 845 and 850 of 921 task problems on two hosts. Direct
decoding passed 845. [Per-host results, intervals and quality checks](docs/results.md#cuda-the-published-drafter)

![Published Qwen3.8-27B BF16 Tendem and control seeds, relative to public DFlash2 across RTX PRO 6000 studies.](docs/figures/qwen38-published-drafter.svg)

### Qwen4-35B on RTX PRO 6000

A second RTX PRO 6000 Blackwell tested the public drafter, an FP8 candidate readout on public draft weights, and a smaller W4A16 drafter with the FP8 readout. Each server handled one request at a time with a 1,024-token context limit and the same NVFP4 target.

| Experimental route | Frozen prompts | Stopping rule | Public DFlash2 (tok/s) | Tendem (tok/s) | Gain (95% prompt interval) |
| --- | ---: | --- | ---: | ---: | ---: |
| FP8 readout | 16 | Natural | 315.91 | 323.89 | +2.53% (+1.52% to +3.44%) |
| W4A16 + FP8 | 24 | Natural | 292.06 | 317.47 | +8.70% (+6.80% to +10.86%) |
| W4A16 + FP8 | 36 | Natural | 278.47 | 288.37 | +3.55% (+1.03% to +6.06%) |
| W4A16 + FP8 | 36 | Fixed 64 | 240.40 | 248.74 | +3.47% (−0.99% to +8.11%) |

On the 36 prompts, the combined route and direct decoding each passed 6/12 math tasks, compared with 7/12 for public DFlash2. All three passed 1/12 executable coding tasks. The combined route matched direct's complete token stream on 15/36 natural responses per launch. The 36-prompt speed gain falls below the 5% threshold for default routing. Longer contexts, concurrent serving and M5 deployment still need qualification. [Full results, direct controls and reproduction](backends/sglang/benchmarks/qwen4_35b/stable/README.md#combined-cuda-results-on-a-second-rtx-pro-6000)

The first host also measured the FP8 readout on public draft weights. Its 24- and 36-prompt natural-stop gains were +7.02% and +3.50%. [First-host timings and figure](docs/figures/qwen4-rtx-one-drafter.svg) · [Standalone study](backends/sglang/benchmarks/qwen4_35b/stable/README.md#one-drafter-per-server)

### Qwen4-35B on Apple M2 Ultra

The 8-bit affine readout measured 43.73 vs 42.56 tok/s on 24 prompts and
44.18 vs 42.58 tok/s on 36 prompts against public DFlash2. Both draft
lanes matched direct output token for token in the paired passes. This
study establishes no M5 throughput. [MLX method and results](backends/mlx/benchmarks/qwen4-35b/README.md)

For the experimental [4-bit 27B drafter](docs/results.md#cuda-a-4-bit-drafter),
[Tendem v2](docs/results.md#cuda-tendem-v2), and the
[native drafter](backends/sglang/results/rtx_pro_6000_tendem_native/README.md#200-prompt-speed-benchmark),
see the individual reports. [Results archive](docs/results.md) · [Releases](https://github.com/defai-digital/ax-tendem/releases)

## Prepare a workspace

```sh
git clone https://github.com/defai-digital/ax-tendem.git
cd ax-tendem
python3 tools/materialize.py mlx
python3 tools/materialize.py sglang
```

`materialize.py` writes `.build/mlx` or `.build/sglang` and refuses a directory that already exists. Pass `--output` for another destination, or `--upstream` for a local clone of the upstream repository. Install dependencies from the upstream instructions in the prepared workspace. For MLX, use the version recorded in `.build/mlx/mlx.version`.

The CUDA study scripts do not run inside that materialized tree. They import helpers from an AX Engine for SGLang 0.6.4 checkout at [`b7812df`](https://github.com/defai-digital/ax-engine-sglang/commit/b7812dffb083b867db443cbf3f4addc541ee9bbc), passed as `--source`. The `base` revision in `sources.json` is older than that checkout.

Edit the tracked files under `backends/`. To keep an existing workspace's build cache, copy a changed file to the same relative path there. `git -C .build/mlx diff HEAD -- <path>` shows what the overlay changed in a file that also exists upstream.

```sh
cd .build/mlx
cargo test --locked -p ax-engine-mlx --lib fitted_draft_quantization_preserves_width_and_the_target_tensor_map
cargo build --locked --release -p ax-engine-server
```

The workspace pins the Rust toolchain. The unit suite expects `RUST_TEST_THREADS=1`, `MLX_ENABLE_TF32=0` and `GATED_DELTA_CHUNK=8`, which `.cargo/config.toml` sets. `mlx-sys` links the MLX library from the wheel named by `mlx.version`.

[Install notes and where each result lives](docs/README.md)

## Layout

`backends/mlx` and `backends/sglang` are overlays on the upstream revisions in [backends/sources.json](backends/sources.json). Each entry has a `base` revision, which `tools/materialize.py` checks out, and a `source` revision, which records where the overlay files originated. `.build/` is a local workspace and is not committed. `research/` holds the MLX fitting scripts. Historical names keep the AX Draft spelling (`ax-draft.json`, `train_ax_draft.py`, `AX_DRAFT_EXPERIMENT_*`, `--ax-fitted-*`).

`compare_dflash2.py` is the MLX serving harness. `qualify_fitted_draft.py` runs paired repeats and records whether the host is M5 or later as `qualifying_hardware`. The scripts under `research/` compare self-fed proposals, quantization and teacher-state alignment. Run them from `research/`. Two small safetensors files in the repository are fixtures for the routing gates. Target and draft checkpoints are passed by path.

## Related projects

- [AX Quant](https://github.com/defai-digital/ax-quant) quantizes checkpoints and builds AXQ packs.
- [AX Engine](https://github.com/defai-digital/ax-engine) runs models on Apple Silicon with MLX.
- [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang) runs CUDA inference and speculative verification through SGLang.

## License

AX Tendem is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Releases before 2026-11-30, up to and including commit `b24a16f`, were published under the MIT License. Copies obtained under those terms keep them.

Files imported from AX Engine and AX Engine for SGLang keep Apache-2.0 and their own notices. The upstream revisions are in `backends/sources.json`. `docs/figures/chart_style.py` is adapted from AX Engine for SGLang under the same license. Code reused from MIT-licensed projects keeps its MIT notice, including the SpecForge lines quoted by `specforge-realized-anchors.patch`.

Target and draft checkpoints and their training datasets follow their publishers' terms. The Qwen3.8-27B public DFlash2 drafter is Apache-2.0. The pinned RadixArk Qwen4-35B-A3B-Dflash2 snapshot contains no license file or license declaration. The RadixArk-based 35B experiments distribute code and measurements. The compact MTP release distributes AX-modified Qwen MTP weights with the upstream Apache-2.0 license. The separate AX feature-drafter release distributes weights learned from direct Qwen target trajectories. A drafter fine-tuned from the RadixArk checkpoint is a modified copy of its weights. The licence grants no right to use the Tendem or AX Tendem names.
