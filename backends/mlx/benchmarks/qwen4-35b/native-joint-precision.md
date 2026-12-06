# Qwen4 native drafter and AX Quant precision

On the 32 longer ToolACE requests from v0.3.50, the independent schema-and-anchor drafter needed 1,321 verification rounds and native MTP needed 991 on the M2 Ultra. We scored both proposers on the same verified singleton prefixes. Following each policy's actual path reproduced output tokens, proposals, acceptances and rounds for each request in both of its recorded serving launches.

| Location of accepted child | MTP minus independent accepted children |
| --- | ---: |
| Outside the tool call | 227 |
| Parameter value | 70 |
| Function header | 26 |
| Call framing | 5 |
| Parameter header | 2 |
| Total | 330 |

The region is determined from the already emitted prefix. Changing the proposal can skip a later prefix. Replaying MTP proposals only outside calls reduced independent rounds from 1,321 to 1,101. Replacing only abstentions reduced them to 1,083. Both numbers omit the cost of running MTP. These two interventions overlap. The released serving measurements and task scores are in the [original comparison](native-request-pointer.md).

## CUDA precision replay

One RTX PRO 6000 Blackwell Server Edition running PyTorch 2.8.0+cu129 packed two frozen rank-128 independent students with AX Quant's CUDA NVFP4 encoder. Both seeds saw the same 1,887 labeled, nonterminal next-token positions captured from the MLX MXFP4 target. We decoded the packed matrices and applied the original FP32 encoder and BF16 readout arithmetic on CUDA to measure the effect of weight rounding. The existing confidence margin stayed fixed.

| Matrix precision | Matrix bytes | Correct gated proposals, seed 7351 | Correct gated proposals, seed 7352 |
| --- | ---: | ---: | ---: |
| Original | 2,125,568 | 477 | 501 |
| NVFP4 encoder only | 1,371,908 | 472 | 489 |
| NVFP4 readout only | 1,351,484 | 465 | 495 |
| NVFP4 on both | 597,824 | 470 | 481 |

The two packed matrices require 71.87% fewer bytes including their block scales. Total model footprint also includes the shortlist, bias and runtime workspace. These measurements exclude CUDA target generation, autoregressive proposal scheduling and packed GEMM latency. The learned students and the schema-and-anchor serving route are different proposers. [CUDA precision script](../../../sglang/benchmarks/qwen4_35b/axquant_native_precision.py)

## Reproduction

Use the v0.3.50 serving archive, its pinned ToolACE source and suffix checkpoint, the v0.3.50 frozen holdout plan and the original affine4 native MTP bundle. Build the scoring binary with the MTP scores and tool-anchor patches documented for the existing benchmark. Capture all singleton prefixes with `native_mtp_tool_gaps.py capture --help` and reconstruct each serving path with `native_mtp_tool_gaps.py analyze --help`. The captured score trace SHA-256 is `d371b388e01ba5a1900f54f37454fb5b57d021b4b0881d714fc647c3b1ac3d9a`.

For the CUDA replay, place the published `unseen-capture`, `rank-7351` and `rank-7352` directories under a common root. Install Torch, NumPy, safetensors and AX Quant with the CUDA NVFP4 codec. Run `python axquant_native_precision.py ROOT` from the SGLang Qwen4 benchmark directory. The replay checks the feature hash, both deployment manifests and their component weights.

## Whole-target precision crossover on M2 Ultra

Eight of the same tool requests ran in mirrored launch order with a 64-token cap, batch one, from the same engine build. Each process received a separate four-token warmup. Throughput is total emitted tokens divided by total request time, including prefill and excluding model load. Every measured speculative output matched its own direct control in both launches. Between packs, zero of eight complete direct outputs matched. Both targets passed one of eight strict tool requests and two of eight when grading extracted calls. Five requests per target reached the cap.

| AX Quant target | Direct | Public DFlash2 | AX schema and anchors | Affine4 native MTP |
| --- | ---: | ---: | ---: | ---: |
| MXFP4 | 32.97 | 28.77 | 34.02 | 34.03 |
| MXFP8 | 26.84 | 23.87 | Unavailable | Unavailable |

The MXFP8 pack requires the canonical verifier. The two native routes measured here request the legacy two-row verifier. The benchmark keeps this runtime admission rule. Public-to-direct throughput was 0.873 on MXFP4 and 0.889 on MXFP8. Their ratio was 1.019 even though absolute public throughput decreased on MXFP8. These whole packs also differ in protected precision floors. The eight development requests cannot isolate an expert layer or establish a CUDA gain. [Per-route counters, raw digests, task grades and paired intervals](native-axquant-cross-results.json)

To reproduce, apply the MXFP8 pack's published `axquant_mxfp8_runtime.patch` and the [public-route patch](native-axquant-cross.patch) to the v0.3.50 tool-anchor engine, then rebuild `qwen4_expert_precision` with `qwen4-context-probe`. Run [the crossover](native_axquant_cross.py) with both target directories, the pinned public drafter, the affine4 MTP bundle, suffix table, original ToolACE source file and v0.3.50 archive's `native-pointer-serving/live` directory.
