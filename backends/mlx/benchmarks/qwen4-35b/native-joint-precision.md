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
