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
