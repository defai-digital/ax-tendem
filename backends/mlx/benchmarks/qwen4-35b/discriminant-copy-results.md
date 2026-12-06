# Copy admission in trained Qwen4 drafters

The original suffix-copy mask admits several short matches. On the preceding 64-chat study the blended head was correct on 137 of 171 learned proposals, while suffix copies were correct on 115 of 554. We held the weights and margins fixed and selected copy masks on chat, mixed and code validation data. The blended and previous wide model selected mask 128, which requires a unanimous four-token match. Fisher selected mask 224. The released default mask is 234.

## End-to-end measurements on one M2 Ultra

| Route | 32 chat tok/s | 16 Python tok/s | 18 workflow tok/s | Peak process footprint, GiB |
| --- | ---: | ---: | ---: | ---: |
| Direct | 46.87 | 43.86 | 39.72 | 24.41–24.45 |
| Public DFlash2 | 39.12 | 39.84 | 35.52 | 25.54–25.58 |
| Compatible Tendem | 41.02 | 40.90 | 36.69 | 25.93–25.96 |
| Native Qwen affine4 MTP | 46.99 | 46.49 | 41.57 | 25.74–25.75 |
| Previous wide, mask 234 | 44.00 | 42.41 | 38.36 | 24.45–24.48 |
| Previous wide, mask 128 | 44.81 | 43.60 | 38.48 | 24.45–24.48 |
| Blended, mask 234 | 43.99 | 42.78 | 38.33 | 24.45–24.47 |
| Blended, mask 128 | 44.88 | 43.76 | 38.55 | 24.45–24.47 |
| Fisher, mask 234 | 44.24 | 42.54 | 38.32 | 24.45–24.49 |
| Fisher, mask 224 | 45.06 | 43.98 | 38.52 | 24.45–24.48 |

| Change in throughput, paired 95% interval | Chat | Python | Workflow |
| --- | ---: | ---: | ---: |
| Blended 128 vs 234 | +2.02% [+1.21%, +2.76%] | +2.31% [+1.15%, +3.40%] | +0.57% [-0.66%, +1.74%] |
| Fisher 224 vs 234 | +1.85% [+1.02%, +2.63%] | +3.39% [+1.91%, +4.94%] | +0.51% [-0.51%, +1.58%] |
| Previous wide 128 vs 234 | +1.86% [+1.12%, +2.63%] | +2.81% [+1.69%, +3.83%] | +0.30% [-0.64%, +1.33%] |
| Fisher vs calibrated previous wide | +0.54% [-0.27%, +1.30%] | +0.86% [-0.24%, +2.09%] | +0.11% [-0.50%, +0.71%] |
| Fisher vs direct | -3.88% [-4.61%, -3.15%] | +0.28% [-0.84%, +1.54%] | -3.03% [-3.66%, -2.45%] |
| Fisher vs Qwen MTP | -4.11% [-5.28%, -2.95%] | -5.40% [-6.82%, -3.72%] | -7.34% [-8.19%, -6.35%] |
| Fisher vs public DFlash2 | +15.19% [+13.79%, +16.56%] | +10.40% [+9.18%, +11.77%] | +8.45% [+7.18%, +9.49%] |
| Fisher vs compatible Tendem | +9.84% [+8.71%, +10.93%] | +7.53% [+6.34%, +8.83%] | +5.00% [+4.03%, +5.82%] |

Tightening the copy rule improved chat and Python throughput for all three heads. The workflow intervals include zero. With calibrated copy rules, Fisher beat public DFlash2 and compatible Tendem on all three panels. Its change against direct on Python was +0.28% with an interval from -0.84% to +1.54%. Direct remained faster on chat and workflow, and Qwen MTP led all three panels. These results support using strict admission for opt-in experiments. The current serving default stays in place.

## Why stricter copy admission changes throughput

The counters below cover a single pass on the 32 chat requests. The script checks that the reverse pass has identical counts. A successful pair saves one target round. Both successful and rejected proposals cost more verification time than a singleton.

| Blended model | Copies | Proposals | Accepted | Rejected | Verification rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mask 234 | 272 | 329 | 116 | 213 | 1388 |
| Mask 128 | 12 | 76 | 52 | 24 | 1452 |

With mask 128 the average target verification cost was 18.24 ms per singleton, 30.14 ms per accepted pair and 26.15 ms per rejected pair across both passes. These component times exclude the drafter and prefill.

The two repeats used mirrored route and request order. Each process loaded the target and ran a separate warm-up. Rates divide emitted tokens by measured request time including prefill. The paired interval resamples requests within each panel and domain. The 32 chat questions were previously used for the constant-offset control. The Python and workflow prompts also appeared in earlier transfer studies. None of these 66 requests fitted the copy mask. The measurement covers short greedy requests on one host.

All ten routes matched direct on all 66 prompts in both passes. Direct returned strictly correct JSON on 5/18 workflow prompts. The recorded per-request scores are in the release archive.

## Task outputs

All ten routes produced 11/16 complete Python functions in each pass. 6/16 passed all three upstream MBPP examples (22/48 examples). The grader matches the decoded syntax tree against a reviewed local function. It accepts a complete code block followed by an explanation. Truncated blocks receive zero. [Python grader](discriminant_quality.py)

To reproduce the Python grades, extract the release archive and supply the sanitized MBPP test Arrow file and the pinned target tokenizer.

```sh
python backends/mlx/benchmarks/qwen4-35b/discriminant_quality.py --live copy-admission/serving \
  --tokenizer "$TARGET/tokenizer.json" --source "$MBPP_TEST_ARROW" --output python-quality.json
```

[Calibration code, input archive and reproduction command](discriminant-student.md#run-or-reproduce) · [Raw timings, quality checks and portable replay](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.34)
