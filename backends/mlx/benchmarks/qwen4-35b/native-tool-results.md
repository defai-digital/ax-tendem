# Independent Qwen4 drafter for native tool-call prompts

The 51,051-byte suffix table learns successors from the quantized Qwen4-35B
target's own completions. It uses no DFlash2 weights. A request-local copy
gets the first opportunity to propose one token. When it abstains, the
drafter uses the longest learned suffix of up to five tokens. The target
verifies each proposal and owns the emitted stream.

## M2 Ultra serving

| Route | Output tokens/s | Suffix change relative to route (paired 95% interval) |
| --- | ---: | --- |
| Direct decoding | 42.44 | +2.78% (+1.38% to +4.06%) |
| v0.3.39 expanded readout | 42.55 | +2.51% (+1.37% to +3.47%) |
| Independent suffix table | 43.62 | Reference |
| Qwen native MTP | 44.72 | -2.44% (-3.32% to -1.56%) |

All 256 measured request outputs matched direct token for token. Both suffix
passes also matched the independent replay for all 32 requests in rounds,
proposals, accepted tokens and copies. The buffered inference CLI reproduced
the archived output and verifier counters on a request with both a learned
hit and a rejected learned proposal.

Rates include prompt processing and decoding on one request at a time,
with a 512-token session and up to 64 generated tokens. Each route processed
the same 32 questions twice. The second pass reversed route and request order.
Intervals resample paired prompts 10,000 times. The confirmation tool names
were disjoint from training and validation. These questions had already
been used in a template diagnostic. This experiment measures one host and
one workload on a shared development machine. Short CPU scoring and test
processes ran during parts of the measurement. Public DFlash2 and compatible Tendem were previously compared
on the bracket-form prompts. Their rates on that format do not establish
their relative speed on these native prompts.

## What the drafter learned

All 96 training, 32 validation, 32 test and 32 confirmation questions fit
the context budget after rendering the tool schemas through the native
template. Validation selected a minimum of two supporting requests and 75%
agreement. The resulting 620-entry table reproduced byte for byte on retraining.
The learned table proposed a correct successor on 160 of 171 test and 152 of
161 confirmation opportunities where request-local copying abstained and the
table fired. On confirmation, offline replay predicted 1,185 verifier rounds
with the table and 1,331 with request-local copying alone.

## Tool-call quality

On the same 32 questions the original bracket-form prompts yielded two
complete responses matching the reference functions and arguments. With
the native template, seven complete responses matched. A secondary measure
allowing a narrative before the first native tool block raised this to 11.
Of the remaining 21, three had a different call or argument and 18 could
not be fully parsed. All 18 reached the 64-token output cap. Nineteen
native responses reached that cap in total. These counts compare prompt
formats for the same target and record agreement with one dataset answer.
No tools were executed.

The scorer checks call order, argument names and values, and the declared
parameter types and required fields. It rejects duplicates and trailing
content. Argument order is immaterial. Strings retain case and spaces, and
a native value can have one pair of framing line feeds as emitted by the
pinned template. The scorer supports the ToolACE subset used here. All 32
references parsed. The separate [v0.3.39 literal-text metric](toolcall-results.md) remains available.

## Reproduce or deploy

Download and unpack the measurement archive. It contains the table, all
four direct captures, the original plans and direct reference, raw timings,
replay counters and structural scores. The v0.3.39 release supplies the
expanded neural comparison bundle. Use the pinned target, prepacked
affine4 Qwen MTP, and research and buffered binaries described in the
[parent study](contrastive-results.md).

To retrain only the independent table, choose a new output directory.
To run inference, pass a Qwen request JSON containing token_ids and
max_new_tokens to the buffered CLI.

```sh
B=backends/mlx/benchmarks/qwen4-35b
python "$B/suffix_student.py" train --train-receipt native-tool/train.json \
  --validation-receipt native-tool/validation.json --output reproduced
cmp reproduced/suffix.json native-tool/suffix.json
"$BIN" "$TARGET" --try-suffix-copy native-tool/suffix.json < request.json
```

To regenerate the native requests and measurements, set TOOLACE to the pinned
Team-ACE data.json and EXPANDED to the unpacked v0.3.39 expanded bundle.
The output directory must be new.

```sh
python "$B/native_tool_panel.py" --engine "$RUNTIME" --target "$TARGET" \
  --source "$TOOLACE" --plan native-tool/toolace-plan.json \
  --confirmation native-tool/original-plan.json --expanded "$EXPANDED" \
  --four "$MTP4" --output native-rerun
python "$B/toolcall_structure.py" --source "$TOOLACE" --target "$TARGET" \
  --confirmation native-tool/original-plan.json --receipt native-rerun/confirmation.json \
  --original native-tool/original-direct.json --output native-rerun/quality.json
```

The [release archive](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.40/qwen4-35b-native-tool-suffix.tar.gz) contains 157,700 bytes. Its SHA-256 is `4a875d99df80723e4ba6ea52d7df51f7bd714341c3b575a07a1db1d90b8af1ce`.
