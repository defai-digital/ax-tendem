# Two-token prompt spans for Qwen4 on MLX

On five historical Python edits, proposing two adjacent prompt tokens reduced verification rounds from 225 to 169. Measured throughput fell from 53.54 to 52.04 output tokens/s. Both policies returned the same 395 tokens as direct decoding. We implemented a second schedule to test the cost of doing work on the second proposal before the first one has passed verification.

## Development crossover

| Route | Five historical Python edits | Six JSON edits | Six derived answers |
| --- | ---: | ---: | ---: |
| Direct | 48.75 | 35.37 | 27.12 |
| Released target-only copy, full history | 53.75 | 38.06 | 26.14 |
| Prompt-only copy, one token | 53.54 | 38.16 | 26.40 |
| Native Qwen MTP, 560 MB | 52.43 | 37.60 | 28.15 |
| Prompt-only copy, two staged tokens | 52.04 | 37.50 | 25.29 |

All values are output tokens/s on one M2 Ultra. Against the prompt-only one-token control, staged two-token verification measured −2.79% on the Python edits (paired 95% interval −4.26% to −1.18%), −1.73% on the JSON edits and −4.18% on the derived answers. On the Python edits, 108 two-token attempts accepted both proposals, 10 accepted just the first and 23 rejected the first. Another 28 rounds used singleton target verification. On the derived answers, just 4 of 22 two-token attempts accepted both.

A second crossover compared the independent feature student with its released copy policy to the same student with two-token prompt proposals. Throughput on Python edits went from 51.79 to 50.84, JSON edits from 37.32 to 36.81, and derived answers from 23.80 to 22.87. Both source selection and span length differ between these feature policies. Peak process footprint across the three measured routes was 24.01–24.07 GiB. The independently timed target-only route reproduced 52.01 on Python edits.

On the five Python edits, total verifier wall time rose from 6.25 s per pass for 225 rounds to 6.46 s for 169 rounds. That is 27.76 versus 38.24 ms per round. Proposal lookup took less than one millisecond per pass in both routes. Longer verification dominated the observed difference. The initial target prefill and other request work are included separately in the throughput figures.

## Six fresh code edits

Six independently written single-function Python edits and their 14 input/output examples were fixed before generation. Two requests used Traditional Chinese instructions. The target chose its own stopping point for all six. Each of eight routes produced exactly the same 259 output tokens in both passes. [Prompts and behavioral fixtures](prompt-span-edits.json)

| Route | Output tokens/s |
| --- | ---: |
| Direct | 36.25 |
| Public DFlash2 | 35.00 |
| Compatible Tendem | 35.53 |
| Native Qwen MTP | 39.26 |
| Released target-only copy | **40.03** |
| Target-only copy, two staged proposals | 39.49 |
| Target-only copy, second proposal deferred | 39.05 |
| Independent feature student with two-token spans | 38.60 |

Both two-token target-only schedules accepted 143 of 174 proposals in 116 rounds. Deferring the third row changed throughput by −1.11% relative to staging it (paired 95% interval −2.56% to +0.37%). The staged route measured −1.35% relative to released copying (−3.41% to +0.06%). The released rule led both passes. Direct varied from 35.16 to 37.41 tokens/s across passes, so the intervals over prompts do not capture all timing uncertainty. The experiment supports keeping single-token copying on this host.

The strict reference AST matched four functions. The other two outputs passed their behavioral fixtures after review. One initialized an empty list before returning it for an invalid page size. The other lowercased the supplied extension as well as the filename, which broadens case-insensitive matching beyond the reference when the supplied extension is uppercase. All fourteen prespecified examples passed across all eight routes. This check establishes behavior on the listed inputs. A separate standalone smoke test removed Qwen MTP weights and reproduced the first twelve direct tokens on all six requests with both the independent feature route and deferred target-only route. [Launches, state audits and behavioral results](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.21/qwen4-35b-prompt-span-measurements.tar.gz)

## What a verification round does

The proposer matches the current committed suffix of up to four tokens against the original prompt. Table 234 from v0.3.19 admits a match. The one-token control copies its successor. The two-token variant proposes that successor and its following token when both exist in the prompt and the output budget allows them. It reserves room for the next target decision. The target-only route advances a singleton on abstention. The feature route instead consults the released 1.5 MiB independent student. Proposals include every nominated slot, including the second slot when the first is rejected.

The staged verifier starts three singleton rows and advances them in twelve-layer tiles. Each proposal reads the preceding row's state at its own layers, including Gated DeltaNet state, convolution and attention caches, and PLE histories. It keeps a separate checkpoint for each row. Target logits after the anchor decide whether to accept the first proposal. Logits after the first accepted proposal decide whether to accept the second. The engine resumes from the last accepted checkpoint. A terminal correction stops the request. MLX evaluates the logits and state arrays before these forwards return. [Verifier implementation](prompt_span.rs)

The deferred schedule uses the established conditional two-row verifier for the anchor and first proposal. If it accepts the first, its bonus logits already supply the target decision on the second. The verifier advances the third row only when the second proposal agrees. Both schedules therefore test exactly the same nominees and can be compared at matched acceptance counts.

## Correctness and measurement

The forced-branch audit used two prefixes from each of 17 tasks. At each of 34 prefixes it forced rejection of the first proposal, acceptance of just the first, and acceptance of both. At all three boundaries, the staged verifier matched singleton tokens, full logits, continued logits, cache layout, position and token history. It matched 3,094 tensor-array pairs per branch. The deferred schedule repeated the same audit. The boundary panel tested 136 direct requests at short output limits and around natural stopping. Both schedules matched direct IDs and replayed proposal counts. On three development requests the target selected EOS immediately after accepting both proposals. Generation stopped without emitting EOS. The two terminal IDs also have regression tests.

Each route warmed a fresh process before measuring one request at a time on one M2 Ultra. Request time includes prefill, nomination and target work. Each second pass reverses both the route order and the shuffled prompt order. The throughput ratio uses total tokens divided by total request time. Confidence intervals resample paired prompts within panel and domain. Local CPU compilation and CLI reviews overlapped part of the development crossover. These short greedy requests cover a limited part of the editing workload. Qualification on M5, CUDA, concurrent requests and longer contexts remains open. [Per-launch metrics](prompt-span-results.json)

## Reproduce

Start with the engine checkout, target-only copy patch, comparator binary and model packs from the [single-token copy study](feature-prefix-copy.md#reproduce). Set `CODE` to the `live` directory in the [v0.3.20 archive](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.20/qwen4-35b-repository-edit-measurements.tar.gz) and `WORKFLOWS` to the `workflows` directory in the [v0.3.19 archive](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.19/qwen4-35b-prefix-copy-measurements.tar.gz). Use fresh output directories.

```sh
cp "$BENCH/prompt_span.rs" "$ENGINE/crates/ax-engine-mlx/src/model/qwen4_exp/prompt_span.rs"
git -C "$ENGINE" apply "$BENCH/prompt-span-verifier.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
cp "$BINS/qwen4_expert_precision" "$WORK/span-target"
python "$BENCH/prompt_spans.py" --engine "$WORK/span-target" --target "$TARGET" --four "$FOUR" \
  --repository "$CODE" --workflows "$WORKFLOWS" --output "$WORK/span-study"

git -C "$ENGINE" apply "$BENCH/feature-prompt-span.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
cp "$BINS/qwen4_expert_precision" "$WORK/span-feature"
python "$BENCH/feature_prompt_spans.py" --engine "$WORK/span-feature" --target "$TARGET" \
  --parent "$PARENT" --repository "$CODE" --workflows "$WORKFLOWS" --output "$WORK/span-student"

git -C "$ENGINE" apply "$BENCH/deferred-prompt-span.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
python "$BENCH/prompt_span_confirmation.py" --engine "$BINS/qwen4_expert_precision" \
  --compatible-engine "$COMPAT_CONTEXT_ENGINE" --target "$TARGET" --four "$FOUR" --parent "$PARENT" \
  --public "$PUBLIC" --tendem "$TENDEM" --span-audit "$WORK/span-study/audit.json" --output "$WORK/span-confirmation"
```

For the separate behavioral check, run `python "$BENCH/span_edit_behavior.py" --directory "$WORK/span-confirmation" --tokenizer "$TARGET/tokenizer.json" --output "$WORK/behavior.json"`. This checks each output against the reference AST and two reviewed alternate ASTs before executing the corresponding local implementation on the fixed input/output examples.
