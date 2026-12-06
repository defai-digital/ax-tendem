# Qwen native tool serialization and an independent suffix drafter

## Registered experiment

Keep the v0.3.39 ToolACE split and pinned quantized Qwen4 target. Render the
first user turn with the target tokenizer's native tools template, thinking
disabled, using the declared function schemas with Python type aliases
normalized. Keep requests whose prompt plus 64 output tokens fits 512.
Report excluded counts for each split. Use greedy direct completions as
labels. Do not execute calls.

Fit the existing independent suffix student on training requests only.
Choose among the existing six support and purity settings on validation
using the existing tie breaks. Freeze the resulting table before scoring
the test or confirmation panel. On the previously examined confirmation
questions compare direct, the released 4207-row student, the new suffix
table and native MTP in a mirrored single-request M2 Ultra measurement.
Compare exact token IDs, elapsed throughput and paired confidence intervals.
Treat this panel as an engineering comparison, given the earlier template
diagnostic. A speed improvement over direct requires a positive interval.
Keep the current deployment defaults.

Score request-level agreement with the dataset reference separately from
speed and token identity. Require a complete ordered list of function calls
and matching named arguments. Report unparseable references separately.
