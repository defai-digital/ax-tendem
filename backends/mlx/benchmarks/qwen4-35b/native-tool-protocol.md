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

## Follow-up on output length and leading prose

After the four-route serving comparison, use the frozen confirmation questions
to isolate two causes of incomplete calls. Compare the unmodified native
template with one system message, “Return only the required tool call blocks.
Do not add explanatory text.” Keep all questions for which both rendered
prompts fit 128 output tokens in the 512-token session. Run greedy direct
decoding up to 128 tokens and score both its first 64 tokens and full output.
Verify that the first 64 tokens of the unmodified template match the archived
direct stream. Report paired transitions in strict call agreement and in
agreement when leading narrative is allowed. Treat this as a diagnostic on
known questions. The drafter cannot change the verified target's answers.
