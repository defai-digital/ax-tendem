# Native tool-call replication at 128 tokens

Freeze the v0.3.40 suffix table. Draw a fifth panel from the pinned ToolACE
source using seed 94103 and the same first-turn, topic and reference-shape
filters. Exclude all normalized tool names and case-folded user turns from
the four published splits. Select the first 32 mutually disjoint cases that
fit the native Qwen tool template plus 128 tokens in a 512-token session.
Use the original user message and no additional system instruction. Do
not select on generated text or grader outcome.

Compare direct, public DFlash2, the independent suffix student, compatible
Tendem and native Qwen MTP in that order and then reversed. Use the same
pinned quantized target, greedy decoding, single request and warmup protocol.
Report prompt-paired 95% intervals, tokens/s including prefill, output
identity and complete-call scores with and without a narrative preamble.
Compare actual suffix counts with an independent replay. Keep differing
output streams visible for every arm. Measure on M2 Ultra without concurrent
training or other target benchmarks.

Separately screen a change to the independent student's candidate policy.
Use identical training data, validation-only selection and the earlier
v0.3.40 test and confirmation receipts for replication. Consider explicit
precedence for learned suffixes when a request-local copy proposes a
different token. Require fewer verifier rounds and no increase in rejected
proposals on both earlier panels before spending serving time or promoting.
Keep the fifth panel out of training, selection and threshold changes.

Validation selects the minimum suffix width from 1 through 5, including the
unchanged policy as a sixth option. Minimize verifier rounds, then rejections,
then prefer the larger threshold. Width 1 won on validation. It also passed
the earlier test and confirmation replay gate. Implement it as a separately
identified table format. Compare the two policies with the same newly built
executable on the frozen fifth panel in a mirrored two-arm run. Compare
their exact output streams and per-request counters with direct replay.
Treat a speed gain as demonstrated only if its paired interval excludes zero.

## Candidate coverage diagnostic

On the frozen direct outputs, count eligible nonterminal positions with the
next token in the local-copy proposal, the learned proposal, both or neither.
Replay a reference-only oracle that can choose a correct member of that pair
at every reached position and abstains otherwise. Two accepted positions
cannot overlap in a one-token speculative schedule. Taking the earliest
available success therefore maximizes nonoverlapping successes. This
establishes a verifier-round lower bound for this candidate set and cap
policy. It does not estimate wall-clock speed or serve as a deployable route.
