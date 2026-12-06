# Qwen4 discriminant capacity and verification on abstention

## Does the 128-coordinate readout discard useful token information?

Use the v0.3.33 feature inputs, 48,126 training transitions from chat and 7,356 from prior mixed and Python requests. Give the two sources equal total weight. Fit a supervised rank-512 Fisher basis on training examples only. Use its first 64, 128, 256 and 512 coordinates, refitting each readout at its own dimension. Keep the deployed shortlist and copy mask 224 fixed. Include the independently fitted v0.3.33 rank-128 Fisher head as a second control. Tune each margin on the original chat, mixed and code validation panels. [Training inputs and controls](discriminant-student.md)

The primary screen compares estimated request time averaged equally across the three validation panels after normalizing to the standalone control. Count correct predictions of newly covered tokens on the same eligible chat anchors. For head time, record both a constant 0.4 ms and a conservative estimate of 0.4 ms times rank divided by 128 per actual head call. Use the conservative estimate for selection. Advance at most one dimension when all of the following hold against both rank-128 controls.

- Its mean estimated time falls by at least 1%.
- Each panel's estimated time is at most 1% above the corresponding control.
- Its rate of correct added-row proposals per eligible added-row chat anchor loses at most two percentage points.

Measure each head on resident M2 Ultra validation features in randomized, mirrored order, synchronizing the result and reading the top two scores. Report that time separately from the selection estimate. A passing head needs fresh requests and an end-to-end benchmark before any serving decision.

## Can the target handle abstention faster?

When the independent head declines a proposal, the existing research route calls the singleton verifier with an unused candidate. Compare it with a route that advances the same verified anchor through the ordinary direct target step. Hold the blended model, margin 6, copy mask 128, pair-verification path and prefill fixed.

Use the same 32 chat requests and 16 Python requests as the copy-mask transfer study. Run direct, existing and modified executables, then reverse the route and request order. Compare throughput separately on each panel, using per-request paired intervals. Require exact direct outputs and identical per-request rounds, copies, proposals and acceptances. This experiment tests the cost of advancing a singleton after abstention. It uses previously measured prompts on one M2 Ultra.
