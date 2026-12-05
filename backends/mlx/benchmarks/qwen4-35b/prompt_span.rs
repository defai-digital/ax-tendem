//! Conditional verification of a known anchor and two prompt-sourced proposals.
use super::*;
use crate::qwen4_moe::greedy_id;

pub(crate) fn verify_three(
    weights: &Qwen4ExpWeights,
    state: &Qwen4ExpState,
    tokens: [u32; 3],
    terminals: &[u32],
) -> Result<(usize, Qwen4ExpOutput, u32), String> {
    let tile = NonZeroUsize::new(12).unwrap();
    let mut initial = state.clone();
    let mut make = |token: u32| {
        let hidden = prepare_text_hidden(weights, &[token], &initial, 0)?;
        let mut row = PreparedForward::new(
            weights,
            Cow::Owned(vec![token]),
            hidden,
            &initial,
            0,
            ProjectionBatchPolicy::Shared,
            ProjectionBatchPolicy::Shared,
            LogitRows::Last,
        )?;
        row.lazy_tile_boundary = true;
        initial.position = row.end;
        Ok::<_, String>(row)
    };
    let mut anchor = make(tokens[0])?;
    let mut first = make(tokens[1])?;
    let mut second = make(tokens[2])?;
    loop {
        let start = anchor.layers_completed;
        match anchor.advance(weights, 0, Some(tile))? {
            ForwardAdvance::Pending(next_anchor) => {
                let end = next_anchor.layers_completed;
                first.next.layers[start..end]
                    .clone_from_slice(&next_anchor.next.layers[start..end]);
                let ForwardAdvance::Pending(next_first) = first.advance(weights, 0, Some(tile))?
                else {
                    return Err("first proposal completed before anchor".into());
                };
                second.next.layers[start..end]
                    .clone_from_slice(&next_first.next.layers[start..end]);
                let ForwardAdvance::Pending(next_second) =
                    second.advance(weights, 0, Some(tile))?
                else {
                    return Err("second proposal completed before anchor".into());
                };
                anchor = next_anchor;
                first = next_first;
                second = next_second;
            }
            ForwardAdvance::Complete(anchor_out) => {
                let correction = greedy_id(anchor_out.logits.data_f32())?;
                if correction != tokens[1] || terminals.contains(&correction) {
                    return Ok((0, anchor_out, correction));
                }
                first.next.layers[start..].clone_from_slice(&anchor_out.state.layers[start..]);
                let ForwardAdvance::Complete(first_out) = first.advance(weights, 0, Some(tile))?
                else {
                    return Err("incomplete first proposal".into());
                };
                let correction = greedy_id(first_out.logits.data_f32())?;
                if correction != tokens[2] || terminals.contains(&correction) {
                    return Ok((1, first_out, correction));
                }
                second.next.layers[start..].clone_from_slice(&first_out.state.layers[start..]);
                let ForwardAdvance::Complete(second_out) =
                    second.advance(weights, 0, Some(tile))?
                else {
                    return Err("incomplete second proposal".into());
                };
                let bonus = greedy_id(second_out.logits.data_f32())?;
                return Ok((2, second_out, bonus));
            }
        }
    }
}
