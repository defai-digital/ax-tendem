//! Affine projection of the independent student's coordinates into token scores.
use super::file_hash;
use crate::qwen4_moe::greedy_id;
use mlx_sys::{MlxArray, MlxDtype, add, astype, matmul, transpose, try_eval};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::Path;

const VOCAB: usize = 248320;
const LAST_ID: u32 = 248076;
const TARGET_INDEX: &str = "015a6456b0b0b5bbc7ec9ede9f9e3b4134931dd5b4dd7121174de62a7e09306d";
const TARGET_HEAD: &str = "a96513da886db131a3d2b89d5bf7f047c92aa2e2cb3c6795ba40b2d6f356f821";
const PARENT: &str = "9f12228d6b4e5139e60afe5f54421267225117ce9a3b66f6b273d4b1b54cbbb8";

#[derive(Deserialize)]
struct Manifest {
    schema: String,
    parent: String,
    basis: String,
    target_index: String,
    target_head: String,
    weights: String,
    rows: usize,
    ids: Option<String>,
}

pub(super) struct FoldedReadout {
    rows_t: MlxArray,
    bias: MlxArray,
    ids: Option<Vec<u32>>,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    serde_json::from_slice(&bytes).map_err(|e| e.to_string())
}

fn check_ids(ids: &[u32], rows: usize) -> Result<(), String> {
    if ids.len() != rows
        || ids.is_empty()
        || ids.last().is_some_and(|&i| i > LAST_ID)
        || ids.windows(2).any(|w| w[0] >= w[1])
    {
        return Err("invalid folded token IDs".into());
    }
    Ok(())
}

fn shortlist_id(values: &[f32], ids: &[u32]) -> Result<u32, String> {
    if values.is_empty() || values.len() != ids.len() || !values.iter().all(|v| v.is_finite()) {
        return Err("invalid shortlist scores".into());
    }
    let mut best = 0;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    Ok(ids[best])
}

fn confident_id(values: &[f32], ids: &[u32], threshold: f32) -> Result<Option<u32>, String> {
    if !threshold.is_finite() || threshold < 0.0 || values.len() < 2 || values.len() != ids.len() {
        return Err("invalid confidence threshold or shortlist size".into());
    }
    let mut best_index = 0;
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err("nonfinite folded score".into());
        }
        if v > best {
            second = best;
            best = v;
            best_index = i;
        } else if v > second {
            second = v;
        }
    }
    Ok((best - second >= threshold).then_some(ids[best_index]))
}

impl FoldedReadout {
    pub(super) fn open(
        root: &Path,
        bundle: &Path,
        decoder: &MlxArray,
        offset: &MlxArray,
    ) -> Result<Self, String> {
        let meta: Manifest = read_json(&bundle.join("readout.json"))?;
        let file = bundle.join("readout.safetensors");
        if meta.schema != "ax-tendem.qwen4-folded-readout.v1"
            || meta.parent != PARENT
            || meta.target_index != TARGET_INDEX
            || meta.target_head != TARGET_HEAD
            || !(1..=VOCAB).contains(&meta.rows)
            || meta.weights != file_hash(&file)?
        {
            return Err("unexpected folded weights or target".into());
        }
        // The student loader authenticates the index. Bind its concrete output shard as well.
        let index: serde_json::Value = read_json(&root.join("model.safetensors.index.json"))?;
        let head = index["weight_map"]["language_model.lm_head.weight"]
            .as_str()
            .ok_or("missing target head")?;
        if file_hash(&root.join(head))? != TARGET_HEAD {
            return Err("folded target head mismatch".into());
        }
        try_eval(&[decoder, offset]).map_err(|e| e.to_string())?;
        let mut basis = Sha256::new();
        for array in [decoder, offset] {
            for v in array.data_f32() {
                basis.update(v.to_le_bytes());
            }
        }
        if meta.basis != format!("{:x}", basis.finalize()) {
            return Err("folded student basis mismatch".into());
        }
        let ids = match meta.ids {
            Some(hash) => {
                let map = bundle.join("ids.json");
                if hash != file_hash(&map)? {
                    return Err("folded token map mismatch".into());
                }
                let ids: Vec<u32> = read_json(&map)?;
                check_ids(&ids, meta.rows)?;
                Some(ids)
            }
            None if meta.rows == VOCAB => None,
            None => return Err("missing folded token map".into()),
        };
        let mut arrays = mlx_sys::load_safetensors(&file, None)?;
        let rows = arrays.remove("rows").ok_or("missing folded rows")?;
        let bias = arrays.remove("bias").ok_or("missing folded bias")?;
        let n = meta.rows as i32;
        if !arrays.is_empty()
            || rows.dtype() != MlxDtype::Bfloat16
            || rows.shape() != [n, 128]
            || bias.dtype() != MlxDtype::Float32
            || bias.shape() != [n]
        {
            return Err("invalid folded tensors".into());
        }
        Ok(Self {
            rows_t: transpose(&rows, &[1, 0], None),
            bias,
            ids,
        })
    }

    fn scores(&self, coordinates: &MlxArray) -> MlxArray {
        let z = astype(coordinates, MlxDtype::Bfloat16, None);
        let dot = astype(&matmul(&z, &self.rows_t, None), MlxDtype::Float32, None);
        add(&dot, &self.bias, None)
    }

    pub(super) fn nominate_with_margin(
        &self,
        coordinates: &MlxArray,
        threshold: f32,
    ) -> Result<Option<u32>, String> {
        let ids = self
            .ids
            .as_ref()
            .ok_or("confidence route requires a shortlist")?;
        let scores = self.scores(coordinates);
        try_eval(&[&scores]).map_err(|e| e.to_string())?;
        confident_id(scores.data_f32(), ids, threshold)
    }

    pub(super) fn nominate(&self, coordinates: &MlxArray) -> Result<u32, String> {
        let scores = self.scores(coordinates);
        try_eval(&[&scores]).map_err(|e| e.to_string())?;
        let values = scores.data_f32();
        match &self.ids {
            Some(ids) => shortlist_id(values, ids),
            None => greedy_id(values),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confidence_uses_first_tie_and_inclusive_threshold() {
        let ids = [3, 7, LAST_ID];
        assert_eq!(confident_id(&[3., 3., 0.], &ids, 0.), Ok(Some(3)));
        assert_eq!(confident_id(&[3., 3., 0.], &ids, 1.5), Ok(None));
        assert_eq!(
            confident_id(&[-2., -3., -0.5], &ids, 1.5),
            Ok(Some(LAST_ID))
        );
        assert!(confident_id(&[1., f32::NAN, 2.], &ids, 1.5).is_err());
        assert!(confident_id(&[1.], &[2], 1.5).is_err());
    }

    #[test]
    fn rejects_malformed_maps_and_scores() {
        assert!(check_ids(&[2, 2], 2).is_err());
        assert!(check_ids(&[4, 1], 2).is_err());
        assert!(check_ids(&[LAST_ID + 1], 1).is_err());
        assert!(check_ids(&[1], 2).is_err());
        assert!(shortlist_id(&[f32::NAN], &[1]).is_err());
        assert!(shortlist_id(&[], &[]).is_err());
        assert_eq!(shortlist_id(&[1., 3., 3.], &[12, 35, 44]), Ok(35));
    }
}
