//! Host-side scoring for the Qwen4 live readout experiment on Apple Silicon.
use super::{FeatureStudent, file_hash};
use crate::model::embed_tokens;
use mlx_sys::{MlxArray, MlxDtype, astype, contiguous, slice, try_eval};
use std::{collections::HashMap, path::Path};

const WIDTH: usize = 2048;
const RANK: usize = 128;
const CACHE_HASH: &str = "09d10d268244753650d3969d361980c1d554ce52a836d45ac7ed22d35754df01";

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemv(
        layout: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        incx: i32,
        beta: f32,
        y: *mut f32,
        incy: i32,
    );
}

fn multiply(a: &[f32], cols: usize, x: &[f32], y: &mut [f32], transpose: bool) {
    let rows = a.len() / cols;
    assert_eq!(a.len(), rows * cols);
    assert_eq!(
        (x.len(), y.len()),
        if transpose {
            (rows, cols)
        } else {
            (cols, rows)
        }
    );
    // Row-major, contiguous buffers. The checks above cover all BLAS reads and writes.
    unsafe {
        cblas_sgemv(
            101,
            if transpose { 112 } else { 111 },
            rows as i32,
            cols as i32,
            1.,
            a.as_ptr(),
            cols as i32,
            x.as_ptr(),
            1,
            0.,
            y.as_mut_ptr(),
            1,
        );
    }
}

fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

fn normalize(x: &mut [f32]) {
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / WIDTH as f32 + 1e-6).sqrt();
    for v in x {
        *v /= rms;
    }
}

fn floats(a: &MlxArray) -> Result<Vec<f32>, String> {
    let v = contiguous(&astype(a, MlxDtype::Float32, None), None);
    try_eval(&[&v]).map_err(|e| e.to_string())?;
    Ok(v.data_f32().to_vec())
}

struct PackedEmbeddings {
    weight: MlxArray,
    scales: MlxArray,
    values: [f32; 256],
    factors: [f32; 256],
}

impl PackedEmbeddings {
    fn open(model: &FeatureStudent) -> Result<Self, String> {
        let e = &model.target.token_embedding;
        let scales = e.scales.as_ref().ok_or("missing embedding scales")?;
        if e.mode != "mxfp8"
            || e.group_size != 32
            || e.bits != 8
            || e.biases.is_some()
            || e.weight.dtype() != MlxDtype::Uint32
            || scales.dtype() != MlxDtype::Uint8
            || e.weight.shape() != [248320, 512]
            || scales.shape() != [248320, 64]
        {
            return Err("expected the Qwen4 MXFP8 embedding layout".into());
        }
        let weight = contiguous(&e.weight, None);
        let scales = contiguous(scales, None);
        try_eval(&[&weight, &scales]).map_err(|e| e.to_string())?;
        let values = std::array::from_fn(|i| {
            let magnitude = i & 127;
            let exponent = (magnitude >> 3) as i32;
            let mantissa = (magnitude & 7) as f32;
            let value = if magnitude == 127 {
                f32::NAN
            } else if exponent == 0 {
                mantissa / 512.0
            } else {
                (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
            };
            if i < 128 { value } else { -value }
        });
        let factors = std::array::from_fn(|i| {
            if i == 255 {
                f32::NAN
            } else {
                2f32.powi(i as i32 - 127)
            }
        });
        Ok(Self {
            weight,
            scales,
            values,
            factors,
        })
    }

    fn decode(&self, anchor: u32, out: &mut [f32]) -> Result<(), String> {
        let row = anchor as usize;
        if row >= 248320 || out.len() != WIDTH {
            return Err("invalid MXFP8 row".into());
        }
        let words = &self.weight.data_u32()[row * 512..(row + 1) * 512];
        let ptr = self.scales.data_raw();
        if ptr.is_null() || self.scales.nbytes() != 248320 * 64 {
            return Err("invalid scale buffer".into());
        }
        // open() evaluated the contiguous U8 scale matrix. row is in bounds and self owns it.
        let scales = unsafe { std::slice::from_raw_parts(ptr.add(row * 64), 64) };
        for ((group, words), &scale) in out
            .chunks_exact_mut(32)
            .zip(words.chunks_exact(8))
            .zip(scales)
        {
            let factor = self.factors[scale as usize];
            for (values, word) in group.chunks_exact_mut(4).zip(words) {
                for (dst, code) in values.iter_mut().zip(word.to_le_bytes()) {
                    *dst = self.values[code as usize] * factor;
                }
            }
        }
        Ok(())
    }
}

pub(super) struct HostReadout {
    encoder: Vec<f32>,
    rows: Vec<f32>,
    bias: Vec<f32>,
    ids: Vec<u32>,
    embeddings: HashMap<u32, Vec<f32>>,
    packed: Option<PackedEmbeddings>,
}

impl HostReadout {
    pub(super) fn load(
        model: &FeatureStudent,
        anchors: &Path,
        packed: bool,
    ) -> Result<Self, String> {
        if file_hash(anchors)? != CACHE_HASH {
            return Err("unexpected training cache".into());
        }
        let keys: Vec<u32> =
            serde_json::from_slice(&std::fs::read(anchors).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let folded = model.folded.as_ref().ok_or("missing folded model")?;
        let (rows, bias, ids) = folded.host_weights()?;
        let encoder = floats(&model.encoder)?;
        let table = floats(&embed_tokens(&keys, &model.target.token_embedding, WIDTH))?;
        if table.len() != keys.len() * WIDTH
            || rows.len() != ids.len() * RANK
            || bias.len() != ids.len()
            || encoder.len() != 2 * WIDTH * RANK
        {
            return Err("unexpected host readout dimensions".into());
        }
        let embeddings = keys
            .into_iter()
            .zip(table.chunks_exact(WIDTH))
            .map(|(k, row)| {
                let mut v = row.to_vec();
                normalize(&mut v);
                (k, v)
            })
            .collect();
        Ok(Self {
            encoder,
            rows,
            bias,
            ids,
            embeddings,
            packed: if packed {
                Some(PackedEmbeddings::open(model)?)
            } else {
                None
            },
        })
    }

    pub(super) fn cached(&self, anchor: u32) -> bool {
        self.embeddings.contains_key(&anchor)
    }

    pub(super) fn nominate(
        &self,
        model: &FeatureStudent,
        hidden: &MlxArray,
        anchor: u32,
        margin: f32,
    ) -> Result<Option<u32>, String> {
        let shape = hidden.shape();
        if shape.len() != 3 || shape[0] != 1 || shape[1] < 1 || shape[2] != WIDTH as i32 {
            return Err("unexpected hidden shape".into());
        }
        let last = contiguous(
            &slice(
                hidden,
                &[0, shape[1] - 1, 0],
                &[1, shape[1], WIDTH as i32],
                &[1, 1, 1],
                None,
            ),
            None,
        );
        try_eval(&[&last]).map_err(|e| e.to_string())?;
        let mut x = [0f32; 2 * WIDTH];
        match last.dtype() {
            MlxDtype::Float32 => x[..WIDTH].copy_from_slice(last.data_f32()),
            MlxDtype::Bfloat16 => {
                let ptr = last.data_raw().cast::<u16>();
                if ptr.is_null() || last.nbytes() != WIDTH * 2 || !ptr.is_aligned() {
                    return Err("invalid contiguous BF16 hidden row".into());
                }
                // The eval'd dense MLX row stays alive for the entire borrow.
                for (dst, &v) in x[..WIDTH]
                    .iter_mut()
                    .zip(unsafe { std::slice::from_raw_parts(ptr, WIDTH) })
                {
                    *dst = f32::from_bits((v as u32) << 16);
                }
            }
            _ => return Err("expected float or BF16 hidden".into()),
        }
        normalize(&mut x[..WIDTH]);
        if let Some(row) = self.embeddings.get(&anchor) {
            x[WIDTH..].copy_from_slice(row);
        } else if let Some(packed) = &self.packed {
            packed.decode(anchor, &mut x[WIDTH..])?;
            normalize(&mut x[WIDTH..]);
        } else {
            let row = floats(&embed_tokens(
                &[anchor],
                &model.target.token_embedding,
                WIDTH,
            ))?;
            x[WIDTH..].copy_from_slice(&row);
            normalize(&mut x[WIDTH..]);
        }
        let mut z = [0f32; RANK];
        multiply(&self.encoder, RANK, &x, &mut z, true);
        for v in &mut z {
            *v = bf16(*v);
        }
        let mut scores = vec![0f32; self.ids.len()];
        multiply(&self.rows, RANK, &z, &mut scores, false);
        let (mut first, mut second, mut best) = (f32::NEG_INFINITY, f32::NEG_INFINITY, 0);
        for (i, (dot, bias)) in scores.into_iter().zip(&self.bias).enumerate() {
            let v = bf16(dot) + bias;
            if !v.is_finite() {
                return Err("nonfinite host readout score".into());
            }
            if v > first {
                second = first;
                first = v;
                best = i;
            } else if v > second {
                second = v;
            }
        }
        Ok((first - second >= margin).then_some(self.ids[best]))
    }
}
