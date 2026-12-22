//! Fast paths for the heavy operators: weights are re-arranged once at load
//! so every output is a dot product of contiguous rows, computed four input
//! rows at a time (each weight is read once per four rows), optionally int8.
use crate::{
    kernel,
    onnx::Node,
    ops::{conv_params, Attrs},
    tensor::*,
};
use std::{borrow::Cow, collections::HashMap, ops::Range, rc::Rc};

pub enum Q {
    F32(Cow<'static, [f32]>),
    I8 { w: Cow<'static, [i8]>, scale: Cow<'static, [f32]> },
}

/// `n` output rows of `k` weights each.
pub struct Packed {
    pub n: usize,
    pub k: usize,
    /// kernel taps for Conv / ConvTranspose (1 otherwise)
    pub taps: usize,
    pub q: Q,
    /// per output row
    pub bias: Option<Cow<'static, [f32]>>,
    /// per output channel (ConvTranspose)
    pub chan_bias: Option<Cow<'static, [f32]>>,
}

impl Packed {
    pub fn new(w: Vec<f32>, n: usize, k: usize, taps: usize, int8: bool) -> Packed {
        let q = if int8 {
            let mut data = vec![0i8; n * k];
            let mut scale = vec![0f32; n];
            for j in 0..n {
                let row = &w[j * k..][..k];
                let max = row.iter().fold(0f32, |m, v| m.max(v.abs()));
                let s = if max == 0.0 { 1.0 } else { max / 127.0 };
                scale[j] = s;
                for (o, &v) in data[j * k..][..k].iter_mut().zip(row) {
                    *o = (v / s).round().clamp(-127.0, 127.0) as i8;
                }
            }
            Q::I8 { w: Cow::Owned(data), scale: Cow::Owned(scale) }
        } else {
            Q::F32(Cow::Owned(w))
        };
        Packed { n, k, taps, q, bias: None, chan_bias: None }
    }

    /// Row `j` of the weights as f32 (embedding lookup).
    pub fn row(&self, j: usize) -> Vec<f32> {
        match &self.q {
            Q::F32(w) => w[j * self.k..][..self.k].to_vec(),
            Q::I8 { w, scale } => w[j * self.k..][..self.k].iter().map(|&v| v as f32 * scale[j]).collect(),
        }
    }

    /// out[m, n] = x[m, k] * W^T + bias
    pub fn apply(&self, x: &[f32], m: usize, out: &mut [f32], threads: usize) {
        let (n, k) = (self.n, self.k);
        let mut xq: Vec<i8> = Vec::new();
        let mut sx: Vec<f32> = Vec::new();
        if let Q::I8 { .. } = self.q {
            xq = vec![0i8; m * k];
            sx = (0..m).map(|i| kernel::quantize(&x[i * k..][..k], &mut xq[i * k..][..k])).collect();
        }
        let elem = if matches!(self.q, Q::F32(_)) { 4 } else { 1 };
        let tile = (96 * 1024 / (k * elem).max(1)).max(8); // weight rows that fit in cache
        crate::parallel(threads, out, n, |first, chunk| {
            let rows = chunk.len() / n;
            for j0 in (0..n).step_by(tile) {
                let js = j0..(j0 + tile).min(n);
                let mut r = 0;
                while r < rows {
                    let blk = (rows - r).min(4);
                    self.block(x, &xq, &sx, first + r, blk, js.clone(), &mut chunk[r * n..(r + blk) * n]);
                    r += blk;
                }
            }
        });
        debug_assert_eq!(m * n, out.len());
    }

    #[allow(clippy::too_many_arguments)]
    fn block(&self, x: &[f32], xq: &[i8], sx: &[f32], g: usize, blk: usize, js: Range<usize>, out: &mut [f32]) {
        let (n, k) = (self.n, self.k);
        let bias = |j: usize| self.bias.as_ref().map_or(0.0, |b| b[j]);
        match &self.q {
            Q::F32(w) => {
                if blk == 4 {
                    let xs = [&x[g * k..][..k], &x[(g + 1) * k..][..k], &x[(g + 2) * k..][..k], &x[(g + 3) * k..][..k]];
                    for j in js {
                        let s = kernel::dot4_f32(&w[j * k..][..k], xs);
                        let b = bias(j);
                        for i in 0..4 {
                            out[i * n + j] = s[i] + b;
                        }
                    }
                } else {
                    for i in 0..blk {
                        let xr = &x[(g + i) * k..][..k];
                        for j in js.clone() {
                            out[i * n + j] = kernel::dot_f32(&w[j * k..][..k], xr) + bias(j);
                        }
                    }
                }
            }
            Q::I8 { w, scale } => {
                if blk == 4 {
                    let xs = [&xq[g * k..][..k], &xq[(g + 1) * k..][..k], &xq[(g + 2) * k..][..k], &xq[(g + 3) * k..][..k]];
                    for j in js {
                        let s = kernel::dot4_i8(&w[j * k..][..k], xs);
                        let b = bias(j);
                        for i in 0..4 {
                            out[i * n + j] = s[i] as f32 * (sx[g + i] * scale[j]) + b;
                        }
                    }
                } else {
                    for i in 0..blk {
                        let xr = &xq[(g + i) * k..][..k];
                        for j in js.clone() {
                            let s = kernel::dot_i8(&w[j * k..][..k], xr);
                            out[i * n + j] = s as f32 * (sx[g + i] * scale[j]) + bias(j);
                        }
                    }
                }
            }
        }
    }
}

/// `w` is [K, N] (the MatMul weight layout).
pub fn pack_matrix(w: &Tensor, int8: bool) -> Option<Packed> {
    if w.shape.len() != 2 {
        return None;
    }
    let (k, n) = (w.shape[0], w.shape[1]);
    Some(Packed::new(strided(w.floats().ok()?, 0, &[n, k], &[1, n]), n, k, 1, int8))
}

/// `w` is [O, C, taps].
pub fn pack_conv(w: &Tensor, bias: Option<Vec<f32>>, int8: bool) -> Option<Packed> {
    if w.shape.len() != 3 {
        return None;
    }
    let (o, c, taps) = (w.shape[0], w.shape[1], w.shape[2]);
    let mut p = Packed::new(w.floats().ok()?.to_vec(), o, c * taps, taps, int8);
    p.bias = bias.map(Cow::Owned);
    Some(p)
}

/// `w` is [C, O, taps].
pub fn pack_conv_t(w: &Tensor, bias: Option<Vec<f32>>, int8: bool) -> Option<Packed> {
    if w.shape.len() != 3 {
        return None;
    }
    let (c, o, taps) = (w.shape[0], w.shape[1], w.shape[2]);
    let data = strided(w.floats().ok()?, 0, &[o, taps, c], &[taps, 1, o * taps]);
    let mut p = Packed::new(data, o * taps, c, taps, int8);
    p.chan_bias = bias.map(Cow::Owned);
    Some(p)
}

fn constant<'a>(node: &Node, init: &'a HashMap<String, Rc<Tensor>>, i: usize) -> Option<&'a Tensor> {
    node.ins.get(i).and_then(|n| init.get(n)).map(|t| &**t)
}

/// Packed weights for a node whose weight input is a constant, if it is one
/// of the supported operators.
pub fn pack_node(node: &Node, init: &HashMap<String, Rc<Tensor>>, int8: bool) -> Option<Packed> {
    if constant(node, init, 0).is_some() {
        return None;
    }
    let w = constant(node, init, 1)?;
    let has_bias_input = node.ins.get(2).map_or(false, |s| !s.is_empty());
    let bias = || -> Option<Option<Vec<f32>>> {
        if !has_bias_input {
            return Some(None);
        }
        Some(Some(constant(node, init, 2)?.floats().ok()?.to_vec()))
    };
    let p = match node.op.as_str() {
        "MatMul" => pack_matrix(w, int8)?,
        "Gemm" => {
            let (alpha, beta) = (node.attrs.float("alpha", 1.0), node.attrs.float("beta", 1.0));
            if node.attrs.int("transA", 0) != 0 || alpha != 1.0 || w.shape.len() != 2 {
                return None;
            }
            let (n, k, trans) = if node.attrs.int("transB", 0) != 0 {
                (w.shape[0], w.shape[1], false)
            } else {
                (w.shape[1], w.shape[0], true)
            };
            let data = if trans { strided(w.floats().ok()?, 0, &[n, k], &[1, n]) } else { w.floats().ok()?.to_vec() };
            let mut p = Packed::new(data, n, k, 1, int8);
            p.bias = bias()?.map(|b| Cow::Owned(b.iter().map(|v| v * beta).collect::<Vec<f32>>()));
            if p.bias.as_ref().map_or(false, |b| b.len() != n) {
                return None;
            }
            p
        }
        "Conv" if node.attrs.int("group", 1) == 1 => pack_conv(w, bias()?, int8)?,
        "ConvTranspose" if node.attrs.int("group", 1) == 1 => pack_conv_t(w, bias()?, int8)?,
        _ => return None,
    };
    if p.n * p.k < 1024 {
        return None;
    }
    Some(p)
}

pub fn run_packed(op: &str, a: &Attrs, p: &Packed, ins: &[Option<&Tensor>], threads: usize) -> Res<Vec<Tensor>> {
    let x = ins.first().copied().flatten().ok_or("missing input")?;
    let xs = x.floats()?;
    let t = match op {
        "MatMul" | "Gemm" => {
            if x.shape.last() != Some(&p.k) {
                return Err(format!("{op}: input {:?} does not match {} weights", x.shape, p.k));
            }
            let m = xs.len() / p.k;
            let mut out = vec![0f32; m * p.n];
            p.apply(xs, m, &mut out, threads);
            let mut shape = x.shape.clone();
            *shape.last_mut().unwrap() = p.n;
            Tensor::f(shape, out)
        }
        "Conv" => conv(a, p, x, threads)?,
        "ConvTranspose" => conv_t(a, p, x, threads)?,
        _ => return Err(format!("{op}: no packed kernel")),
    };
    Ok(vec![t])
}

fn conv(a: &Attrs, p: &Packed, x: &Tensor, threads: usize) -> Res<Tensor> {
    if x.shape.len() != 3 {
        return Err("Conv: only 1-D convolution is supported".to_string());
    }
    let xs = x.floats()?;
    let (nb, c, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let (p0, p1, s, d) = conv_params(a);
    let taps = p.taps;
    if c * taps != p.k {
        return Err("Conv: input channels do not match the weights".to_string());
    }
    let out_t = (t + p0 + p1 - d * (taps - 1) - 1) / s + 1;
    let mut out = vec![0f32; nb * p.n * out_t];
    let mut cols = vec![0f32; out_t * p.k];
    let mut res = vec![0f32; out_t * p.n];
    for n in 0..nb {
        let xn = &xs[n * c * t..][..c * t];
        for (to, row) in cols.chunks_exact_mut(p.k).enumerate() {
            for ci in 0..c {
                for k in 0..taps {
                    let pos = (to * s + k * d) as i64 - p0 as i64;
                    row[ci * taps + k] = if pos >= 0 && (pos as usize) < t { xn[ci * t + pos as usize] } else { 0.0 };
                }
            }
        }
        p.apply(&cols, out_t, &mut res, threads);
        let dst = &mut out[n * p.n * out_t..][..p.n * out_t];
        for to in 0..out_t {
            for o in 0..p.n {
                dst[o * out_t + to] = res[to * p.n + o];
            }
        }
    }
    Ok(Tensor::f(vec![nb, p.n, out_t], out))
}

fn conv_t(a: &Attrs, p: &Packed, x: &Tensor, threads: usize) -> Res<Tensor> {
    if x.shape.len() != 3 {
        return Err("ConvTranspose: only 1-D is supported".to_string());
    }
    let xs = x.floats()?;
    let (nb, c, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let (p0, p1, s, d) = conv_params(a);
    let extra = a.ints("output_padding").and_then(|v| v.first().copied()).unwrap_or(0) as usize;
    let taps = p.taps;
    let o = p.n / taps;
    if c != p.k {
        return Err("ConvTranspose: input channels do not match the weights".to_string());
    }
    let out_t = (t - 1) * s + d * (taps - 1) + extra + 1 - p0 - p1;
    let mut out = vec![0f32; nb * o * out_t];
    let mut rows = vec![0f32; t * c];
    let mut res = vec![0f32; t * p.n];
    for n in 0..nb {
        for ci in 0..c {
            for ti in 0..t {
                rows[ti * c + ci] = xs[(n * c + ci) * t + ti];
            }
        }
        p.apply(&rows, t, &mut res, threads);
        let dst = &mut out[n * o * out_t..][..o * out_t];
        if let Some(b) = &p.chan_bias {
            for oc in 0..o {
                dst[oc * out_t..(oc + 1) * out_t].fill(b[oc]);
            }
        }
        for ti in 0..t {
            for oc in 0..o {
                for k in 0..taps {
                    let pos = (ti * s + k * d) as i64 - p0 as i64;
                    if pos >= 0 && (pos as usize) < out_t {
                        dst[oc * out_t + pos as usize] += res[ti * p.n + oc * taps + k];
                    }
                }
            }
        }
    }
    Ok(Tensor::f(vec![nb, o, out_t], out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{self, Attr};

    fn data(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32 + seed) * 0.37).sin()).collect()
    }

    fn close(a: &[f32], b: &[f32], rel: f32) {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(1f32, |m, v| m.max(v.abs()));
        let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(diff <= rel * scale, "diff {diff} vs scale {scale}");
    }

    fn attrs(items: Vec<(&str, Attr)>) -> Attrs {
        Attrs(items.into_iter().map(|(n, a)| (n.to_string(), a)).collect())
    }

    #[test]
    fn matmul_matches_reference_f32_and_int8() {
        let x = Tensor::f(vec![2, 3, 24], data(144, 1.0));
        let w = Tensor::f(vec![24, 10], data(240, 5.0));
        let want = ops::run("MatMul", &attrs(vec![]), &[Some(&x), Some(&w)], 1).unwrap();
        for (int8, tol) in [(false, 1e-5), (true, 0.03)] {
            let p = pack_matrix(&w, int8).unwrap();
            let got = run_packed("MatMul", &attrs(vec![]), &p, &[Some(&x)], 1).unwrap();
            assert_eq!(got[0].shape, want[0].shape);
            close(got[0].floats().unwrap(), want[0].floats().unwrap(), tol);
        }
    }

    #[test]
    fn conv_matches_reference() {
        let x = Tensor::f(vec![1, 3, 11], data(33, 2.0));
        let w = Tensor::f(vec![5, 3, 3], data(45, 7.0));
        let b = Tensor::f(vec![5], data(5, 1.0));
        let at = attrs(vec![("pads", Attr::Is(vec![1, 1])), ("strides", Attr::Is(vec![2]))]);
        let want = ops::run("Conv", &at, &[Some(&x), Some(&w), Some(&b)], 1).unwrap();
        let p = pack_conv(&w, Some(b.floats().unwrap().to_vec()), false).unwrap();
        let got = run_packed("Conv", &at, &p, &[Some(&x)], 2).unwrap();
        assert_eq!(got[0].shape, want[0].shape);
        close(got[0].floats().unwrap(), want[0].floats().unwrap(), 1e-5);
    }

    #[test]
    fn conv_transpose_matches_reference() {
        let x = Tensor::f(vec![1, 4, 7], data(28, 3.0));
        let w = Tensor::f(vec![4, 3, 4], data(48, 9.0));
        let b = Tensor::f(vec![3], data(3, 4.0));
        let at = attrs(vec![("pads", Attr::Is(vec![1, 1])), ("strides", Attr::Is(vec![2]))]);
        let want = ops::run("ConvTranspose", &at, &[Some(&x), Some(&w), Some(&b)], 1).unwrap();
        let p = pack_conv_t(&w, Some(b.floats().unwrap().to_vec()), false).unwrap();
        let got = run_packed("ConvTranspose", &at, &p, &[Some(&x)], 1).unwrap();
        assert_eq!(got[0].shape, want[0].shape);
        close(got[0].floats().unwrap(), want[0].floats().unwrap(), 1e-5);
    }
}
