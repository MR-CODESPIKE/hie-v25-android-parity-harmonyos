//! Minimal tensors for the ONNX runner: f32, i64 and bool, row-major.
use std::borrow::Cow;

pub type Res<T> = Result<T, String>;

#[derive(Clone)]
pub enum Data {
    F(Cow<'static, [f32]>),
    I(Vec<i64>),
    B(Vec<u8>),
}

#[derive(Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    pub fn f(shape: Vec<usize>, v: Vec<f32>) -> Tensor {
        Tensor { shape, data: Data::F(Cow::Owned(v)) }
    }
    pub fn i(shape: Vec<usize>, v: Vec<i64>) -> Tensor {
        Tensor { shape, data: Data::I(v) }
    }
    pub fn b(shape: Vec<usize>, v: Vec<u8>) -> Tensor {
        Tensor { shape, data: Data::B(v) }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn floats(&self) -> Res<&[f32]> {
        match &self.data {
            Data::F(v) => Ok(&v[..]),
            _ => Err("expected a float tensor".to_string()),
        }
    }
    pub fn ints(&self) -> Res<&[i64]> {
        match &self.data {
            Data::I(v) => Ok(&v[..]),
            _ => Err("expected an int64 tensor".to_string()),
        }
    }
    pub fn bools(&self) -> Res<&[u8]> {
        match &self.data {
            Data::B(v) => Ok(&v[..]),
            _ => Err("expected a bool tensor".to_string()),
        }
    }
    pub fn reshaped(&self, shape: Vec<usize>) -> Res<Tensor> {
        if shape.iter().product::<usize>() != self.len() {
            return Err(format!("cannot reshape {:?} to {:?}", self.shape, shape));
        }
        Ok(Tensor { shape, data: self.data.clone() })
    }
}

pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut st = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        st[i] = st[i + 1] * shape[i + 1];
    }
    st
}

pub fn bshape(a: &[usize], b: &[usize]) -> Res<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![1; n];
    for (i, o) in out.iter_mut().enumerate() {
        let x = if i + a.len() >= n { a[i + a.len() - n] } else { 1 };
        let y = if i + b.len() >= n { b[i + b.len() - n] } else { 1 };
        *o = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(format!("cannot broadcast {a:?} and {b:?}"));
        };
    }
    Ok(out)
}

/// Strides to read `src` as if broadcast to `out` (0 on broadcast dims).
pub fn bstrides(src: &[usize], out: &[usize]) -> Vec<usize> {
    let mut st = vec![0; out.len()];
    let mut acc = 1;
    for i in (0..src.len()).rev() {
        st[out.len() - src.len() + i] = if src[i] == 1 { 0 } else { acc };
        acc *= src[i];
    }
    st
}

/// Reads `v` with arbitrary strides: out[idx] = v[base + sum(idx[d] * st[d])].
pub fn strided<T: Copy>(v: &[T], base: usize, shape: &[usize], st: &[usize]) -> Vec<T> {
    let n: usize = shape.iter().product();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let r = shape.len();
    if r == 0 {
        out.push(v[base]);
        return out;
    }
    let (inner, istr) = (shape[r - 1], st[r - 1]);
    let mut idx = vec![0usize; r - 1];
    let mut off = base;
    loop {
        if istr == 1 {
            out.extend_from_slice(&v[off..off + inner]);
        } else {
            for j in 0..inner {
                out.push(v[off + j * istr]);
            }
        }
        let mut d = r - 1;
        loop {
            if d == 0 {
                return out;
            }
            d -= 1;
            idx[d] += 1;
            off += st[d];
            if idx[d] < shape[d] {
                break;
            }
            off -= st[d] * shape[d];
            idx[d] = 0;
        }
    }
}

/// Element-wise op with NumPy broadcasting.
pub fn zip<T: Copy, U: Copy, R>(
    a: &[T],
    ash: &[usize],
    b: &[U],
    bsh: &[usize],
    f: impl Fn(T, U) -> R,
) -> Res<(Vec<R>, Vec<usize>)> {
    let shape = bshape(ash, bsh)?;
    let trim = |s: &[usize]| s.iter().skip_while(|&&d| d == 1).count();
    // b repeats along the leading dims of a (bias-style): index i % b.len()
    if ash == &shape[..] && !b.is_empty() && ash.ends_with(&bsh[bsh.len() - trim(bsh)..]) {
        return Ok((a.iter().enumerate().map(|(i, &x)| f(x, b[i % b.len()])).collect(), shape));
    }
    if bsh == &shape[..] && !a.is_empty() && bsh.ends_with(&ash[ash.len() - trim(ash)..]) {
        return Ok((b.iter().enumerate().map(|(i, &y)| f(a[i % a.len()], y)).collect(), shape));
    }
    let n: usize = shape.iter().product();
    let (sa, sb) = (bstrides(ash, &shape), bstrides(bsh, &shape));
    let mut out = Vec::with_capacity(n);
    let mut idx = vec![0usize; shape.len()];
    let (mut ia, mut ib) = (0usize, 0usize);
    for _ in 0..n {
        out.push(f(a[ia], b[ib]));
        for d in (0..shape.len()).rev() {
            idx[d] += 1;
            ia += sa[d];
            ib += sb[d];
            if idx[d] < shape[d] {
                break;
            }
            ia -= sa[d] * shape[d];
            ib -= sb[d] * shape[d];
            idx[d] = 0;
        }
    }
    Ok((out, shape))
}

fn take<'a>(d: &'a [u8], p: &mut usize, n: usize) -> Res<&'a [u8]> {
    let end = p.checked_add(n).ok_or("bad file")?;
    let s = d.get(*p..end).ok_or("file is truncated")?;
    *p = end;
    Ok(s)
}

fn take_u32(d: &[u8], p: &mut usize) -> Res<usize> {
    let b = take(d, p, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
}

/// Reads a tensor file: u32 count, then per tensor: u32 name length, name,
/// u32 dtype (0 = f32, 1 = i64), u32 rank, u32 dims, little-endian data.
pub fn read_bin(d: &[u8]) -> Res<Vec<(String, Tensor)>> {
    let mut p = 0;
    let count = take_u32(d, &mut p)?;
    let mut out = Vec::new();
    for _ in 0..count {
        let len = take_u32(d, &mut p)?;
        let name = String::from_utf8(take(d, &mut p, len)?.to_vec()).map_err(|_| "bad name")?;
        let dtype = take_u32(d, &mut p)?;
        let rank = take_u32(d, &mut p)?;
        let mut shape = Vec::new();
        for _ in 0..rank {
            shape.push(take_u32(d, &mut p)?);
        }
        let n: usize = shape.iter().product();
        let t = match dtype {
            0 => {
                let b = take(d, &mut p, n * 4)?;
                let v = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                Tensor::f(shape, v.collect())
            }
            1 => {
                let b = take(d, &mut p, n * 8)?;
                let v = b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()));
                Tensor::i(shape, v.collect())
            }
            _ => return Err(format!("unknown dtype {dtype} for {name}")),
        };
        out.push((name, t));
    }
    Ok(out)
}
