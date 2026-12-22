//! The ONNX operators used by the Hausa TTS networks (f32, 1-D convolutions).
use crate::tensor::*;

pub enum Attr {
    F(f32),
    I(i64),
    S(String),
    T(Tensor),
    Fs(Vec<f32>),
    Is(Vec<i64>),
}

pub struct Attrs(pub Vec<(String, Attr)>);

impl Attrs {
    fn get(&self, name: &str) -> Option<&Attr> {
        self.0.iter().find(|(n, _)| n == name).map(|(_, a)| a)
    }
    pub fn int(&self, name: &str, default: i64) -> i64 {
        match self.get(name) {
            Some(Attr::I(v)) => *v,
            _ => default,
        }
    }
    pub fn float(&self, name: &str, default: f32) -> f32 {
        match self.get(name) {
            Some(Attr::F(v)) => *v,
            _ => default,
        }
    }
    pub fn ints(&self, name: &str) -> Option<&[i64]> {
        match self.get(name) {
            Some(Attr::Is(v)) => Some(&v[..]),
            _ => None,
        }
    }
}

type In<'a, 'b> = &'b [Option<&'a Tensor>];

fn req<'a>(op: &str, ins: In<'a, '_>, i: usize) -> Res<&'a Tensor> {
    ins.get(i).copied().flatten().ok_or_else(|| format!("{op}: missing input {i}"))
}

fn opt<'a>(ins: In<'a, '_>, i: usize) -> Option<&'a Tensor> {
    ins.get(i).copied().flatten()
}

fn axis_of(axis: i64, rank: usize) -> usize {
    (if axis < 0 { axis + rank as i64 } else { axis }) as usize
}

pub fn run(op: &str, a: &Attrs, ins: In, n_out: usize) -> Res<Vec<Tensor>> {
    macro_rules! r {
        ($i:expr) => {
            req(op, ins, $i)?
        };
    }
    let out = match op {
        "Relu" => unary(r!(0), |v| v.max(0.0))?,
        "Sigmoid" => unary(r!(0), |v| 1.0 / (1.0 + (-v).exp()))?,
        "Tanh" => unary(r!(0), f32::tanh)?,
        "Exp" => unary(r!(0), f32::exp)?,
        "Sin" => unary(r!(0), f32::sin)?,
        "Cos" => unary(r!(0), f32::cos)?,
        "Erf" => unary(r!(0), erf)?,
        "Softplus" => unary(r!(0), |v| if v > 20.0 { v } else { v.exp().ln_1p() })?,
        "Clip" => {
            let bound = |t: Option<&Tensor>, name: &str, d: f32| -> Res<f32> {
                match t {
                    Some(t) => Ok(t.floats()?[0]),
                    None => Ok(a.float(name, d)),
                }
            };
            let (lo, hi) = (bound(opt(ins, 1), "min", f32::MIN)?, bound(opt(ins, 2), "max", f32::MAX)?);
            unary(r!(0), |v| v.max(lo).min(hi))?
        }
        "Add" => arith(r!(0), r!(1), |x, y| x + y, |x, y| x + y)?,
        "Sub" => arith(r!(0), r!(1), |x, y| x - y, |x, y| x - y)?,
        "Mul" => arith(r!(0), r!(1), |x, y| x * y, |x, y| x * y)?,
        "Div" => arith(r!(0), r!(1), |x, y| x / y, |x, y| x / y)?,
        "Greater" => compare(r!(0), r!(1), |x, y| x > y, |x, y| x > y)?,
        "Equal" => compare(r!(0), r!(1), |x, y| x == y, |x, y| x == y)?,
        "Where" => where_op(r!(0), r!(1), r!(2))?,
        "Shape" => {
            let d = r!(0);
            let rank = d.shape.len();
            let start = axis_of(a.int("start", 0), rank).min(rank);
            let end = axis_of(a.int("end", rank as i64), rank).min(rank);
            let dims: Vec<i64> = d.shape[start..end.max(start)].iter().map(|&x| x as i64).collect();
            Tensor::i(vec![dims.len()], dims)
        }
        "Reshape" => reshape(r!(0), r!(1))?,
        "Unsqueeze" => unsqueeze(r!(0), &axes_of(a, ins)?.ok_or("Unsqueeze: no axes")?)?,
        "Squeeze" => squeeze(r!(0), axes_of(a, ins)?)?,
        "Transpose" => transpose(r!(0), a)?,
        "Slice" => slice(r!(0), r!(1), r!(2), opt(ins, 3), opt(ins, 4))?,
        "Gather" => gather(r!(0), r!(1), a.int("axis", 0))?,
        "Concat" => concat(ins, a.int("axis", 0))?,
        "Expand" => {
            let shape: Vec<usize> = r!(1).ints()?.iter().map(|&x| x as usize).collect();
            expand(r!(0), &shape)?
        }
        "Split" => return split(r!(0), a, opt(ins, 1), n_out),
        "Softmax" => softmax(r!(0), a.int("axis", -1))?,
        "LayerNormalization" => {
            layer_norm(r!(0), r!(1), opt(ins, 2), a.int("axis", -1), a.float("epsilon", 1e-5))?
        }
        "InstanceNormalization" => instance_norm(r!(0), r!(1), r!(2), a.float("epsilon", 1e-5))?,
        "Gemm" => gemm(a, r!(0), r!(1), opt(ins, 2))?,
        "MatMul" => matmul(r!(0), r!(1))?,
        "Conv" => conv(a, r!(0), r!(1), opt(ins, 2))?,
        "ConvTranspose" => conv_transpose(a, r!(0), r!(1), opt(ins, 2))?,
        _ => return Err(format!("unsupported op {op}")),
    };
    Ok(vec![out])
}

pub fn erf(x: f32) -> f32 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    (1.0 - p * (-z * z).exp()).copysign(x)
}

fn unary(t: &Tensor, f: impl Fn(f32) -> f32) -> Res<Tensor> {
    Ok(Tensor::f(t.shape.clone(), t.floats()?.iter().map(|&v| f(v)).collect()))
}

fn arith(a: &Tensor, b: &Tensor, ff: fn(f32, f32) -> f32, fi: fn(i64, i64) -> i64) -> Res<Tensor> {
    if let (Ok(x), Ok(y)) = (a.floats(), b.floats()) {
        let (v, s) = zip(x, &a.shape, y, &b.shape, ff)?;
        return Ok(Tensor::f(s, v));
    }
    if let (Ok(x), Ok(y)) = (a.ints(), b.ints()) {
        let (v, s) = zip(x, &a.shape, y, &b.shape, fi)?;
        return Ok(Tensor::i(s, v));
    }
    Err("arithmetic needs two float or two int64 inputs".to_string())
}

fn compare(a: &Tensor, b: &Tensor, ff: fn(f32, f32) -> bool, fi: fn(i64, i64) -> bool) -> Res<Tensor> {
    if let (Ok(x), Ok(y)) = (a.floats(), b.floats()) {
        let (v, s) = zip(x, &a.shape, y, &b.shape, |p, q| ff(p, q) as u8)?;
        return Ok(Tensor::b(s, v));
    }
    if let (Ok(x), Ok(y)) = (a.ints(), b.ints()) {
        let (v, s) = zip(x, &a.shape, y, &b.shape, |p, q| fi(p, q) as u8)?;
        return Ok(Tensor::b(s, v));
    }
    Err("comparison needs two float or two int64 inputs".to_string())
}

fn layout(t: &Tensor, base: usize, shape: &[usize], st: &[usize]) -> Res<Tensor> {
    Ok(match &t.data {
        Data::F(v) => Tensor::f(shape.to_vec(), strided(&v[..], base, shape, st)),
        Data::I(v) => Tensor::i(shape.to_vec(), strided(&v[..], base, shape, st)),
        Data::B(v) => Tensor::b(shape.to_vec(), strided(&v[..], base, shape, st)),
    })
}

fn expand(t: &Tensor, shape: &[usize]) -> Res<Tensor> {
    let target = bshape(&t.shape, shape)?;
    layout(t, 0, &target, &bstrides(&t.shape, &target))
}

fn where_op(c: &Tensor, x: &Tensor, y: &Tensor) -> Res<Tensor> {
    let shape = bshape(&bshape(&c.shape, &x.shape)?, &y.shape)?;
    let (cb, xb, yb) = (expand(c, &shape)?, expand(x, &shape)?, expand(y, &shape)?);
    let cond = cb.bools()?;
    if let (Ok(p), Ok(q)) = (xb.floats(), yb.floats()) {
        let v = cond.iter().zip(p.iter().zip(q)).map(|(&c, (&p, &q))| if c != 0 { p } else { q });
        return Ok(Tensor::f(shape.clone(), v.collect()));
    }
    if let (Ok(p), Ok(q)) = (xb.ints(), yb.ints()) {
        let v = cond.iter().zip(p.iter().zip(q)).map(|(&c, (&p, &q))| if c != 0 { p } else { q });
        return Ok(Tensor::i(shape.clone(), v.collect()));
    }
    Err("Where needs matching float or int64 branches".to_string())
}

fn reshape(d: &Tensor, spec: &Tensor) -> Res<Tensor> {
    let mut dims: Vec<i64> = spec
        .ints()?
        .iter()
        .enumerate()
        .map(|(i, &s)| if s == 0 { d.shape.get(i).copied().unwrap_or(0) as i64 } else { s })
        .collect();
    let known: i64 = dims.iter().filter(|&&s| s != -1).product();
    for s in dims.iter_mut() {
        if *s == -1 {
            *s = if known == 0 { 0 } else { d.len() as i64 / known };
        }
    }
    d.reshaped(dims.iter().map(|&s| s as usize).collect())
}

fn axes_of(a: &Attrs, ins: In) -> Res<Option<Vec<i64>>> {
    if let Some(t) = opt(ins, 1) {
        return Ok(Some(t.ints()?.to_vec()));
    }
    Ok(a.ints("axes").map(|v| v.to_vec()))
}

fn unsqueeze(d: &Tensor, axes: &[i64]) -> Res<Tensor> {
    let rank = d.shape.len() + axes.len();
    let ax: Vec<usize> = axes.iter().map(|&x| axis_of(x, rank)).collect();
    let mut dims = d.shape.iter();
    let mut shape = Vec::with_capacity(rank);
    for i in 0..rank {
        if ax.contains(&i) {
            shape.push(1);
        } else {
            shape.push(*dims.next().ok_or("bad Unsqueeze axes")?);
        }
    }
    d.reshaped(shape)
}

fn squeeze(d: &Tensor, axes: Option<Vec<i64>>) -> Res<Tensor> {
    let rank = d.shape.len();
    let drop: Vec<usize> = match axes {
        Some(a) => a.iter().map(|&x| axis_of(x, rank)).collect(),
        None => (0..rank).filter(|&i| d.shape[i] == 1).collect(),
    };
    let shape = d.shape.iter().enumerate().filter(|(i, _)| !drop.contains(i)).map(|(_, &s)| s).collect();
    d.reshaped(shape)
}

fn transpose(d: &Tensor, a: &Attrs) -> Res<Tensor> {
    let rank = d.shape.len();
    let perm: Vec<usize> = match a.ints("perm") {
        Some(p) => p.iter().map(|&x| x as usize).collect(),
        None => (0..rank).rev().collect(),
    };
    let src = strides(&d.shape);
    let shape: Vec<usize> = perm.iter().map(|&p| d.shape[p]).collect();
    let st: Vec<usize> = perm.iter().map(|&p| src[p]).collect();
    layout(d, 0, &shape, &st)
}

fn slice(d: &Tensor, starts: &Tensor, ends: &Tensor, axes: Option<&Tensor>, steps: Option<&Tensor>) -> Res<Tensor> {
    let (starts, ends) = (starts.ints()?, ends.ints()?);
    let rank = d.shape.len();
    let axes: Vec<i64> = match axes {
        Some(t) => t.ints()?.to_vec(),
        None => (0..starts.len() as i64).collect(),
    };
    let steps: Vec<i64> = match steps {
        Some(t) => t.ints()?.to_vec(),
        None => vec![1; axes.len()],
    };
    let src = strides(&d.shape);
    let (mut shape, mut st, mut base) = (d.shape.clone(), src.clone(), 0usize);
    for (i, &ax) in axes.iter().enumerate() {
        let a = axis_of(ax, rank);
        let dim = d.shape[a] as i64;
        let step = steps[i];
        if step <= 0 {
            return Err("Slice: only positive steps are supported".to_string());
        }
        let fix = |v: i64| (if v < 0 { v + dim } else { v }).clamp(0, dim);
        let (s, e) = (fix(starts[i]), fix(ends[i]));
        let len = if e > s { (e - s + step - 1) / step } else { 0 };
        shape[a] = len as usize;
        st[a] = src[a] * step as usize;
        base += s as usize * src[a];
    }
    layout(d, base, &shape, &st)
}

fn pick<T: Copy>(v: &[T], outer: usize, dim: usize, inner: usize, ix: &[i64]) -> Res<Vec<T>> {
    let mut out = Vec::with_capacity(outer * ix.len() * inner);
    for o in 0..outer {
        for &i in ix {
            let i = if i < 0 { i + dim as i64 } else { i };
            if i < 0 || i as usize >= dim {
                return Err(format!("Gather index {i} out of range 0..{dim}"));
            }
            let s = (o * dim + i as usize) * inner;
            out.extend_from_slice(&v[s..s + inner]);
        }
    }
    Ok(out)
}

fn gather(d: &Tensor, idx: &Tensor, axis: i64) -> Res<Tensor> {
    let ax = axis_of(axis, d.shape.len());
    let outer: usize = d.shape[..ax].iter().product();
    let (dim, inner): (usize, usize) = (d.shape[ax], d.shape[ax + 1..].iter().product());
    let mut shape = d.shape[..ax].to_vec();
    shape.extend(&idx.shape);
    shape.extend(&d.shape[ax + 1..]);
    let ix = idx.ints()?;
    Ok(match &d.data {
        Data::F(v) => Tensor::f(shape, pick(&v[..], outer, dim, inner, ix)?),
        Data::I(v) => Tensor::i(shape, pick(&v[..], outer, dim, inner, ix)?),
        Data::B(v) => Tensor::b(shape, pick(&v[..], outer, dim, inner, ix)?),
    })
}

fn join<T: Copy>(parts: &[&[T]], blocks: &[usize], outer: usize) -> Vec<T> {
    let mut out = Vec::new();
    for o in 0..outer {
        for (p, &b) in parts.iter().zip(blocks) {
            out.extend_from_slice(&p[o * b..(o + 1) * b]);
        }
    }
    out
}

fn concat(ins: In, axis: i64) -> Res<Tensor> {
    let ts: Vec<&Tensor> = ins.iter().filter_map(|t| *t).collect();
    let first = *ts.first().ok_or("Concat: no inputs")?;
    let ax = axis_of(axis, first.shape.len());
    let outer: usize = first.shape[..ax].iter().product();
    let inner: usize = first.shape[ax + 1..].iter().product();
    let mut shape = first.shape.clone();
    shape[ax] = ts.iter().map(|t| t.shape[ax]).sum();
    let blocks: Vec<usize> = ts.iter().map(|t| t.shape[ax] * inner).collect();
    Ok(match &first.data {
        Data::F(_) => {
            let parts = ts.iter().map(|t| t.floats()).collect::<Res<Vec<_>>>()?;
            Tensor::f(shape, join(&parts, &blocks, outer))
        }
        Data::I(_) => {
            let parts = ts.iter().map(|t| t.ints()).collect::<Res<Vec<_>>>()?;
            Tensor::i(shape, join(&parts, &blocks, outer))
        }
        Data::B(_) => {
            let parts = ts.iter().map(|t| t.bools()).collect::<Res<Vec<_>>>()?;
            Tensor::b(shape, join(&parts, &blocks, outer))
        }
    })
}

fn split(d: &Tensor, a: &Attrs, sizes: Option<&Tensor>, n_out: usize) -> Res<Vec<Tensor>> {
    let ax = axis_of(a.int("axis", 0), d.shape.len());
    let dim = d.shape[ax];
    let sizes: Vec<usize> = if let Some(t) = sizes {
        t.ints()?.iter().map(|&x| x as usize).collect()
    } else if let Some(s) = a.ints("split") {
        s.iter().map(|&x| x as usize).collect()
    } else {
        vec![dim / n_out.max(1); n_out]
    };
    let src = strides(&d.shape);
    let mut start = 0;
    let mut out = Vec::new();
    for len in sizes {
        let mut shape = d.shape.clone();
        shape[ax] = len;
        out.push(layout(d, start * src[ax], &shape, &src)?);
        start += len;
    }
    Ok(out)
}

fn softmax(d: &Tensor, axis: i64) -> Res<Tensor> {
    let ax = axis_of(axis, d.shape.len());
    let outer: usize = d.shape[..ax].iter().product();
    let dim = d.shape[ax];
    let inner: usize = d.shape[ax + 1..].iter().product();
    let mut v = d.floats()?.to_vec();
    for o in 0..outer {
        for i in 0..inner {
            let base = o * dim * inner + i;
            let m = (0..dim).fold(f32::MIN, |m, k| m.max(v[base + k * inner]));
            let mut sum = 0.0;
            for k in 0..dim {
                let e = (v[base + k * inner] - m).exp();
                v[base + k * inner] = e;
                sum += e;
            }
            for k in 0..dim {
                v[base + k * inner] /= sum;
            }
        }
    }
    Ok(Tensor::f(d.shape.clone(), v))
}

fn layer_norm(x: &Tensor, scale: &Tensor, bias: Option<&Tensor>, axis: i64, eps: f32) -> Res<Tensor> {
    let ax = axis_of(axis, x.shape.len());
    let n: usize = x.shape[ax..].iter().product();
    let (v, sc) = (x.floats()?, scale.floats()?);
    let b = bias.map(|t| t.floats()).transpose()?;
    if sc.len() != n || n == 0 {
        return Err("LayerNormalization: scale does not match the normalized shape".to_string());
    }
    let mut out = vec![0f32; v.len()];
    for (row, o) in v.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let mean = row.iter().sum::<f32>() / n as f32;
        let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for j in 0..n {
            o[j] = (row[j] - mean) * inv * sc[j] + b.map_or(0.0, |b| b[j]);
        }
    }
    Ok(Tensor::f(x.shape.clone(), out))
}

fn instance_norm(x: &Tensor, scale: &Tensor, bias: &Tensor, eps: f32) -> Res<Tensor> {
    let (v, sc, bi) = (x.floats()?, scale.floats()?, bias.floats()?);
    let (nb, c) = (x.shape[0], x.shape[1]);
    let sp: usize = x.shape[2..].iter().product();
    let mut out = vec![0f32; v.len()];
    for b in 0..nb {
        for ch in 0..c {
            let off = (b * c + ch) * sp;
            let row = &v[off..off + sp];
            let mean = row.iter().sum::<f32>() / sp as f32;
            let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / sp as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for (o, x) in out[off..off + sp].iter_mut().zip(row) {
                *o = (x - mean) * inv * sc[ch] + bi[ch];
            }
        }
    }
    Ok(Tensor::f(x.shape.clone(), out))
}

/// c[m,n] += a[m,k] * b[k,n]
fn mm(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let crow = &mut c[i * n..(i + 1) * n];
        for kk in 0..k {
            let av = a[i * k + kk];
            for (o, w) in crow.iter_mut().zip(&b[kk * n..(kk + 1) * n]) {
                *o += av * w;
            }
        }
    }
}

/// c[m,n] = a[m,k] * b[n,k]^T
fn mm_bt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = crate::kernel::dot_f32(&a[i * k..(i + 1) * k], &b[j * k..(j + 1) * k]);
        }
    }
}

fn gemm(a: &Attrs, x: &Tensor, w: &Tensor, c: Option<&Tensor>) -> Res<Tensor> {
    let (alpha, beta) = (a.float("alpha", 1.0), a.float("beta", 1.0));
    let (ta, tb) = (a.int("transA", 0) != 0, a.int("transB", 0) != 0);
    let (xs, ws) = (x.floats()?, w.floats()?);
    let (m, k) = if ta { (x.shape[1], x.shape[0]) } else { (x.shape[0], x.shape[1]) };
    let n = if tb { w.shape[0] } else { w.shape[1] };
    let xt: Vec<f32>;
    let xs = if ta {
        xt = strided(xs, 0, &[m, k], &[1, m]);
        &xt[..]
    } else {
        xs
    };
    let mut out = vec![0f32; m * n];
    if tb {
        mm_bt(xs, ws, &mut out, m, k, n);
    } else {
        mm(xs, ws, &mut out, m, k, n);
    }
    if alpha != 1.0 {
        out.iter_mut().for_each(|v| *v *= alpha);
    }
    match c {
        Some(c) => {
            let (v, s) = zip(&out, &[m, n], c.floats()?, &c.shape, |p, q| p + beta * q)?;
            Ok(Tensor::f(s, v))
        }
        None => Ok(Tensor::f(vec![m, n], out)),
    }
}

fn matmul(a: &Tensor, b: &Tensor) -> Res<Tensor> {
    let (av, bv) = (a.floats()?, b.floats()?);
    let (mut ash, mut bsh) = (a.shape.clone(), b.shape.clone());
    let (a1, b1) = (ash.len() == 1, bsh.len() == 1);
    if a1 {
        ash.insert(0, 1);
    }
    if b1 {
        bsh.push(1);
    }
    let (ra, rb) = (ash.len(), bsh.len());
    let (m, k, n) = (ash[ra - 2], ash[ra - 1], bsh[rb - 1]);
    if bsh[rb - 2] != k {
        return Err(format!("MatMul: shapes {:?} and {:?} do not match", a.shape, b.shape));
    }
    let (abatch, bbatch) = (&ash[..ra - 2], &bsh[..rb - 2]);
    let batch = bshape(abatch, bbatch)?;
    let nb: usize = batch.iter().product();
    let iota = |s: &[usize]| (0..s.iter().product::<usize>()).collect::<Vec<usize>>();
    let ia = strided(&iota(abatch), 0, &batch, &bstrides(abatch, &batch));
    let ib = strided(&iota(bbatch), 0, &batch, &bstrides(bbatch, &batch));
    let mut out = vec![0f32; nb * m * n];
    for bi in 0..nb {
        let (xa, xb) = (&av[ia[bi] * m * k..][..m * k], &bv[ib[bi] * k * n..][..k * n]);
        mm(xa, xb, &mut out[bi * m * n..][..m * n], m, k, n);
    }
    let mut shape = batch;
    if !a1 {
        shape.push(m);
    }
    if !b1 {
        shape.push(n);
    }
    Ok(Tensor::f(shape, out))
}

pub(crate) fn conv_params(a: &Attrs) -> (usize, usize, usize, usize) {
    let pads = a.ints("pads").unwrap_or(&[0, 0]);
    let first = |name: &str| a.ints(name).and_then(|v| v.first().copied()).unwrap_or(1) as usize;
    (pads[0] as usize, pads[1] as usize, first("strides"), first("dilations"))
}

fn conv(a: &Attrs, x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Res<Tensor> {
    if x.shape.len() != 3 {
        return Err("Conv: only 1-D convolution is supported".to_string());
    }
    let (xs, ws) = (x.floats()?, w.floats()?);
    let (nb, ci, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let (o, cg, kk) = (w.shape[0], w.shape[1], w.shape[2]);
    let g = a.int("group", 1) as usize;
    let (p0, p1, s, d) = conv_params(a);
    let out_t = (t + p0 + p1 - d * (kk - 1) - 1) / s + 1;
    let og = o / g;
    let bias = bias.map(|b| b.floats()).transpose()?;
    let mut out = vec![0f32; nb * o * out_t];
    let (si, ti) = (s as i64, t as i64);
    for n in 0..nb {
        for oc in 0..o {
            let grp = oc / og;
            let orow = &mut out[(n * o + oc) * out_t..][..out_t];
            if let Some(b) = bias {
                orow.fill(b[oc]);
            }
            for c in 0..cg {
                let xr = &xs[(n * ci + grp * cg + c) * t..][..t];
                for k in 0..kk {
                    let wv = ws[(oc * cg + c) * kk + k];
                    let off = (k * d) as i64 - p0 as i64; // input index = to * s + off
                    let lo = if off < 0 { (-off + si - 1) / si } else { 0 };
                    let hi = if ti - 1 - off < 0 { -1 } else { (ti - 1 - off) / si };
                    let hi = hi.min(out_t as i64 - 1);
                    if hi < lo {
                        continue;
                    }
                    let (lo, hi) = (lo as usize, hi as usize);
                    if s == 1 {
                        let start = (lo as i64 + off) as usize;
                        for (o, x) in orow[lo..=hi].iter_mut().zip(&xr[start..]) {
                            *o += wv * x;
                        }
                    } else {
                        for to in lo..=hi {
                            orow[to] += wv * xr[(to as i64 * si + off) as usize];
                        }
                    }
                }
            }
        }
    }
    Ok(Tensor::f(vec![nb, o, out_t], out))
}

fn conv_transpose(a: &Attrs, x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Res<Tensor> {
    if x.shape.len() != 3 {
        return Err("ConvTranspose: only 1-D is supported".to_string());
    }
    let (xs, ws) = (x.floats()?, w.floats()?);
    let (nb, ci, t) = (x.shape[0], x.shape[1], x.shape[2]);
    let (og, kk) = (w.shape[1], w.shape[2]);
    let g = a.int("group", 1) as usize;
    let (p0, p1, s, d) = conv_params(a);
    let extra = a.ints("output_padding").and_then(|v| v.first().copied()).unwrap_or(0) as usize;
    let o = og * g;
    let out_t = (t - 1) * s + d * (kk - 1) + extra + 1 - p0 - p1;
    let bias = bias.map(|b| b.floats()).transpose()?;
    let mut out = vec![0f32; nb * o * out_t];
    for n in 0..nb {
        if let Some(b) = bias {
            for oc in 0..o {
                out[(n * o + oc) * out_t..][..out_t].fill(b[oc]);
            }
        }
        for ic in 0..ci {
            let grp = ic / (ci / g);
            let xr = &xs[(n * ci + ic) * t..][..t];
            for oo in 0..og {
                let orow = &mut out[(n * o + grp * og + oo) * out_t..][..out_t];
                for k in 0..kk {
                    let wv = ws[(ic * og + oo) * kk + k];
                    for (tt, &xv) in xr.iter().enumerate() {
                        let pos = (tt * s + k * d) as i64 - p0 as i64;
                        if pos >= 0 && (pos as usize) < out_t {
                            orow[pos as usize] += wv * xv;
                        }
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

    fn f(shape: &[usize], v: &[f32]) -> Tensor {
        Tensor::f(shape.to_vec(), v.to_vec())
    }

    fn attrs(items: Vec<(&str, Attr)>) -> Attrs {
        Attrs(items.into_iter().map(|(n, a)| (n.to_string(), a)).collect())
    }

    #[test]
    fn broadcast_add_with_bias() {
        let (a, b) = (f(&[2, 3], &[1., 2., 3., 4., 5., 6.]), f(&[3], &[10., 20., 30.]));
        let y = run("Add", &attrs(vec![]), &[Some(&a), Some(&b)], 1).unwrap();
        assert_eq!(y[0].floats().unwrap(), [11., 22., 33., 14., 25., 36.]);
        let c = f(&[2, 1], &[100., 200.]);
        let y = run("Add", &attrs(vec![]), &[Some(&a), Some(&c)], 1).unwrap();
        assert_eq!(y[0].floats().unwrap(), [101., 102., 103., 204., 205., 206.]);
    }

    #[test]
    fn matmul_and_transpose() {
        let (a, b) = (f(&[2, 2], &[1., 2., 3., 4.]), f(&[2, 2], &[5., 6., 7., 8.]));
        let y = run("MatMul", &attrs(vec![]), &[Some(&a), Some(&b)], 1).unwrap();
        assert_eq!(y[0].floats().unwrap(), [19., 22., 43., 50.]);
        let m = f(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let y = run("Transpose", &attrs(vec![]), &[Some(&m)], 1).unwrap();
        assert_eq!(y[0].shape, [3, 2]);
        assert_eq!(y[0].floats().unwrap(), [1., 4., 2., 5., 3., 6.]);
    }

    #[test]
    fn conv_with_padding() {
        let x = f(&[1, 1, 4], &[1., 2., 3., 4.]);
        let w = f(&[1, 1, 3], &[1., 1., 1.]);
        let at = attrs(vec![("pads", Attr::Is(vec![1, 1]))]);
        let y = run("Conv", &at, &[Some(&x), Some(&w)], 1).unwrap();
        assert_eq!(y[0].floats().unwrap(), [3., 6., 9., 7.]);
    }

    #[test]
    fn conv_transpose_stride_two() {
        let x = f(&[1, 1, 2], &[1., 2.]);
        let w = f(&[1, 1, 4], &[1., 1., 1., 1.]);
        let at = attrs(vec![("pads", Attr::Is(vec![1, 1])), ("strides", Attr::Is(vec![2]))]);
        let y = run("ConvTranspose", &at, &[Some(&x), Some(&w)], 1).unwrap();
        assert_eq!(y[0].floats().unwrap(), [1., 3., 3., 2.]);
    }

    #[test]
    fn slice_gather_softmax() {
        let m = f(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let (s, e, ax) = (Tensor::i(vec![1], vec![1]), Tensor::i(vec![1], vec![3]), Tensor::i(vec![1], vec![1]));
        let y = run("Slice", &attrs(vec![]), &[Some(&m), Some(&s), Some(&e), Some(&ax)], 1).unwrap();
        assert_eq!(y[0].floats().unwrap(), [2., 3., 5., 6.]);
        let idx = Tensor::i(vec![], vec![1]);
        let y = run("Gather", &attrs(vec![]), &[Some(&m), Some(&idx)], 1).unwrap();
        assert_eq!(y[0].shape, [3]);
        assert_eq!(y[0].floats().unwrap(), [4., 5., 6.]);
        let y = run("Softmax", &attrs(vec![]), &[Some(&m)], 1).unwrap();
        let row: f32 = y[0].floats().unwrap()[..3].iter().sum();
        assert!((row - 1.0).abs() < 1e-6);
    }
}
