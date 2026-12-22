//! ConvNeXt-Tiny inference: HWC layout, int8 weights, f32 activations.
pub mod asr;
pub mod capi;
pub mod fast;
pub mod hpk;
pub mod kernel;
pub mod llama;
pub mod mmap;
pub mod onnx;
pub mod ops;
mod pb;
pub mod tensor;
pub mod tokenizer;
pub mod speech;
pub mod tts;

const DIMS: [usize; 4] = [96, 192, 384, 768];
const DEPTHS: [usize; 4] = [3, 3, 9, 3];
pub const SIZE: usize = 224;
/// Pixels processed together by the matmul.
const BATCH: usize = 4;

type Res<T> = Result<T, &'static str>;

enum Weights<'a> {
    F32(&'a [f32]),
    I8 { data: &'a [i8], scale: &'a [f32] },
}

struct Linear<'a> {
    cols: usize,
    w: Weights<'a>,
    b: &'a [f32],
}

impl Linear<'_> {
    fn rows(&self) -> usize {
        self.b.len()
    }

    /// `x` holds up to BATCH inputs of `cols` values; `q` holds BATCH * cols.
    fn forward(&self, x: &[f32], q: &mut [i8], out: &mut [f32]) {
        let (n, rows) = (self.cols, self.rows());
        let m = x.len() / n;
        match self.w {
            Weights::F32(w) => {
                for (x, out) in x.chunks_exact(n).zip(out.chunks_exact_mut(rows)) {
                    for ((o, row), b) in out.iter_mut().zip(w.chunks_exact(n)).zip(self.b) {
                        *o = kernel::dot_f32(row, x) + b;
                    }
                }
            }
            Weights::I8 { data, scale } => {
                let mut sx = [0f32; BATCH];
                for i in 0..m {
                    sx[i] = kernel::quantize(&x[i * n..][..n], &mut q[i * n..][..n]);
                }
                for (r, row) in data.chunks_exact(n).enumerate() {
                    let (sw, b) = (scale[r], self.b[r]);
                    if m == BATCH {
                        let inputs = [&q[..n], &q[n..2 * n], &q[2 * n..3 * n], &q[3 * n..4 * n]];
                        let sums = kernel::dot4_i8(row, inputs);
                        for i in 0..BATCH {
                            out[i * rows + r] = sums[i] as f32 * (sx[i] * sw) + b;
                        }
                    } else {
                        for i in 0..m {
                            let sum = kernel::dot_i8(row, &q[i * n..][..n]);
                            out[i * rows + r] = sum as f32 * (sx[i] * sw) + b;
                        }
                    }
                }
            }
        }
    }
}

struct Norm<'a> {
    w: &'a [f32],
    b: &'a [f32],
}

impl Norm<'_> {
    fn apply(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-6).sqrt();
        for ((v, w), b) in x.iter_mut().zip(self.w).zip(self.b) {
            *v = (*v - mean) * inv * w + b;
        }
    }
}

struct Block<'a> {
    dw: &'a [f32], // 49 x C
    dw_b: &'a [f32],
    norm: Norm<'a>,
    fc1: Linear<'a>,
    fc2: Linear<'a>,
    gamma: &'a [f32],
}

impl Block<'_> {
    /// LayerNorm, MLP and residual for a run of pixels.
    fn pointwise(&self, c: usize, dw: &[f32], res: &mut [f32]) {
        let mut q = vec![0i8; BATCH * 4 * c];
        let mut input = vec![0f32; BATCH * c];
        let mut hidden = vec![0f32; BATCH * 4 * c];
        let mut out = vec![0f32; BATCH * c];
        for (res, dw) in res.chunks_mut(BATCH * c).zip(dw.chunks(BATCH * c)) {
            let len = res.len();
            let input = &mut input[..len];
            input.copy_from_slice(dw);
            for px in input.chunks_exact_mut(c) {
                self.norm.apply(px);
            }
            let hidden = &mut hidden[..4 * len];
            self.fc1.forward(input, &mut q, hidden);
            kernel::gelu(hidden);
            self.fc2.forward(hidden, &mut q, &mut out[..len]);
            for (res, out) in res.chunks_exact_mut(c).zip(out.chunks_exact(c)) {
                for ((r, o), g) in res.iter_mut().zip(out).zip(self.gamma) {
                    *r += g * o;
                }
            }
        }
    }
}

struct Stage<'a> {
    down: Option<(Norm<'a>, Linear<'a>)>,
    blocks: Vec<Block<'a>>,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or("bad length")?;
        let out = self.data.get(self.pos..end).ok_or("model file is truncated")?;
        self.pos = end.checked_add(3).ok_or("bad length")? & !3;
        Ok(out)
    }

    fn u32(&mut self) -> Res<usize> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }

    fn f32s(&mut self, n: usize) -> Res<&'a [f32]> {
        let bytes = self.take(n.checked_mul(4).ok_or("bad length")?)?;
        // SAFETY: every bit pattern is a valid f32; alignment is checked below.
        let (head, body, tail) = unsafe { bytes.align_to::<f32>() };
        if head.is_empty() && tail.is_empty() {
            Ok(body)
        } else {
            Err("misaligned model data")
        }
    }

    fn tensor(&mut self, rows: usize, cols: usize) -> Res<Weights<'a>> {
        let kind = self.u32()?;
        if self.u32()? != rows || self.u32()? != cols {
            return Err("unexpected tensor shape");
        }
        match kind {
            0 => Ok(Weights::F32(self.f32s(rows * cols)?)),
            1 => {
                let scale = self.f32s(rows)?;
                let bytes = self.take(rows * cols)?;
                // SAFETY: i8 and u8 have the same size and alignment.
                let data = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len())
                };
                Ok(Weights::I8 { data, scale })
            }
            _ => Err("unknown tensor kind"),
        }
    }

    fn floats(&mut self, rows: usize, cols: usize) -> Res<&'a [f32]> {
        match self.tensor(rows, cols)? {
            Weights::F32(w) => Ok(w),
            _ => Err("expected an f32 tensor"),
        }
    }

    fn linear(&mut self, rows: usize, cols: usize) -> Res<Linear<'a>> {
        let w = self.tensor(rows, cols)?;
        let b = self.floats(1, rows)?;
        Ok(Linear { cols, w, b })
    }

    fn norm(&mut self, n: usize) -> Res<Norm<'a>> {
        Ok(Norm { w: self.floats(1, n)?, b: self.floats(1, n)? })
    }
}

pub struct Model<'a> {
    pub labels: Vec<&'a str>,
    stem: Linear<'a>,
    stem_norm: Norm<'a>,
    stages: Vec<Stage<'a>>,
    head_norm: Norm<'a>,
    head: Linear<'a>,
}

impl<'a> Model<'a> {
    pub fn load(data: &'a [u8]) -> Res<Self> {
        let mut r = Reader { data, pos: 0 };
        if r.take(4)? != b"HIE1" {
            return Err("not a HIE1 model");
        }
        let classes = r.u32()?;
        let len = r.u32()?;
        let text = std::str::from_utf8(r.take(len)?).map_err(|_| "bad labels")?;
        let labels: Vec<&str> = text.split('\n').collect();
        if labels.len() != classes {
            return Err("label count mismatch");
        }
        let stem = r.linear(DIMS[0], 48)?;
        let stem_norm = r.norm(DIMS[0])?;
        let mut stages = Vec::new();
        for s in 0..4 {
            let c = DIMS[s];
            let down = if s == 0 {
                None
            } else {
                Some((r.norm(DIMS[s - 1])?, r.linear(c, 4 * DIMS[s - 1])?))
            };
            let mut blocks = Vec::new();
            for _ in 0..DEPTHS[s] {
                blocks.push(Block {
                    dw: r.floats(49, c)?,
                    dw_b: r.floats(1, c)?,
                    norm: r.norm(c)?,
                    fc1: r.linear(4 * c, c)?,
                    fc2: r.linear(c, 4 * c)?,
                    gamma: r.floats(1, c)?,
                });
            }
            stages.push(Stage { down, blocks });
        }
        let head_norm = r.norm(DIMS[3])?;
        let head = r.linear(classes, DIMS[3])?;
        Ok(Model { labels, stem, stem_norm, stages, head_norm, head })
    }

    /// `image`: 224 x 224 x 3, normalized, row-major RGB. Returns probabilities.
    pub fn predict(&self, image: &[f32], threads: usize) -> Res<Vec<f32>> {
        if image.len() != SIZE * SIZE * 3 {
            return Err("image must be 224x224 RGB");
        }
        let (mut side, mut c) = (SIZE / 4, DIMS[0]);
        let mut x = vec![0f32; side * side * c];
        let mut dw = vec![0f32; side * side * c];
        patches(threads, image, SIZE, 3, 4, &self.stem, &mut x);
        for px in x.chunks_exact_mut(c) {
            self.stem_norm.apply(px);
        }

        for (s, stage) in self.stages.iter().enumerate() {
            if let Some((norm, conv)) = &stage.down {
                for px in x.chunks_exact_mut(c) {
                    norm.apply(px);
                }
                let mut next = vec![0f32; side / 2 * (side / 2) * DIMS[s]];
                patches(threads, &x, side, c, 2, conv, &mut next);
                x = next;
                side /= 2;
                c = DIMS[s];
            }
            for block in &stage.blocks {
                let dw = &mut dw[..side * side * c];
                depthwise7(threads, &x, side, c, block.dw, block.dw_b, dw);
                let dw: &[f32] = dw;
                parallel(threads, &mut x, c, |first, chunk| {
                    block.pointwise(c, &dw[first * c..][..chunk.len()], chunk);
                });
            }
        }

        let mut pooled = vec![0f32; c];
        for px in x.chunks_exact(c) {
            for (p, v) in pooled.iter_mut().zip(px) {
                *p += v;
            }
        }
        for p in &mut pooled {
            *p /= (side * side) as f32;
        }
        self.head_norm.apply(&mut pooled);
        let mut logits = vec![0f32; self.labels.len()];
        let mut q = vec![0i8; BATCH * DIMS[3]];
        self.head.forward(&pooled, &mut q, &mut logits);

        let max = logits.iter().copied().fold(f32::MIN, f32::max);
        logits.iter_mut().for_each(|v| *v = (*v - max).exp());
        let sum: f32 = logits.iter().sum();
        logits.iter_mut().for_each(|v| *v /= sum);
        Ok(logits)
    }
}

/// Splits `out` into runs of `unit`-sized pixels, one run per thread.
/// `f` receives the index of the first pixel in its run.
pub(crate) fn parallel<F>(threads: usize, out: &mut [f32], unit: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let units = out.len() / unit;
    let per = units.div_ceil(threads.max(1)).next_multiple_of(BATCH);
    if per >= units {
        return f(0, out);
    }
    std::thread::scope(|scope| {
        for (i, chunk) in out.chunks_mut(per * unit).enumerate() {
            let f = &f;
            scope.spawn(move || f(i * per, chunk));
        }
    });
}

/// Non-overlapping k x k convolution, done as patch gather + matmul.
fn patches(
    threads: usize,
    x: &[f32],
    side: usize,
    c: usize,
    k: usize,
    l: &Linear,
    out: &mut [f32],
) {
    let out_side = side / k;
    let out_c = l.rows();
    let n = k * k * c;
    parallel(threads, out, out_c, |first, chunk| {
        let mut q = vec![0i8; BATCH * n];
        let mut buf = vec![0f32; BATCH * n];
        for (batch, o) in chunk.chunks_mut(BATCH * out_c).enumerate() {
            let m = o.len() / out_c;
            for i in 0..m {
                let p = first + batch * BATCH + i;
                let (py, px) = (p / out_side, p % out_side);
                for ky in 0..k {
                    let start = ((py * k + ky) * side + px * k) * c;
                    buf[i * n + ky * k * c..][..k * c].copy_from_slice(&x[start..][..k * c]);
                }
            }
            l.forward(&buf[..m * n], &mut q, o);
        }
    });
}

/// 7 x 7 depthwise convolution with zero padding 3.
fn depthwise7(
    threads: usize,
    x: &[f32],
    side: usize,
    c: usize,
    w: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    parallel(threads, out, c, |first, chunk| {
        for (i, o) in chunk.chunks_exact_mut(c).enumerate() {
            let p = first + i;
            let (y, col) = (p / side, p % side);
            o.copy_from_slice(b);
            for iy in y.saturating_sub(3)..(y + 4).min(side) {
                for ix in col.saturating_sub(3)..(col + 4).min(side) {
                    let k = (iy + 3 - y) * 7 + (ix + 3 - col);
                    kernel::mul_add(o, &x[(iy * side + ix) * c..][..c], &w[k * c..][..c]);
                }
            }
        }
    });
}
