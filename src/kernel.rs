//! Compute kernels. Scalar by default, NEON on ARMv7 with `--features neon`.
//! int8 values must be in -127..=127 so two products always fit the i16 step.

#[cfg(not(all(target_arch = "arm", feature = "neon")))]
mod imp {
    pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
        a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
    }

    pub fn dot4_i8(w: &[i8], x: [&[i8]; 4]) -> [i32; 4] {
        x.map(|x| dot_i8(w, x))
    }

    pub fn dot4_f32(w: &[f32], x: [&[f32]; 4]) -> [f32; 4] {
        let n = x.iter().fold(w.len(), |n, v| n.min(v.len()));
        let n8 = n / 8 * 8;
        let (x0, x1, x2, x3) = (&x[0][..n8], &x[1][..n8], &x[2][..n8], &x[3][..n8]);
        let mut acc = [[0f32; 8]; 4];
        let rows = w[..n8]
            .chunks_exact(8)
            .zip(x0.chunks_exact(8))
            .zip(x1.chunks_exact(8))
            .zip(x2.chunks_exact(8))
            .zip(x3.chunks_exact(8));
        for ((((wc, a), b), c), d) in rows {
            for l in 0..8 {
                acc[0][l] += wc[l] * a[l];
                acc[1][l] += wc[l] * b[l];
                acc[2][l] += wc[l] * c[l];
                acc[3][l] += wc[l] * d[l];
            }
        }
        let mut out = [0f32; 4];
        for r in 0..4 {
            out[r] = acc[r].iter().sum();
            for i in n8..n {
                out[r] += w[i] * x[r][i];
            }
        }
        out
    }

    /// o[i] += a[i] * b[i]
    pub fn mul_add(o: &mut [f32], a: &[f32], b: &[f32]) {
        for ((o, a), b) in o.iter_mut().zip(a).zip(b) {
            *o += a * b;
        }
    }
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
mod imp {
    use core::arch::asm;

    pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let blocks = n / 8;
        let mut sum: i32 = 0;
        if blocks > 0 {
            // SAFETY: the loop reads exactly blocks * 8 <= n bytes from each slice.
            unsafe {
                asm!(
                    ".fpu neon",
                    "vmov.i32 q2, #0",
                    "2:",
                    "vld1.8 {{d0}}, [{a}]!",
                    "vld1.8 {{d1}}, [{b}]!",
                    "vmull.s8 q1, d0, d1",
                    "vpadal.s16 q2, q1",
                    "subs {n}, {n}, #1",
                    "bne 2b",
                    "vadd.i32 d4, d4, d5",
                    "vpadd.i32 d4, d4, d4",
                    "vmov.32 {sum}, d4[0]",
                    a = inout(reg) a.as_ptr() => _,
                    b = inout(reg) b.as_ptr() => _,
                    n = inout(reg) blocks => _,
                    sum = out(reg) sum,
                    out("d0") _, out("d1") _, out("d2") _,
                    out("d3") _, out("d4") _, out("d5") _,
                    options(nostack, readonly),
                );
            }
        }
        for i in blocks * 8..n {
            sum += a[i] as i32 * b[i] as i32;
        }
        sum
    }

    /// One weight row against four inputs: each weight is loaded once.
    pub fn dot4_i8(w: &[i8], x: [&[i8]; 4]) -> [i32; 4] {
        let n = x.iter().fold(w.len(), |n, v| n.min(v.len()));
        let blocks = n / 8;
        let mut sum = [0i32; 4];
        if blocks > 0 {
            // SAFETY: reads blocks * 8 <= n bytes per slice, writes 4 i32 to sum.
            unsafe {
                asm!(
                    ".fpu neon",
                    "vmov.i32 q4, #0",
                    "vmov.i32 q5, #0",
                    "vmov.i32 q6, #0",
                    "vmov.i32 q7, #0",
                    "2:",
                    "vld1.8 {{d0}}, [{w}]!",
                    "vld1.8 {{d1}}, [{p0}]!",
                    "vld1.8 {{d2}}, [{p1}]!",
                    "vld1.8 {{d3}}, [{p2}]!",
                    "vld1.8 {{d4}}, [{p3}]!",
                    "vmull.s8 q3, d0, d1",
                    "vpadal.s16 q4, q3",
                    "vmull.s8 q3, d0, d2",
                    "vpadal.s16 q5, q3",
                    "vmull.s8 q3, d0, d3",
                    "vpadal.s16 q6, q3",
                    "vmull.s8 q3, d0, d4",
                    "vpadal.s16 q7, q3",
                    "subs {n}, {n}, #1",
                    "bne 2b",
                    "vpadd.i32 d6, d8, d9",
                    "vpadd.i32 d7, d10, d11",
                    "vpadd.i32 d0, d6, d7",
                    "vpadd.i32 d6, d12, d13",
                    "vpadd.i32 d7, d14, d15",
                    "vpadd.i32 d1, d6, d7",
                    "vst1.32 {{d0, d1}}, [{dst}]",
                    w = inout(reg) w.as_ptr() => _,
                    p0 = inout(reg) x[0].as_ptr() => _,
                    p1 = inout(reg) x[1].as_ptr() => _,
                    p2 = inout(reg) x[2].as_ptr() => _,
                    p3 = inout(reg) x[3].as_ptr() => _,
                    n = inout(reg) blocks => _,
                    dst = in(reg) sum.as_mut_ptr(),
                    out("d0") _, out("d1") _, out("d2") _, out("d3") _,
                    out("d4") _, out("d5") _, out("d6") _, out("d7") _,
                    out("d8") _, out("d9") _, out("d10") _, out("d11") _,
                    out("d12") _, out("d13") _, out("d14") _, out("d15") _,
                    options(nostack),
                );
            }
        }
        for i in blocks * 8..n {
            for (s, x) in sum.iter_mut().zip(x) {
                *s += w[i] as i32 * x[i] as i32;
            }
        }
        sum
    }

    /// One weight row against four inputs (f32).
    pub fn dot4_f32(w: &[f32], x: [&[f32]; 4]) -> [f32; 4] {
        let n = x.iter().fold(w.len(), |n, v| n.min(v.len()));
        let blocks = n / 4;
        let mut sum = [0f32; 4];
        if blocks > 0 {
            // SAFETY: reads blocks * 4 <= n floats per slice, writes 4 floats to sum.
            unsafe {
                asm!(
                    ".fpu neon",
                    "vmov.i32 q4, #0",
                    "vmov.i32 q5, #0",
                    "vmov.i32 q6, #0",
                    "vmov.i32 q7, #0",
                    "2:",
                    "vld1.32 {{d0, d1}}, [{w}]!",
                    "vld1.32 {{d2, d3}}, [{p0}]!",
                    "vmla.f32 q4, q0, q1",
                    "vld1.32 {{d2, d3}}, [{p1}]!",
                    "vmla.f32 q5, q0, q1",
                    "vld1.32 {{d2, d3}}, [{p2}]!",
                    "vmla.f32 q6, q0, q1",
                    "vld1.32 {{d2, d3}}, [{p3}]!",
                    "vmla.f32 q7, q0, q1",
                    "subs {n}, {n}, #1",
                    "bne 2b",
                    "vadd.f32 d8, d8, d9",
                    "vadd.f32 d10, d10, d11",
                    "vadd.f32 d12, d12, d13",
                    "vadd.f32 d14, d14, d15",
                    "vpadd.f32 d0, d8, d10",
                    "vpadd.f32 d1, d12, d14",
                    "vst1.32 {{d0, d1}}, [{dst}]",
                    w = inout(reg) w.as_ptr() => _,
                    p0 = inout(reg) x[0].as_ptr() => _,
                    p1 = inout(reg) x[1].as_ptr() => _,
                    p2 = inout(reg) x[2].as_ptr() => _,
                    p3 = inout(reg) x[3].as_ptr() => _,
                    n = inout(reg) blocks => _,
                    dst = in(reg) sum.as_mut_ptr(),
                    out("d0") _, out("d1") _, out("d2") _, out("d3") _,
                    out("d4") _, out("d5") _, out("d6") _, out("d7") _,
                    out("d8") _, out("d9") _, out("d10") _, out("d11") _,
                    out("d12") _, out("d13") _, out("d14") _, out("d15") _,
                    options(nostack),
                );
            }
        }
        for i in blocks * 4..n {
            for (s, x) in sum.iter_mut().zip(x) {
                *s += w[i] * x[i];
            }
        }
        sum
    }

    /// o[i] += a[i] * b[i]
    pub fn mul_add(o: &mut [f32], a: &[f32], b: &[f32]) {
        let n = o.len().min(a.len()).min(b.len());
        let blocks = n / 4;
        if blocks > 0 {
            // SAFETY: touches blocks * 4 <= n floats of each slice.
            unsafe {
                asm!(
                    ".fpu neon",
                    "2:",
                    "vld1.32 {{d0, d1}}, [{a}]!",
                    "vld1.32 {{d2, d3}}, [{b}]!",
                    "vld1.32 {{d4, d5}}, [{o}]",
                    "vmla.f32 q2, q0, q1",
                    "vst1.32 {{d4, d5}}, [{o}]!",
                    "subs {n}, {n}, #1",
                    "bne 2b",
                    a = inout(reg) a.as_ptr() => _,
                    b = inout(reg) b.as_ptr() => _,
                    o = inout(reg) o.as_mut_ptr() => _,
                    n = inout(reg) blocks => _,
                    out("d0") _, out("d1") _, out("d2") _,
                    out("d3") _, out("d4") _, out("d5") _,
                    options(nostack),
                );
            }
        }
        for i in blocks * 4..n {
            o[i] += a[i] * b[i];
        }
    }
}

pub use imp::{dot4_f32, dot4_i8, dot_i8, mul_add};

/// Eight independent partial sums, so the compiler can vectorize the loop
/// (a plain `.sum()` of floats keeps strict order and cannot).
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, bc) = (a[..n].chunks_exact(8), b[..n].chunks_exact(8));
    let (ar, br) = (ac.remainder(), bc.remainder());
    let mut acc = [0f32; 8];
    for (x, y) in ac.zip(bc) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

/// Symmetric dynamic quantization. Returns the scale.
pub fn quantize(x: &[f32], q: &mut [i8]) -> f32 {
    let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    if max == 0.0 {
        q.fill(0);
        return 0.0;
    }
    let inv = 127.0 / max;
    for (o, &v) in q.iter_mut().zip(x) {
        let s = v * inv;
        *o = (s + 0.5f32.copysign(s)) as i8;
    }
    max / 127.0
}

/// Exact GELU using the Abramowitz-Stegun erf approximation.
pub fn gelu(x: &mut [f32]) {
    for v in x {
        let z = v.abs() * std::f32::consts::FRAC_1_SQRT_2;
        let t = 1.0 / (1.0 + 0.3275911 * z);
        let p = t * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        let erf = (1.0 - p * (-z * z).exp()).copysign(*v);
        *v *= 0.5 * (1.0 + erf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(seed: i32, n: i32) -> Vec<i8> {
        (0..n).map(|i| ((i * 37 + seed * 11) % 255 - 127) as i8).collect()
    }

    fn naive(a: &[i8], b: &[i8]) -> i32 {
        a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
    }

    #[test]
    fn int8_dots_match_naive() {
        for n in [3, 8, 27, 48, 3072] {
            let w = bytes(1, n);
            let x: Vec<Vec<i8>> = (2..6).map(|s| bytes(s, n)).collect();
            let got = dot4_i8(&w, [&x[0], &x[1], &x[2], &x[3]]);
            for i in 0..4 {
                assert_eq!(got[i], naive(&w, &x[i]));
                assert_eq!(dot_i8(&w, &x[i]), got[i]);
            }
        }
    }

    #[test]
    fn f32_dot4_matches_naive() {
        for n in [3, 4, 27, 48, 1000] {
            let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
            let x: Vec<Vec<f32>> = (1..5).map(|s| (0..n).map(|i| ((i * s) as f32 * 0.11).cos()).collect()).collect();
            let got = dot4_f32(&w, [&x[0], &x[1], &x[2], &x[3]]);
            for i in 0..4 {
                let want = dot_f32(&w, &x[i]);
                assert!((got[i] - want).abs() <= 1e-4 * want.abs().max(1.0), "{n}: {} vs {want}", got[i]);
            }
        }
    }

    #[test]
    fn f32_dot_matches_f64_reference() {
        for n in [0, 1, 7, 8, 13, 64, 1000] {
            let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.7).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.3).cos()).collect();
            let want: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
            assert!((dot_f32(&a, &b) as f64 - want).abs() < 1e-4 * want.abs().max(1.0), "n = {n}");
        }
    }

    #[test]
    fn mul_add_matches_naive() {
        let a: Vec<f32> = (0..11).map(|i| i as f32).collect();
        let mut o = vec![1.0f32; 11];
        mul_add(&mut o, &a, &a);
        for (i, v) in o.iter().enumerate() {
            assert_eq!(*v, 1.0 + (i * i) as f32);
        }
    }
}
