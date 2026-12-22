//! Moonshine speech recognition, native: conv stem, rotary-attention encoder,
//! decoder with self- and cross-attention caches, greedy decoding.
//! Weights come from tools/moonshine_convert.py.
use crate::{
    fast::Packed,
    hpk::{Hpk, Writer},
    kernel,
    tensor::*,
};
use std::{borrow::Cow, collections::HashMap};

const EPS: f32 = 1e-5;
const BOS: i64 = 1;
const EOS: i64 = 2;

struct EncLayer {
    ln1: Vec<f32>,
    q: Packed,
    k: Packed,
    v: Packed,
    o: Packed,
    ln2: Vec<f32>,
    fc1: Packed,
    fc2: Packed,
}

struct DecLayer {
    ln1: Vec<f32>,
    sq: Packed,
    sk: Packed,
    sv: Packed,
    so: Packed,
    ln2: Vec<f32>,
    cq: Packed,
    ck: Packed,
    cv: Packed,
    co: Packed,
    ln3: Vec<f32>,
    fc1: Packed,
    fc2: Packed,
}

pub struct Moonshine {
    dim: usize,
    heads: usize,
    inter: usize,
    rot: usize,
    theta: f32,
    pub vocab: usize,
    conv1: Packed,
    conv2: Packed,
    conv3: Packed,
    gn_w: Vec<f32>,
    gn_b: Vec<f32>,
    enc: Vec<EncLayer>,
    enc_norm: Vec<f32>,
    embed: Packed,
    dec: Vec<DecLayer>,
    dec_norm: Vec<f32>,
    threads: usize,
}

/// Decoder state: encoder keys/values per layer plus the growing self-attention cache.
pub struct State {
    ck: Vec<Vec<f32>>,
    cv: Vec<Vec<f32>>,
    t_enc: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pos: usize,
}

struct Bundle {
    t: HashMap<String, Tensor>,
    int8: bool,
}

impl Bundle {
    fn take(&mut self, name: &str) -> Res<Tensor> {
        self.t.remove(name).ok_or_else(|| format!("missing tensor {name}"))
    }
    fn vec(&mut self, name: &str) -> Res<Vec<f32>> {
        Ok(self.take(name)?.floats()?.to_vec())
    }
    fn ints(&mut self, name: &str) -> Res<Vec<i64>> {
        Ok(self.take(name)?.ints()?.to_vec())
    }
    fn lin(&mut self, name: &str, bias: bool) -> Res<Packed> {
        let w = self.take(&format!("{name}.w"))?;
        let mut p = Packed::new(w.floats()?.to_vec(), w.shape[0], w.shape[1], 1, self.int8);
        if bias {
            p.bias = Some(Cow::Owned(self.vec(&format!("{name}.b"))?));
        }
        Ok(p)
    }
    fn conv(&mut self, name: &str, bias: bool) -> Res<Packed> {
        let w = self.take(&format!("{name}.w"))?;
        let s = &w.shape;
        let mut p = Packed::new(w.floats()?.to_vec(), s[0], s[1] * s[2], s[2], self.int8);
        if bias {
            p.bias = Some(Cow::Owned(self.vec(&format!("{name}.b"))?));
        }
        Ok(p)
    }
}

fn apply(p: &Packed, x: &[f32], m: usize, threads: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * p.n];
    p.apply(x, m, &mut out, threads);
    out
}

/// LayerNorm without bias, per row of `w.len()` values.
fn ln(x: &[f32], w: &[f32]) -> Vec<f32> {
    let d = w.len();
    let mut out = vec![0f32; x.len()];
    for (row, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + EPS).sqrt();
        for j in 0..d {
            o[j] = (row[j] - mean) * inv * w[j];
        }
    }
    out
}

/// GroupNorm with one group over a time-major [t][c] tensor.
fn group_norm(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let inv = 1.0 / (var + EPS as f64).sqrt();
    let c = w.len();
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((*v as f64 - mean) * inv) as f32 * w[i % c] + b[i % c];
    }
}

/// Strided convolution over a time-major [t][c] tensor via im2col.
fn conv_rows(p: &Packed, x: &[f32], t_in: usize, c: usize, stride: usize, threads: usize) -> (Vec<f32>, usize) {
    let taps = p.taps;
    let t_out = (t_in - taps) / stride + 1;
    let mut cols = vec![0f32; t_out * c * taps];
    for to in 0..t_out {
        for k in 0..taps {
            let src = &x[(to * stride + k) * c..][..c];
            for (ci, &v) in src.iter().enumerate() {
                cols[to * c * taps + ci * taps + k] = v;
            }
        }
    }
    (apply(p, &cols, t_out, threads), t_out)
}

fn add_into(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

pub fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0
}

impl Moonshine {
    pub fn load(items: Vec<(String, Tensor)>, int8: bool, threads: usize) -> Res<Moonshine> {
        let mut b = Bundle { t: items.into_iter().collect(), int8 };
        let cfg = b.ints("cfg")?;
        if cfg.len() < 7 {
            return Err("bad cfg tensor".to_string());
        }
        let [dim, heads, ne, nd, inter, vocab, rot] = [0, 1, 2, 3, 4, 5, 6].map(|i| cfg[i] as usize);
        let theta = b.vec("theta")?[0];
        let (conv1, conv2, conv3) = (b.conv("enc.conv1", false)?, b.conv("enc.conv2", true)?, b.conv("enc.conv3", true)?);
        let (gn_w, gn_b) = (b.vec("enc.gn.w")?, b.vec("enc.gn.b")?);
        let mut enc = Vec::new();
        for i in 0..ne {
            let p = format!("enc.{i}");
            enc.push(EncLayer {
                ln1: b.vec(&format!("{p}.ln1"))?,
                q: b.lin(&format!("{p}.q"), false)?,
                k: b.lin(&format!("{p}.k"), false)?,
                v: b.lin(&format!("{p}.v"), false)?,
                o: b.lin(&format!("{p}.o"), false)?,
                ln2: b.vec(&format!("{p}.ln2"))?,
                fc1: b.lin(&format!("{p}.fc1"), true)?,
                fc2: b.lin(&format!("{p}.fc2"), true)?,
            });
        }
        let enc_norm = b.vec("enc.norm")?;
        let embed = b.lin("dec.embed", false)?;
        let mut dec = Vec::new();
        for i in 0..nd {
            let p = format!("dec.{i}");
            dec.push(DecLayer {
                ln1: b.vec(&format!("{p}.ln1"))?,
                sq: b.lin(&format!("{p}.sq"), false)?,
                sk: b.lin(&format!("{p}.sk"), false)?,
                sv: b.lin(&format!("{p}.sv"), false)?,
                so: b.lin(&format!("{p}.so"), false)?,
                ln2: b.vec(&format!("{p}.ln2"))?,
                cq: b.lin(&format!("{p}.cq"), false)?,
                ck: b.lin(&format!("{p}.ck"), false)?,
                cv: b.lin(&format!("{p}.cv"), false)?,
                co: b.lin(&format!("{p}.co"), false)?,
                ln3: b.vec(&format!("{p}.ln3"))?,
                fc1: b.lin(&format!("{p}.fc1"), true)?,
                fc2: b.lin(&format!("{p}.fc2"), true)?,
            });
        }
        let dec_norm = b.vec("dec.norm")?;
        Ok(Moonshine {
            dim, heads, inter, rot, theta, vocab, conv1, conv2, conv3, gn_w, gn_b, enc, enc_norm, embed, dec, dec_norm,
            threads: threads.max(1),
        })
    }

    /// Writes the already packed (and possibly int8) weights for `Moonshine::read_hpk`.
    pub fn write_hpk(&self, w: &mut Writer) {
        let cfg = [self.dim, self.heads, self.enc.len(), self.dec.len(), self.inter, self.vocab, self.rot];
        w.tensor_i64("cfg", &[7], &cfg.map(|v| v as i64));
        w.vector("theta", &[self.theta]);
        w.packed("enc.conv1", &self.conv1);
        w.packed("enc.conv2", &self.conv2);
        w.packed("enc.conv3", &self.conv3);
        w.vector("enc.gn.w", &self.gn_w);
        w.vector("enc.gn.b", &self.gn_b);
        for (i, l) in self.enc.iter().enumerate() {
            let p = format!("enc.{i}");
            w.vector(&format!("{p}.ln1"), &l.ln1);
            for (n, m) in [("q", &l.q), ("k", &l.k), ("v", &l.v), ("o", &l.o)] {
                w.packed(&format!("{p}.{n}"), m);
            }
            w.vector(&format!("{p}.ln2"), &l.ln2);
            w.packed(&format!("{p}.fc1"), &l.fc1);
            w.packed(&format!("{p}.fc2"), &l.fc2);
        }
        w.vector("enc.norm", &self.enc_norm);
        w.packed("dec.embed", &self.embed);
        for (i, l) in self.dec.iter().enumerate() {
            let p = format!("dec.{i}");
            w.vector(&format!("{p}.ln1"), &l.ln1);
            for (n, m) in [("sq", &l.sq), ("sk", &l.sk), ("sv", &l.sv), ("so", &l.so)] {
                w.packed(&format!("{p}.{n}"), m);
            }
            w.vector(&format!("{p}.ln2"), &l.ln2);
            for (n, m) in [("cq", &l.cq), ("ck", &l.ck), ("cv", &l.cv), ("co", &l.co)] {
                w.packed(&format!("{p}.{n}"), m);
            }
            w.vector(&format!("{p}.ln3"), &l.ln3);
            w.packed(&format!("{p}.fc1"), &l.fc1);
            w.packed(&format!("{p}.fc2"), &l.fc2);
        }
        w.vector("dec.norm", &self.dec_norm);
    }

    /// Loads a file written by `write_hpk`: nothing is converted, weights stay memory-mapped.
    pub fn read_hpk(mut h: Hpk, threads: usize) -> Res<Moonshine> {
        let cfg = h.ints("cfg")?;
        if cfg.len() < 7 {
            return Err("bad cfg tensor".to_string());
        }
        let [dim, heads, ne, nd, inter, vocab, rot] = [0, 1, 2, 3, 4, 5, 6].map(|i| cfg[i] as usize);
        let theta = h.vector("theta")?[0];
        let (conv1, conv2, conv3) = (h.packed("enc.conv1")?, h.packed("enc.conv2")?, h.packed("enc.conv3")?);
        let (gn_w, gn_b) = (h.vector("enc.gn.w")?, h.vector("enc.gn.b")?);
        let mut enc = Vec::new();
        for i in 0..ne {
            let p = format!("enc.{i}");
            enc.push(EncLayer {
                ln1: h.vector(&format!("{p}.ln1"))?,
                q: h.packed(&format!("{p}.q"))?,
                k: h.packed(&format!("{p}.k"))?,
                v: h.packed(&format!("{p}.v"))?,
                o: h.packed(&format!("{p}.o"))?,
                ln2: h.vector(&format!("{p}.ln2"))?,
                fc1: h.packed(&format!("{p}.fc1"))?,
                fc2: h.packed(&format!("{p}.fc2"))?,
            });
        }
        let enc_norm = h.vector("enc.norm")?;
        let embed = h.packed("dec.embed")?;
        let mut dec = Vec::new();
        for i in 0..nd {
            let p = format!("dec.{i}");
            dec.push(DecLayer {
                ln1: h.vector(&format!("{p}.ln1"))?,
                sq: h.packed(&format!("{p}.sq"))?,
                sk: h.packed(&format!("{p}.sk"))?,
                sv: h.packed(&format!("{p}.sv"))?,
                so: h.packed(&format!("{p}.so"))?,
                ln2: h.vector(&format!("{p}.ln2"))?,
                cq: h.packed(&format!("{p}.cq"))?,
                ck: h.packed(&format!("{p}.ck"))?,
                cv: h.packed(&format!("{p}.cv"))?,
                co: h.packed(&format!("{p}.co"))?,
                ln3: h.vector(&format!("{p}.ln3"))?,
                fc1: h.packed(&format!("{p}.fc1"))?,
                fc2: h.packed(&format!("{p}.fc2"))?,
            });
        }
        let dec_norm = h.vector("dec.norm")?;
        Ok(Moonshine {
            dim, heads, inter, rot, theta, vocab, conv1, conv2, conv3, gn_w, gn_b, enc, enc_norm, embed, dec, dec_norm,
            threads: threads.max(1),
        })
    }

    /// Rotates the first `rot` values of every head (interleaved pairs).
    fn rope(&self, x: &mut [f32], first_pos: usize) {
        let hd = self.dim / self.heads;
        let half = self.rot / 2;
        let inv: Vec<f32> = (0..half).map(|i| self.theta.powf(-((2 * i) as f32) / self.rot as f32)).collect();
        for (r, row) in x.chunks_exact_mut(self.dim).enumerate() {
            let pos = (first_pos + r) as f32;
            for h in 0..self.heads {
                let base = h * hd;
                for (i, f) in inv.iter().enumerate() {
                    let (s, c) = (pos * f).sin_cos();
                    let (a, b) = (row[base + 2 * i], row[base + 2 * i + 1]);
                    row[base + 2 * i] = a * c - b * s;
                    row[base + 2 * i + 1] = b * c + a * s;
                }
            }
        }
    }

    /// Multi-head attention without a mask: q [tq][d], k and v [tk][d].
    fn attention(&self, q: &[f32], tq: usize, k: &[f32], v: &[f32], tk: usize, out: &mut [f32]) {
        let (d, h) = (self.dim, self.heads);
        let hd = d / h;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut s = vec![0f32; tk];
        for i in 0..tq {
            for head in 0..h {
                let qi = &q[i * d + head * hd..][..hd];
                for (j, sj) in s.iter_mut().enumerate() {
                    *sj = kernel::dot_f32(qi, &k[j * d + head * hd..][..hd]) * scale;
                }
                let max = s.iter().fold(f32::MIN, |m, &x| m.max(x));
                let mut sum = 0.0;
                for x in s.iter_mut() {
                    *x = (*x - max).exp();
                    sum += *x;
                }
                let o = &mut out[i * d + head * hd..][..hd];
                o.fill(0.0);
                for (j, &p) in s.iter().enumerate() {
                    let vj = &v[j * d + head * hd..][..hd];
                    for (o, &x) in o.iter_mut().zip(vj) {
                        *o += p / sum * x;
                    }
                }
            }
        }
    }

    /// 16 kHz mono audio in -1..1 -> encoder states [t][dim].
    pub fn encode(&self, audio: &[f32]) -> Res<Vec<f32>> {
        if audio.len() < 1023 {
            return Err("audio is too short (at least 1023 samples)".to_string());
        }
        let (d, th) = (self.dim, self.threads);
        let t1 = (audio.len() - 127) / 64 + 1;
        let mut cols = vec![0f32; t1 * 127];
        for i in 0..t1 {
            cols[i * 127..][..127].copy_from_slice(&audio[i * 64..][..127]);
        }
        let mut x = apply(&self.conv1, &cols, t1, th);
        x.iter_mut().for_each(|v| *v = v.tanh());
        group_norm(&mut x, &self.gn_w, &self.gn_b);
        let (mut x, t2) = conv_rows(&self.conv2, &x, t1, d, 3, th);
        kernel::gelu(&mut x);
        let (mut x, t) = conv_rows(&self.conv3, &x, t2, 2 * d, 2, th);
        kernel::gelu(&mut x);
        for l in &self.enc {
            let h = ln(&x, &l.ln1);
            let (mut q, mut k, v) = (apply(&l.q, &h, t, th), apply(&l.k, &h, t, th), apply(&l.v, &h, t, th));
            self.rope(&mut q, 0);
            self.rope(&mut k, 0);
            let mut a = vec![0f32; t * d];
            self.attention(&q, t, &k, &v, t, &mut a);
            add_into(&mut x, &apply(&l.o, &a, t, th));
            let h = ln(&x, &l.ln2);
            let mut f = apply(&l.fc1, &h, t, th);
            kernel::gelu(&mut f);
            add_into(&mut x, &apply(&l.fc2, &f, t, th));
        }
        Ok(ln(&x, &self.enc_norm))
    }

    pub fn start(&self, enc: &[f32]) -> State {
        let t = enc.len() / self.dim;
        let th = self.threads;
        State {
            ck: self.dec.iter().map(|l| apply(&l.ck, enc, t, th)).collect(),
            cv: self.dec.iter().map(|l| apply(&l.cv, enc, t, th)).collect(),
            t_enc: t,
            k: vec![Vec::new(); self.dec.len()],
            v: vec![Vec::new(); self.dec.len()],
            pos: 0,
        }
    }

    /// Feeds one token, returns the logits for the next one.
    pub fn step(&self, st: &mut State, token: i64) -> Res<Vec<f32>> {
        if token < 0 || token as usize >= self.vocab {
            return Err(format!("token {token} is outside the vocabulary"));
        }
        let (d, th) = (self.dim, self.threads);
        let mut x = self.embed.row(token as usize);
        let mut a = vec![0f32; d];
        for (li, l) in self.dec.iter().enumerate() {
            let h = ln(&x, &l.ln1);
            let (mut q, mut k, v) = (apply(&l.sq, &h, 1, th), apply(&l.sk, &h, 1, th), apply(&l.sv, &h, 1, th));
            self.rope(&mut q, st.pos);
            self.rope(&mut k, st.pos);
            st.k[li].extend_from_slice(&k);
            st.v[li].extend_from_slice(&v);
            self.attention(&q, 1, &st.k[li], &st.v[li], st.pos + 1, &mut a);
            add_into(&mut x, &apply(&l.so, &a, 1, th));

            let h = ln(&x, &l.ln2);
            let q = apply(&l.cq, &h, 1, th);
            self.attention(&q, 1, &st.ck[li], &st.cv[li], st.t_enc, &mut a);
            add_into(&mut x, &apply(&l.co, &a, 1, th));

            let h = ln(&x, &l.ln3);
            let f = apply(&l.fc1, &h, 1, th);
            let (val, gate) = f.split_at(self.inter);
            let act: Vec<f32> = val.iter().zip(gate).map(|(&v, &g)| v * (g / (1.0 + (-g).exp()))).collect();
            add_into(&mut x, &apply(&l.fc2, &act, 1, th));
        }
        st.pos += 1;
        let h = ln(&x, &self.dec_norm);
        let mut logits = vec![0f32; self.vocab];
        self.embed.apply(&h, 1, &mut logits, 1);
        Ok(logits)
    }

    /// Greedy decoding; returns token ids without the start and end tokens.
    pub fn transcribe(&self, audio: &[f32], max_tokens: usize) -> Res<Vec<i64>> {
        let enc = self.encode(audio)?;
        let mut st = self.start(&enc);
        let (mut tok, mut out) = (BOS, Vec::new());
        for _ in 0..max_tokens {
            let next = argmax(&self.step(&mut st, tok)?) as i64;
            if next == EOS {
                break;
            }
            out.push(next);
            tok = next;
        }
        Ok(out)
    }
}

fn byte_piece(p: &str) -> Option<u8> {
    if p.len() == 6 && p.starts_with("<0x") && p.ends_with('>') {
        u8::from_str_radix(&p[3..5], 16).ok()
    } else {
        None
    }
}

/// Token ids -> text (SentencePiece-style pieces, byte fallback, specials skipped).
pub fn detokenize(ids: &[i64], vocab: &[String]) -> String {
    let mut bytes = Vec::new();
    for &id in ids {
        let Some(p) = vocab.get(id as usize) else { continue };
        if let Some(b) = byte_piece(p) {
            bytes.push(b);
        } else if p.is_empty() || (p.starts_with('<') && p.ends_with('>')) {
            continue;
        } else {
            bytes.extend(p.replace('\u{2581}', " ").bytes());
        }
    }
    let text = String::from_utf8_lossy(&bytes).into_owned();
    text.strip_prefix(' ').unwrap_or(&text).to_string()
}

/// 16 kHz mono 16-bit PCM WAV -> samples in -1..1.
pub fn read_wav16k(d: &[u8]) -> Res<Vec<f32>> {
    let msg = "need a 16 kHz mono 16-bit WAV (convert with: ffmpeg -i in.wav -ar 16000 -ac 1 out.wav)";
    if d.len() < 12 || &d[..4] != b"RIFF" || &d[8..12] != b"WAVE" {
        return Err(msg.to_string());
    }
    let (mut p, mut fmt, mut data) = (12, None, None);
    while p + 8 <= d.len() {
        let len = u32::from_le_bytes([d[p + 4], d[p + 5], d[p + 6], d[p + 7]]) as usize;
        let body = &d[p + 8..(p + 8 + len).min(d.len())];
        match &d[p..p + 4] {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        p += 8 + len + (len & 1);
    }
    let (fmt, data) = (fmt.ok_or(msg)?, data.ok_or(msg)?);
    if fmt.len() < 16 {
        return Err(msg.to_string());
    }
    let word = |i: usize| u16::from_le_bytes([fmt[i], fmt[i + 1]]);
    let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    if word(0) != 1 || word(2) != 1 || rate != 16000 || word(14) != 16 {
        return Err(msg.to_string());
    }
    Ok(data.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_norm_and_group_norm() {
        let y = ln(&[1.0, 2.0, 3.0, 4.0], &[1.0; 4]);
        assert!(y.iter().sum::<f32>().abs() < 1e-5);
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        group_norm(&mut x, &[1.0, 1.0], &[0.0, 0.0]);
        assert!(x.iter().sum::<f32>().abs() < 1e-4);
    }

    #[test]
    fn detokenizes_pieces_bytes_and_specials() {
        let vocab: Vec<String> = ["<unk>", "<s>", "</s>", "\u{2581}Sannu", ",", "\u{2581}ina", "<0xC9>", "<0x97>", "<<ST_0>>"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(detokenize(&[1, 3, 4, 5, 6, 7, 8, 2], &vocab), "Sannu, ina\u{257}");
    }

    #[test]
    fn wav_reader_checks_format() {
        let ok = crate::speech::wav_bytes(&[0.0, 0.5, -0.5]);
        assert!(read_wav16k(&ok).is_err()); // 22.05 kHz is rejected
        let mut w = ok.clone();
        w[24..28].copy_from_slice(&16000u32.to_le_bytes());
        let s = read_wav16k(&w).unwrap();
        assert_eq!(s.len(), 3);
        assert!((s[1] - 0.5).abs() < 1e-3);
    }
}
