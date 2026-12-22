//! Llama-style causal language model, native: RMSNorm, rotary attention with grouped
//! key/value heads, SwiGLU, key/value cache, int8 or f32 weights. Weights come from
//! tools/llama_convert.py (or a packed .hpk made by `pack llm`).
use crate::{
    asr::argmax,
    fast::Packed,
    hpk::{Hpk, Writer},
    kernel,
    tensor::*,
};
use std::collections::{HashMap, HashSet};

const MAX_CONTEXT: usize = 1024;

struct Layer {
    attn_norm: Vec<f32>,
    q: Packed,
    k: Packed,
    v: Packed,
    o: Packed,
    mlp_norm: Vec<f32>,
    gate: Packed,
    up: Packed,
    down: Packed,
}

pub struct Llama {
    dim: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
    pub vocab: usize,
    theta: f32,
    eps: f32,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    embed: Packed,
    threads: usize,
}

pub struct LlmState {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub pos: usize,
}

fn apply(p: &Packed, x: &[f32], m: usize, threads: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * p.n];
    p.apply(x, m, &mut out, threads);
    out
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    let mut out = vec![0f32; x.len()];
    for (row, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for j in 0..d {
            o[j] = row[j] * inv * w[j];
        }
    }
    out
}

fn add_into(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

struct Src {
    t: HashMap<String, Tensor>,
    int8: bool,
}

impl Src {
    fn take(&mut self, name: &str) -> Res<Tensor> {
        self.t.remove(name).ok_or_else(|| format!("missing tensor {name}"))
    }
    fn vec(&mut self, name: &str) -> Res<Vec<f32>> {
        Ok(self.take(name)?.floats()?.to_vec())
    }
    fn lin(&mut self, name: &str) -> Res<Packed> {
        let w = self.take(&format!("{name}.w"))?;
        Ok(Packed::new(w.floats()?.to_vec(), w.shape[0], w.shape[1], 1, self.int8))
    }
}

impl Llama {
    pub fn load(items: Vec<(String, Tensor)>, int8: bool, threads: usize) -> Res<Llama> {
        let mut s = Src { t: items.into_iter().collect(), int8 };
        let cfg = s.take("cfg")?.ints()?.to_vec();
        let f = s.vec("fcfg")?;
        if cfg.len() < 7 || f.len() < 2 {
            return Err("bad cfg tensor".to_string());
        }
        let [dim, heads, kv_heads, n, inter, vocab, head_dim] = [0, 1, 2, 3, 4, 5, 6].map(|i| cfg[i] as usize);
        let mut layers = Vec::new();
        for i in 0..n {
            let p = format!("l.{i}");
            layers.push(Layer {
                attn_norm: s.vec(&format!("{p}.attn_norm"))?,
                q: s.lin(&format!("{p}.q"))?,
                k: s.lin(&format!("{p}.k"))?,
                v: s.lin(&format!("{p}.v"))?,
                o: s.lin(&format!("{p}.o"))?,
                mlp_norm: s.vec(&format!("{p}.mlp_norm"))?,
                gate: s.lin(&format!("{p}.gate"))?,
                up: s.lin(&format!("{p}.up"))?,
                down: s.lin(&format!("{p}.down"))?,
            });
        }
        let norm = s.vec("norm")?;
        let embed = s.lin("embed")?;
        Ok(Llama { dim, heads, kv_heads, head_dim, inter, vocab, theta: f[0], eps: f[1], layers, norm, embed, threads: threads.max(1) })
    }

    pub fn write_hpk(&self, w: &mut Writer) {
        let cfg = [self.dim, self.heads, self.kv_heads, self.layers.len(), self.inter, self.vocab, self.head_dim];
        w.tensor_i64("cfg", &[7], &cfg.map(|v| v as i64));
        w.vector("fcfg", &[self.theta, self.eps]);
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("l.{i}");
            w.vector(&format!("{p}.attn_norm"), &l.attn_norm);
            for (n, m) in [("q", &l.q), ("k", &l.k), ("v", &l.v), ("o", &l.o)] {
                w.packed(&format!("{p}.{n}"), m);
            }
            w.vector(&format!("{p}.mlp_norm"), &l.mlp_norm);
            for (n, m) in [("gate", &l.gate), ("up", &l.up), ("down", &l.down)] {
                w.packed(&format!("{p}.{n}"), m);
            }
        }
        w.vector("norm", &self.norm);
        w.packed("embed", &self.embed);
    }

    pub fn read_hpk(mut h: Hpk, threads: usize) -> Res<Llama> {
        let cfg = h.ints("cfg")?;
        let f = h.vector("fcfg")?;
        if cfg.len() < 7 || f.len() < 2 {
            return Err("bad cfg tensor".to_string());
        }
        let [dim, heads, kv_heads, n, inter, vocab, head_dim] = [0, 1, 2, 3, 4, 5, 6].map(|i| cfg[i] as usize);
        let mut layers = Vec::new();
        for i in 0..n {
            let p = format!("l.{i}");
            layers.push(Layer {
                attn_norm: h.vector(&format!("{p}.attn_norm"))?,
                q: h.packed(&format!("{p}.q"))?,
                k: h.packed(&format!("{p}.k"))?,
                v: h.packed(&format!("{p}.v"))?,
                o: h.packed(&format!("{p}.o"))?,
                mlp_norm: h.vector(&format!("{p}.mlp_norm"))?,
                gate: h.packed(&format!("{p}.gate"))?,
                up: h.packed(&format!("{p}.up"))?,
                down: h.packed(&format!("{p}.down"))?,
            });
        }
        let norm = h.vector("norm")?;
        let embed = h.packed("embed")?;
        Ok(Llama { dim, heads, kv_heads, head_dim, inter, vocab, theta: f[0], eps: f[1], layers, norm, embed, threads: threads.max(1) })
    }

    pub fn new_state(&self) -> LlmState {
        LlmState { k: vec![Vec::new(); self.layers.len()], v: vec![Vec::new(); self.layers.len()], pos: 0 }
    }

    /// Rotates halves of every head (Llama style) for rows of `nheads * head_dim` values.
    fn rope(&self, x: &mut [f32], nheads: usize, first_pos: usize) {
        let (hd, half) = (self.head_dim, self.head_dim / 2);
        let inv: Vec<f32> = (0..half).map(|i| self.theta.powf(-((2 * i) as f32) / hd as f32)).collect();
        for (r, row) in x.chunks_exact_mut(nheads * hd).enumerate() {
            let pos = (first_pos + r) as f32;
            for h in 0..nheads {
                let b = h * hd;
                for (i, f) in inv.iter().enumerate() {
                    let (s, c) = (pos * f).sin_cos();
                    let (a, bv) = (row[b + i], row[b + half + i]);
                    row[b + i] = a * c - bv * s;
                    row[b + half + i] = bv * c + a * s;
                }
            }
        }
    }

    /// Causal attention for `t` new rows whose first position is `pos0`.
    fn attend(&self, q: &[f32], t: usize, kc: &[f32], vc: &[f32], pos0: usize, out: &mut [f32]) {
        let (hd, d) = (self.head_dim, self.dim);
        let (kvd, groups) = (self.kv_heads * hd, self.heads / self.kv_heads);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut s = vec![0f32; pos0 + t];
        for i in 0..t {
            let len = pos0 + i + 1;
            for h in 0..self.heads {
                let kvh = h / groups;
                let qi = &q[i * d + h * hd..][..hd];
                for j in 0..len {
                    s[j] = kernel::dot_f32(qi, &kc[j * kvd + kvh * hd..][..hd]) * scale;
                }
                let max = s[..len].iter().fold(f32::MIN, |m, &x| m.max(x));
                let mut sum = 0.0;
                for x in s[..len].iter_mut() {
                    *x = (*x - max).exp();
                    sum += *x;
                }
                let o = &mut out[i * d + h * hd..][..hd];
                o.fill(0.0);
                for j in 0..len {
                    let p = s[j] / sum;
                    for (o, &v) in o.iter_mut().zip(&vc[j * kvd + kvh * hd..][..hd]) {
                        *o += p * v;
                    }
                }
            }
        }
    }

    /// Feeds `tokens` (a whole prompt, or one new token) and returns the logits after the last one.
    pub fn forward(&self, st: &mut LlmState, tokens: &[u32]) -> Res<Vec<f32>> {
        let (d, th, t) = (self.dim, self.threads, tokens.len());
        if t == 0 || st.pos + t > MAX_CONTEXT {
            return Err("empty input or context is full".to_string());
        }
        let mut x = vec![0f32; t * d];
        for (i, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.vocab {
                return Err(format!("token {tok} is outside the vocabulary"));
            }
            x[i * d..(i + 1) * d].copy_from_slice(&self.embed.row(tok as usize));
        }
        for (li, l) in self.layers.iter().enumerate() {
            let h = rms(&x, &l.attn_norm, self.eps);
            let (mut q, mut k, v) = (apply(&l.q, &h, t, th), apply(&l.k, &h, t, th), apply(&l.v, &h, t, th));
            self.rope(&mut q, self.heads, st.pos);
            self.rope(&mut k, self.kv_heads, st.pos);
            st.k[li].extend_from_slice(&k);
            st.v[li].extend_from_slice(&v);
            let mut a = vec![0f32; t * d];
            self.attend(&q, t, &st.k[li], &st.v[li], st.pos, &mut a);
            add_into(&mut x, &apply(&l.o, &a, t, th));

            let h = rms(&x, &l.mlp_norm, self.eps);
            let (g, u) = (apply(&l.gate, &h, t, th), apply(&l.up, &h, t, th));
            let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
            add_into(&mut x, &apply(&l.down, &act, t, th));
        }
        st.pos += t;
        let last = rms(&x[(t - 1) * d..], &self.norm, self.eps);
        let mut logits = vec![0f32; self.vocab];
        self.embed.apply(&last, 1, &mut logits, th);
        Ok(logits)
    }

    /// Greedy generation with a repetition penalty (as in Hugging Face `generate`).
    /// `on_token` is called with every new id; return false from it to stop early.
    pub fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        end: u32,
        penalty: f32,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Res<Vec<u32>> {
        let mut st = self.new_state();
        let mut seen: HashSet<u32> = prompt.iter().copied().collect();
        let mut logits = self.forward(&mut st, prompt)?;
        let mut out = Vec::new();
        for _ in 0..max_new {
            if penalty != 1.0 {
                for &id in &seen {
                    let l = &mut logits[id as usize];
                    *l = if *l > 0.0 { *l / penalty } else { *l * penalty };
                }
            }
            let next = argmax(&logits) as u32;
            if next == end {
                break;
            }
            out.push(next);
            seen.insert(next);
            if !on_token(next) || st.pos + 1 >= MAX_CONTEXT {
                break;
            }
            logits = self.forward(&mut st, &[next])?;
        }
        Ok(out)
    }
}
