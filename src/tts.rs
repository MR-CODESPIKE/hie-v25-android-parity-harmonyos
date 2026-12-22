//! Text -> acoustic encoder -> denoising decoder -> vocoder -> audio.
//! Mirrors hausa_tts_runtime.py from VelkroLM/hausa-tts.
use crate::{
    hpk::Hpk,
    onnx::{Graph, Run},
    speech::*,
    tensor::*,
};
use std::{collections::HashMap, fs, path::Path, rc::Rc, time::Instant};

const MELS: usize = 80;

/// Which networks use int8 weights, and how many threads the heavy
/// operators may use.
#[derive(Clone, Copy)]
pub struct Options {
    pub int8: [bool; 3], // encoder, decoder, vocoder
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { int8: [false; 3], threads: 1 }
    }
}

pub struct Tts {
    enc: Graph,
    dec: Graph,
    voc: Graph,
    istft: Istft,
    alphabet: Vec<char>,
    compose: Vec<(char, char, char)>,
    pub default_speaker: i64,
}

#[derive(Default)]
pub struct Stats {
    pub encoder: f64,
    pub decoder: f64,
    pub vocoder: f64,
    pub istft: f64,
    /// seconds per ONNX operator type, over all networks
    pub ops: HashMap<String, f64>,
}

impl Stats {
    fn add(&mut self, run: &Run) {
        for (op, secs, _) in &run.times {
            *self.ops.entry(op.clone()).or_default() += secs;
        }
    }
}

fn graph(dir: &Path, name: &str, int8: bool, threads: usize) -> Res<Graph> {
    let pack = dir.join(name.replace(".onnx", ".hpk"));
    if pack.exists() {
        // pre-packed by `pack onnx`: int8 or f32 was decided at packing time
        let mut h = Hpk::open(pack.to_str().ok_or("bad path")?)?;
        return Graph::load_packed(&mut h, threads);
    }
    let bytes = fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
    let mut g = Graph::load(&bytes, dir)?;
    g.prepare(int8, threads);
    Ok(g)
}

fn output(run: &Run, name: &str) -> Res<Rc<Tensor>> {
    run.outputs.get(name).cloned().ok_or_else(|| format!("missing output {name}"))
}

impl Tts {
    /// `dir` holds the three .onnx files (with their .data files) and tts.cfg.
    pub fn load(dir: &Path, opts: Options) -> Res<Tts> {
        let cfg = fs::read_to_string(dir.join("tts.cfg"))
            .map_err(|e| format!("tts.cfg: {e} (create it with tools/tts_config.py)"))?;
        let (mut alphabet, mut compose, mut default_speaker) = (Vec::new(), Vec::new(), 0);
        for line in cfg.lines() {
            match line.split_once('\t') {
                Some(("default_speaker", v)) => default_speaker = v.trim().parse().map_err(|_| "bad speaker")?,
                Some(("chars", v)) => alphabet = v.chars().collect(),
                Some(("compose", v)) => {
                    let c: Vec<char> = v.chars().collect();
                    compose = c.chunks_exact(3).map(|t| (t[0], t[1], t[2])).collect();
                }
                _ => {}
            }
        }
        if alphabet.is_empty() {
            return Err("tts.cfg has no characters".to_string());
        }
        Ok(Tts {
            enc: graph(dir, "acoustic_encoder.onnx", opts.int8[0], opts.threads)?,
            dec: graph(dir, "acoustic_decoder.onnx", opts.int8[1], opts.threads)?,
            voc: graph(dir, "vocoder.onnx", opts.int8[2], opts.threads)?,
            istft: Istft::new(),
            alphabet,
            compose,
            default_speaker,
        })
    }

    /// Returns 22.05 kHz mono samples in -1..1.
    pub fn synth(
        &self,
        text: &str,
        speaker: i64,
        steps: usize,
        speed: f32,
        seed: u64,
        stats: &mut Stats,
    ) -> Res<Vec<f32>> {
        let mut out: Vec<f32> = Vec::new();
        for chunk in split_text(text, 220) {
            if normalize(&chunk, &self.compose).is_empty() {
                continue;
            }
            let wav = self.chunk(&chunk, speaker, steps, speed, seed, stats)?;
            if !out.is_empty() {
                out.extend(std::iter::repeat(0.0).take(SR as usize * 18 / 100));
            }
            out.extend(wav);
        }
        out.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0));
        Ok(out)
    }

    fn chunk(&self, text: &str, speaker: i64, steps: usize, speed: f32, seed: u64, stats: &mut Stats) -> Res<Vec<f32>> {
        let ids = encode(text, &self.alphabet, &self.compose);
        let start = Instant::now();
        let enc = self.enc.run(
            vec![
                ("x".to_string(), Tensor::i(vec![1, ids.len()], ids)),
                ("spk".to_string(), Tensor::i(vec![1], vec![speaker])),
            ],
            &[],
        )?;
        stats.add(&enc);
        let (mu, logw, s) = (output(&enc, "mu")?, output(&enc, "logw")?, output(&enc, "s")?);
        let (mu_v, tx) = (mu.floats()?, logw.len());
        let idx = expand(logw.floats()?, speed);
        let y_len = idx.len().max(1);
        let ty = padded_frames(y_len);
        let mut mu_y = vec![0f32; MELS * ty];
        for m in 0..MELS {
            for (f, &i) in idx.iter().enumerate() {
                mu_y[m * ty + f] = mu_v[m * tx + i];
            }
        }
        let mut mask = vec![0f32; ty];
        mask[..y_len].fill(1.0);
        stats.encoder += start.elapsed().as_secs_f64();

        let start = Instant::now();
        let (mu_t, mask_t) = (Tensor::f(vec![1, MELS, ty], mu_y), Tensor::f(vec![1, 1, ty], mask));
        let mut x = gaussian(seed, MELS * ty);
        x.iter_mut().for_each(|v| *v *= 0.667);
        euler(&mut x, steps, |x, t, dx| {
            let feeds = vec![
                ("x".to_string(), Tensor::f(vec![1, MELS, ty], x.to_vec())),
                ("mask".to_string(), mask_t.clone()),
                ("mu".to_string(), mu_t.clone()),
                ("t".to_string(), Tensor::f(vec![1], vec![t])),
                ("spk".to_string(), (*s).clone()),
            ];
            let run = self.dec.run(feeds, &[])?;
            stats.add(&run);
            dx.copy_from_slice(output(&run, "dx")?.floats()?);
            Ok(())
        })?;
        let mut mel = vec![0f32; MELS * y_len];
        for m in 0..MELS {
            mel[m * y_len..(m + 1) * y_len].copy_from_slice(&x[m * ty..m * ty + y_len]);
        }
        stats.decoder += start.elapsed().as_secs_f64();

        let start = Instant::now();
        let voc = self.voc.run(vec![("mel".to_string(), Tensor::f(vec![1, MELS, y_len], mel))], &[])?;
        stats.add(&voc);
        stats.vocoder += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let (real, imag) = (output(&voc, "real")?, output(&voc, "imag")?);
        let wav = self.istft.run(real.floats()?, imag.floats()?, y_len);
        stats.istft += start.elapsed().as_secs_f64();
        Ok(wav)
    }
}
