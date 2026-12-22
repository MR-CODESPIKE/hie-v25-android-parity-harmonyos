//! Text and audio glue for the Hausa TTS (VelkroLM/hausa-tts).
//! Mirrors hausa_tts_runtime.py; the three neural networks are not here yet.

pub const SR: u32 = 22050;
pub const N_FFT: usize = 1024;
pub const HOP: usize = 256;
const BINS: usize = N_FFT / 2 + 1;
const TRIM: usize = (N_FFT - HOP) / 2;
pub const BLANK: i64 = 1;
pub const UNK: i64 = 2;
pub const MAX_TOKENS: usize = 1800;
pub const MAX_FRAMES: usize = 2400;
const MAX_FRAMES_PER_TOKEN: f32 = 40.0;

/// Lowercases, joins base letter + combining mark pairs listed in `compose`
/// (base, mark, joined), and collapses whitespace.
pub fn normalize(text: &str, compose: &[(char, char, char)]) -> String {
    let lower: String = text.chars().flat_map(char::to_lowercase).collect();
    let mut out = String::new();
    for word in lower.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        let mut chars: Vec<char> = Vec::new();
        for c in word.chars() {
            if let Some(&prev) = chars.last() {
                if let Some(&(_, _, joined)) = compose.iter().find(|t| t.0 == prev && t.1 == c) {
                    *chars.last_mut().unwrap() = joined;
                    continue;
                }
            }
            chars.push(c);
        }
        out.extend(chars);
    }
    out
}

/// Token ids: blank between every character; unknown characters become UNK.
pub fn encode(text: &str, alphabet: &[char], compose: &[(char, char, char)]) -> Vec<i64> {
    let mut ids = vec![BLANK];
    for c in normalize(text, compose).chars() {
        let id = alphabet.iter().position(|&a| a == c).map_or(UNK, |i| i as i64 + 3);
        ids.push(id);
        ids.push(BLANK);
    }
    ids.truncate(MAX_TOKENS);
    ids
}

/// Token index for every output frame, from the encoder's log-durations.
pub fn expand(log_dur: &[f32], speed: f32) -> Vec<usize> {
    let mut idx = Vec::new();
    for (i, &lw) in log_dur.iter().enumerate() {
        let frames = (lw.exp() * (1.0 / speed)).ceil().min(MAX_FRAMES_PER_TOKEN) as usize;
        idx.extend(std::iter::repeat(i).take(frames));
    }
    idx.truncate(MAX_FRAMES);
    idx
}

/// Sentence chunks of at most `max_chars`, as the Python runtime splits them.
pub fn split_text(text: &str, max_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.trim().chars().collect();
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            let mut j = i;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            let punct = i > 0 && matches!(chars[i - 1], '.' | '!' | '?' | ';');
            if punct || chars[i..j].contains(&'\n') {
                parts.push(std::mem::take(&mut cur));
            } else {
                cur.extend(&chars[i..j]);
            }
            i = j;
        } else {
            cur.push(chars[i]);
            i += 1;
        }
    }
    parts.push(cur);
    let mut out = Vec::new();
    for part in parts {
        let mut p: Vec<char> = part.trim().chars().collect();
        while p.len() > max_chars {
            let cut = p[..max_chars].iter().rposition(|&c| c == ' ').filter(|&c| c > 40).unwrap_or(max_chars);
            let head: String = p[..cut].iter().collect();
            out.push(head.trim().to_string());
            let rest: String = p[cut..].iter().collect();
            p = rest.trim().chars().collect();
        }
        if !p.is_empty() {
            out.push(p.iter().collect());
        }
    }
    out
}

/// Frame count the decoder expects: at least 1, padded up to a multiple of 4.
pub fn padded_frames(frames: usize) -> usize {
    (frames.max(1) + 3) / 4 * 4
}

/// Euler steps from t=0 to t=1. `velocity(x, t, out)` fills `out` with dx.
pub fn euler(
    x: &mut [f32],
    steps: usize,
    mut velocity: impl FnMut(&[f32], f32, &mut [f32]) -> Result<(), String>,
) -> Result<(), String> {
    let mut dx = vec![0f32; x.len()];
    for i in 0..steps {
        let t0 = i as f32 / steps as f32;
        let t1 = (i + 1) as f32 / steps as f32;
        velocity(x, t0, &mut dx)?;
        for (v, d) in x.iter_mut().zip(&dx) {
            *v += (t1 - t0) * d;
        }
    }
    Ok(())
}

/// Gaussian noise (xorshift + Box-Muller). Not identical to NumPy's stream.
pub fn gaussian(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut uniform = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u, v) = (uniform(), uniform());
            ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
        })
        .collect()
}

/// Inverse STFT for the vocoder output (1024-point frames, hop 256, Hann).
pub struct Istft {
    cos: Vec<f32>,
    sin: Vec<f32>,
    window: Vec<f32>,
    rev: Vec<usize>,
}

impl Default for Istft {
    fn default() -> Self {
        Self::new()
    }
}

impl Istft {
    pub fn new() -> Self {
        let tau = std::f64::consts::TAU;
        let angle = |j: usize| tau * j as f64 / N_FFT as f64;
        let bits = N_FFT.trailing_zeros();
        Istft {
            cos: (0..N_FFT / 2).map(|j| angle(j).cos() as f32).collect(),
            sin: (0..N_FFT / 2).map(|j| angle(j).sin() as f32).collect(),
            window: (0..N_FFT).map(|n| (0.5 - 0.5 * angle(n).cos()) as f32).collect(),
            rev: (0..N_FFT).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect(),
        }
    }

    fn fft(&self, re: &mut [f32], im: &mut [f32]) {
        for i in 0..N_FFT {
            let j = self.rev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= N_FFT {
            let step = N_FFT / len;
            for start in (0..N_FFT).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = (self.cos[k * step], -self.sin[k * step]);
                    let (a, b) = (start + k, start + k + len / 2);
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len <<= 1;
        }
    }

    /// `real` and `imag` are [513 bins][frames] row-major, as the vocoder
    /// emits them. Returns frames * 256 samples.
    pub fn run(&self, real: &[f32], imag: &[f32], frames: usize) -> Vec<f32> {
        assert!(frames > 0 && real.len() == BINS * frames && imag.len() == real.len());
        let total = (frames - 1) * HOP + N_FFT;
        let mut y = vec![0f32; total];
        let mut env = vec![0f32; total];
        let mut re = vec![0f32; N_FFT];
        let mut im = vec![0f32; N_FFT];
        for t in 0..frames {
            for k in 0..BINS {
                let r = real[k * frames + t];
                let i = if k == 0 || k == N_FFT / 2 { 0.0 } else { imag[k * frames + t] };
                re[k] = r;
                im[k] = -i; // forward FFT of the conjugate gives the inverse
                if k > 0 && k < N_FFT / 2 {
                    re[N_FFT - k] = r;
                    im[N_FFT - k] = i;
                }
            }
            self.fft(&mut re, &mut im);
            for n in 0..N_FFT {
                let w = self.window[n];
                y[t * HOP + n] += re[n] / N_FFT as f32 * w;
                env[t * HOP + n] += w * w;
            }
        }
        (TRIM..total - TRIM).map(|i| y[i] / env[i]).collect()
    }
}

/// 16-bit mono PCM WAV file bytes.
pub fn wav_bytes(samples: &[f32]) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend(b"RIFF");
    out.extend((36 + data_len).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes()); // PCM
    out.extend(1u16.to_le_bytes()); // mono
    out.extend(SR.to_le_bytes());
    out.extend((SR * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(data_len.to_le_bytes());
    for s in samples {
        out.extend(((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn istft_single_frame_matches_naive_dft() {
        let seed = gaussian(7, 2 * BINS);
        let (real, imag) = seed.split_at(BINS);
        let got = Istft::new().run(real, imag, 1);
        assert_eq!(got.len(), HOP);
        let window = |n: usize| 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / N_FFT as f64).cos();
        for (j, &g) in got.iter().enumerate() {
            let n = TRIM + j;
            let mut sum = real[0] as f64;
            for k in 1..N_FFT / 2 {
                let a = std::f64::consts::TAU * (k * n) as f64 / N_FFT as f64;
                sum += 2.0 * (real[k] as f64 * a.cos() - imag[k] as f64 * a.sin());
            }
            let a = std::f64::consts::PI * n as f64;
            sum += real[N_FFT / 2] as f64 * a.cos();
            let want = sum / N_FFT as f64 * window(n) / (window(n) * window(n));
            assert!((g as f64 - want).abs() < 1e-3 * want.abs().max(1.0), "{j}: {g} vs {want}");
        }
    }

    #[test]
    fn encodes_with_blanks_and_unknowns() {
        let alphabet = ['a', 'b', '\u{e1}'];
        let compose = [('a', '\u{301}', '\u{e1}')];
        assert_eq!(encode("A  b", &alphabet, &[]), [1, 3, 1, 2, 1, 4, 1]);
        assert_eq!(encode("a\u{301}", &alphabet, &compose), [1, 5, 1]);
    }

    #[test]
    fn durations_expand_and_pad() {
        assert_eq!(expand(&[0.5, -1.0], 1.0), [0, 0, 1]);
        assert_eq!(padded_frames(0), 4);
        assert_eq!(padded_frames(5), 8);
    }

    #[test]
    fn euler_integrates_constant_velocity() {
        let mut x = vec![0f32; 3];
        euler(&mut x, 4, |_, _, dx| Ok(dx.fill(1.0))).unwrap();
        assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn splits_sentences_and_long_text() {
        assert_eq!(split_text("Sannu. Yaya kake?\nLafiya lau", 220), ["Sannu.", "Yaya kake?", "Lafiya lau"]);
        let long = "kalma ".repeat(60);
        let parts = split_text(&long, 100);
        assert!(parts.len() >= 3 && parts.iter().all(|p| p.chars().count() <= 100));
    }

    #[test]
    fn wav_has_header_and_pcm() {
        let w = wav_bytes(&[0.0, 1.0, -1.0]);
        assert_eq!(&w[..4], b"RIFF");
        assert_eq!(w.len(), 44 + 6);
        assert_eq!(i16::from_le_bytes([w[46], w[47]]), 32767);
    }
}
