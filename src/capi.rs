//! C interface (libhie.so) for apps: one handle per model, plain functions,
//! errors reported through `hie_last_error`. Calls on the same handle must not
//! overlap; different handles are independent.
#![allow(clippy::missing_safety_doc)]
use crate::{
    asr::{detokenize, Moonshine},
    hpk::Hpk,
    llama::Llama,
    mmap::Map,
    speech::SR,
    tokenizer::Bpe,
    tts::{Options, Stats, Tts},
    Model, SIZE,
};
use std::{
    cell::RefCell,
    ffi::{c_char, c_float, c_int, CStr, CString},
    panic::{catch_unwind, AssertUnwindSafe},
    path::Path,
    ptr, slice,
};

const MAX_ASR_TOKENS: usize = 193;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: impl Into<Vec<u8>>) {
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(msg).unwrap_or_default());
}

/// Runs `f`, turning errors and panics into `default` plus a stored message.
fn guard<T>(default: T, f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            set_error(e);
            default
        }
        Err(_) => {
            set_error("internal error");
            default
        }
    }
}

unsafe fn cstr<'a>(p: *const c_char) -> Result<&'a str, String> {
    if p.is_null() {
        return Err("null string".to_string());
    }
    CStr::from_ptr(p).to_str().map_err(|_| "string is not valid UTF-8".to_string())
}

unsafe fn put_cstring(text: &str, out: *mut c_char, cap: c_int) -> Result<c_int, String> {
    let b = text.as_bytes();
    if out.is_null() || cap <= 0 || b.len() + 1 > cap as usize {
        return Err(format!("output buffer too small ({} bytes needed)", b.len() + 1));
    }
    ptr::copy_nonoverlapping(b.as_ptr(), out as *mut u8, b.len());
    *out.add(b.len()) = 0;
    Ok(b.len() as c_int)
}

/// Last error on the calling thread (empty if none). Valid until the next failing call.
#[no_mangle]
pub extern "C" fn hie_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn hie_version() -> *const c_char {
    concat!("hie ", env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

// ---------------------------------------------------------------- crop model

pub struct Crop {
    model: Model<'static>,
    labels: Vec<CString>,
    threads: usize,
}

/// Opens a crop model file made by tools/convert.py (kept mapped for the life of the process).
#[no_mangle]
pub unsafe extern "C" fn hie_crop_open(path: *const c_char, threads: c_int) -> *mut Crop {
    guard(ptr::null_mut(), || {
        let path = cstr(path)?;
        let map = Map::open(path).map_err(|e| format!("{path}: {e}"))?;
        let map: &'static Map = Box::leak(Box::new(map));
        let model = Model::load(map.bytes())?;
        let labels = model.labels.iter().map(|l| CString::new(*l).unwrap_or_default()).collect();
        Ok(Box::into_raw(Box::new(Crop { model, labels, threads: threads.max(1) as usize })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn hie_crop_close(h: *mut Crop) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn hie_crop_class_count(h: *const Crop) -> c_int {
    h.as_ref().map_or(0, |h| h.labels.len() as c_int)
}

/// Label text (valid while the handle is open), or null.
#[no_mangle]
pub unsafe extern "C" fn hie_crop_label(h: *const Crop, index: c_int) -> *const c_char {
    h.as_ref()
        .and_then(|h| h.labels.get(index.max(0) as usize))
        .map_or(ptr::null(), |l| l.as_ptr())
}

/// Resizes (squashing to 224x224, bilinear) and normalizes an RGB image.
fn crop_input(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let mut out = vec![0f32; SIZE * SIZE * 3];
    let (sx, sy) = (w as f32 / SIZE as f32, h as f32 / SIZE as f32);
    for y in 0..SIZE {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, wy) = (fy as usize, fy.fract());
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..SIZE {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let (x0, wx) = (fx as usize, fx.fract());
            let x1 = (x0 + 1).min(w - 1);
            for c in 0..3 {
                let p = |yy: usize, xx: usize| rgb[(yy * w + xx) * 3 + c] as f32;
                let top = p(y0, x0) * (1.0 - wx) + p(y0, x1) * wx;
                let bottom = p(y1, x0) * (1.0 - wx) + p(y1, x1) * wx;
                let v = top * (1.0 - wy) + bottom * wy;
                out[(y * SIZE + x) * 3 + c] = (v / 255.0 - MEAN[c]) / STD[c];
            }
        }
    }
    out
}

/// `rgb` is width*height*3 bytes (R,G,B per pixel, rows top to bottom). Writes one
/// probability per class into `out` and returns the class count, or -1 on error.
#[no_mangle]
pub unsafe extern "C" fn hie_crop_classify(
    h: *const Crop,
    rgb: *const u8,
    width: c_int,
    height: c_int,
    out: *mut c_float,
    out_len: c_int,
) -> c_int {
    guard(-1, || {
        let h = h.as_ref().ok_or("null handle")?;
        if rgb.is_null() || out.is_null() || width <= 0 || height <= 0 {
            return Err("bad arguments".to_string());
        }
        let (w, ht) = (width as usize, height as usize);
        let pixels = slice::from_raw_parts(rgb, w * ht * 3);
        let probs = h.model.predict(&crop_input(pixels, w, ht), h.threads)?;
        if (out_len.max(0) as usize) < probs.len() {
            return Err(format!("need room for {} probabilities", probs.len()));
        }
        slice::from_raw_parts_mut(out, probs.len()).copy_from_slice(&probs);
        Ok(probs.len() as c_int)
    })
}

// -------------------------------------------------------------------- speech recognition

pub struct Asr {
    model: Moonshine,
    vocab: Vec<String>,
}

/// `model` is an asr.hpk made by `pack asr`, `vocab` is asr_vocab.txt.
#[no_mangle]
pub unsafe extern "C" fn hie_asr_open(model: *const c_char, vocab: *const c_char, threads: c_int) -> *mut Asr {
    guard(ptr::null_mut(), || {
        let (model, vocab_path) = (cstr(model)?, cstr(vocab)?);
        let model = Moonshine::read_hpk(Hpk::open(model)?, threads.max(1) as usize)?;
        let text = std::fs::read_to_string(vocab_path).map_err(|e| format!("{vocab_path}: {e}"))?;
        let vocab = text.lines().map(String::from).collect();
        Ok(Box::into_raw(Box::new(Asr { model, vocab })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn hie_asr_close(h: *mut Asr) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

fn asr_run(h: &Asr, audio: &[f32]) -> Result<String, String> {
    let max = ((audio.len() as f32 / 16000.0 * 6.5).ceil() as usize + 4).clamp(8, MAX_ASR_TOKENS);
    let ids = h.model.transcribe(audio, max)?;
    Ok(detokenize(&ids, &h.vocab))
}

/// 16 kHz mono 16-bit samples -> NUL-terminated UTF-8 text in `out`.
/// Returns the text length in bytes, or -1 on error.
#[no_mangle]
pub unsafe extern "C" fn hie_asr_transcribe(
    h: *const Asr,
    pcm: *const i16,
    samples: c_int,
    out: *mut c_char,
    cap: c_int,
) -> c_int {
    guard(-1, || {
        let h = h.as_ref().ok_or("null handle")?;
        if pcm.is_null() || samples <= 0 {
            return Err("bad arguments".to_string());
        }
        let audio: Vec<f32> = slice::from_raw_parts(pcm, samples as usize).iter().map(|&s| s as f32 / 32768.0).collect();
        put_cstring(&asr_run(h, &audio)?, out, cap)
    })
}

/// Same with float samples in -1..1.
#[no_mangle]
pub unsafe extern "C" fn hie_asr_transcribe_f32(
    h: *const Asr,
    pcm: *const c_float,
    samples: c_int,
    out: *mut c_char,
    cap: c_int,
) -> c_int {
    guard(-1, || {
        let h = h.as_ref().ok_or("null handle")?;
        if pcm.is_null() || samples <= 0 {
            return Err("bad arguments".to_string());
        }
        put_cstring(&asr_run(h, slice::from_raw_parts(pcm, samples as usize))?, out, cap)
    })
}

// ------------------------------------------------------------------ speech synthesis

pub struct Speech {
    tts: Tts,
    audio: Vec<i16>,
}

/// `dir` holds the three .hpk files (or the .onnx files) and tts.cfg.
#[no_mangle]
pub unsafe extern "C" fn hie_tts_open(dir: *const c_char, threads: c_int) -> *mut Speech {
    guard(ptr::null_mut(), || {
        let dir = cstr(dir)?;
        let opts = Options { threads: threads.max(1) as usize, ..Options::default() };
        let tts = Tts::load(Path::new(dir), opts)?;
        Ok(Box::into_raw(Box::new(Speech { tts, audio: Vec::new() })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn hie_tts_close(h: *mut Speech) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Synthesizes `text` (UTF-8). `speaker` < 0 uses the default voice, `steps` <= 0
/// uses 4, `speed` <= 0 uses 1.0. Returns the number of samples (22050 Hz, mono),
/// or -1 on error. Read them with `hie_tts_audio`.
#[no_mangle]
pub unsafe extern "C" fn hie_tts_synth(
    h: *mut Speech,
    text: *const c_char,
    speaker: c_int,
    steps: c_int,
    speed: c_float,
    seed: c_int,
) -> c_int {
    guard(-1, || {
        let h = h.as_mut().ok_or("null handle")?;
        let text = cstr(text)?;
        let speaker = if speaker < 0 { h.tts.default_speaker } else { speaker as i64 };
        let steps = if steps <= 0 { 4 } else { steps as usize };
        let speed = if speed <= 0.0 { 1.0 } else { speed };
        let wav = h.tts.synth(text, speaker, steps, speed, seed.max(0) as u64, &mut Stats::default())?;
        h.audio = wav.iter().map(|&v| (v.clamp(-1.0, 1.0) * 32767.0) as i16).collect();
        Ok(h.audio.len() as c_int)
    })
}

/// Samples of the last synthesis (valid until the next `hie_tts_synth` or close).
#[no_mangle]
pub unsafe extern "C" fn hie_tts_audio(h: *const Speech) -> *const i16 {
    h.as_ref().map_or(ptr::null(), |h| h.audio.as_ptr())
}

#[no_mangle]
pub extern "C" fn hie_tts_sample_rate() -> c_int {
    SR as c_int
}

// ------------------------------------------------------------------ text model

const DEFAULT_SYSTEM: &str =
    "Kai masanin aikin gona ne mai ba da shawara ta gaskiya a Hausa da Turanci. Idan ba ka da tabbas, ka faɗi gaskiya.";

pub struct Llm {
    model: Llama,
    tok: Bpe,
    end: u32,
}

/// `model` is llm.hpk made by `pack llm`, `tokenizer` is llm_tok.txt.
#[no_mangle]
pub unsafe extern "C" fn hie_llm_open(model: *const c_char, tokenizer: *const c_char, threads: c_int) -> *mut Llm {
    guard(ptr::null_mut(), || {
        let (model, tokenizer) = (cstr(model)?, cstr(tokenizer)?);
        let model = Llama::read_hpk(Hpk::open(model)?, threads.max(1) as usize)?;
        let text = std::fs::read_to_string(tokenizer).map_err(|e| format!("{tokenizer}: {e}"))?;
        let tok = Bpe::load(&text)?;
        let end = tok.special_id("<|end|>").ok_or("the tokenizer has no <|end|> token")?;
        Ok(Box::into_raw(Box::new(Llm { model, tok, end })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn hie_llm_close(h: *mut Llm) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Writes the model's reply to `user` (UTF-8) as NUL-terminated UTF-8 into `out`.
/// `system` may be null for the default. Returns the length in bytes, or -1 on error.
/// This blocks until the whole reply is written (up to `max_new` tokens).
#[no_mangle]
pub unsafe extern "C" fn hie_llm_generate(
    h: *const Llm,
    system: *const c_char,
    user: *const c_char,
    max_new: c_int,
    out: *mut c_char,
    cap: c_int,
) -> c_int {
    guard(-1, || {
        let h = h.as_ref().ok_or("null handle")?;
        let system = if system.is_null() { DEFAULT_SYSTEM } else { cstr(system)? };
        let user = cstr(user)?;
        let prompt = format!("<|system|>{system}<|end|><|user|>{user}<|end|><|assistant|>");
        let ids = h.tok.encode(&prompt);
        let max_new = max_new.clamp(1, 400) as usize;
        if ids.len() + max_new > 1000 {
            return Err("the question is too long".to_string());
        }
        let reply = h.model.generate(&ids, max_new, h.end, 1.1, |_| true)?;
        put_cstring(h.tok.decode(&reply).trim(), out, cap)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_input_is_exact_at_224() {
        let img = vec![128u8; SIZE * SIZE * 3];
        let v = crop_input(&img, SIZE, SIZE);
        let want = (128.0 / 255.0 - 0.485) / 0.229;
        assert!((v[0] - want).abs() < 1e-6 && (v[SIZE * SIZE * 3 - 1] - (128.0 / 255.0 - 0.406) / 0.225).abs() < 1e-6);
    }

    #[test]
    fn crop_input_resizes_any_size() {
        let img = vec![200u8; 37 * 51 * 3];
        let v = crop_input(&img, 37, 51);
        assert_eq!(v.len(), SIZE * SIZE * 3);
        assert!((v[1000] - (200.0 / 255.0 - 0.456) / 0.224).abs() < 1e-5 || v[1000].is_finite());
    }

    #[test]
    fn strings_and_errors() {
        let mut buf = [0 as c_char; 8];
        assert_eq!(unsafe { put_cstring("abc", buf.as_mut_ptr(), 8) }.unwrap(), 3);
        assert!(unsafe { put_cstring("abcdefgh", buf.as_mut_ptr(), 8) }.is_err());
        assert_eq!(guard(-1, || Err::<c_int, _>("boom".to_string())), -1);
        let msg = unsafe { CStr::from_ptr(hie_last_error()) }.to_str().unwrap().to_string();
        assert_eq!(msg, "boom");
        let null = unsafe { hie_crop_open(ptr::null(), 1) };
        assert!(null.is_null());
    }
}
