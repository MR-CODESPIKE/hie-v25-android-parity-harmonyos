use hie::{
    asr::{argmax, detokenize, read_wav16k, Moonshine},
    hpk::Hpk,
    tensor::read_bin,
};
use std::{collections::HashMap, env, error::Error, fs, time::Instant};

const USAGE: &str = "usage: asr asr.bin|asr.hpk asr_vocab.txt audio.wav|asr_ref.bin [--int8] [--threads N] [--max-tokens N]";

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let (mut files, mut int8, mut threads, mut max_tokens) = (Vec::new(), false, 1usize, 193usize);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--int8" => int8 = true,
            "--threads" => threads = args.next().ok_or(USAGE)?.parse()?,
            "--max-tokens" => max_tokens = args.next().ok_or(USAGE)?.parse()?,
            _ => files.push(a),
        }
    }
    if files.len() != 3 {
        return Err(USAGE.into());
    }
    let start = Instant::now();
    let model = if files[0].ends_with(".hpk") {
        Moonshine::read_hpk(Hpk::open(&files[0])?, threads)?
    } else {
        Moonshine::load(read_bin(&fs::read(&files[0])?)?, int8, threads)?
    };
    let vocab: Vec<String> = fs::read_to_string(&files[1])?.lines().map(String::from).collect();
    println!("loaded in {:.2?} (threads: {threads}, int8: {int8})", start.elapsed());

    let mut reference: HashMap<String, _> = HashMap::new();
    let audio = if files[2].ends_with(".bin") {
        reference = read_bin(&fs::read(&files[2])?)?.into_iter().collect();
        reference.get("audio").ok_or("no audio in reference file")?.floats()?.to_vec()
    } else {
        read_wav16k(&fs::read(&files[2])?)?
    };

    let start = Instant::now();
    let enc = model.encode(&audio)?;
    let t_enc = start.elapsed();
    let start = Instant::now();
    let tokens = model.transcribe(&audio, max_tokens)?;
    let total = start.elapsed();
    let secs = audio.len() as f64 / 16000.0;
    println!("{secs:.1}s of audio: encoder {t_enc:.2?}, encoder + decoding {total:.2?}, {} tokens", tokens.len());
    println!("TEXT: {}", detokenize(&tokens, &vocab));

    if let Some(want) = reference.get("enc") {
        println!("encoder output: max diff {:.2e} (largest value {:.2})", max_diff(&enc, want.floats()?),
            want.floats()?.iter().fold(0f32, |m, v| m.max(v.abs())));
    }
    if let Some(want) = reference.get("logits0") {
        let mut st = model.start(&enc);
        let logits = model.step(&mut st, 1)?;
        let w = want.floats()?;
        println!("first-step logits: max diff {:.2e} (largest value {:.2}); argmax {} vs {}", max_diff(&logits, w),
            w.iter().fold(0f32, |m, v| m.max(v.abs())), argmax(&logits), argmax(w));
    }
    if let Some(want) = reference.get("tokens") {
        let same = want.ints()? == &tokens[..];
        println!("tokens: {} ({} vs {} reference)", if same { "IDENTICAL" } else { "DIFFERENT" }, tokens.len(), want.ints()?.len());
    }
    Ok(())
}
