use hie::{
    speech::{wav_bytes, SR},
    tts::{Options, Stats, Tts},
};
use std::{env, error::Error, fs, path::Path, time::Instant};

const USAGE: &str = "usage: tts model_dir out.wav [--speaker N] [--steps N] [--speed X] [--seed N] [--threads N] [--int8 encoder,decoder,vocoder|all] text...";

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let dir = args.next().ok_or(USAGE)?;
    let out = args.next().ok_or(USAGE)?;
    let mut speaker: Option<i64> = None;
    let (mut steps, mut speed, mut seed) = (4usize, 1.0f32, 0u64);
    let mut opts = Options { threads: std::thread::available_parallelism().map_or(1, |n| n.get()), ..Options::default() };
    let mut words = Vec::new();
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match a.as_str() {
            "--speaker" => speaker = Some(value("--speaker")?.parse()?),
            "--steps" => steps = value("--steps")?.parse()?,
            "--speed" => speed = value("--speed")?.parse()?,
            "--seed" => seed = value("--seed")?.parse()?,
            "--threads" => opts.threads = value("--threads")?.parse()?,
            "--int8" => {
                for name in value("--int8")?.split(',') {
                    match name {
                        "all" => opts.int8 = [true; 3],
                        "encoder" => opts.int8[0] = true,
                        "decoder" => opts.int8[1] = true,
                        "vocoder" => opts.int8[2] = true,
                        "none" => {}
                        other => return Err(format!("unknown network {other}").into()),
                    }
                }
            }
            _ => words.push(a),
        }
    }
    if words.is_empty() {
        return Err(USAGE.into());
    }

    let start = Instant::now();
    let tts = Tts::load(Path::new(&dir), opts)?;
    println!("loaded in {:.2?} (threads: {}, int8: {:?})", start.elapsed(), opts.threads, opts.int8);
    let mut stats = Stats::default();
    let start = Instant::now();
    let speaker = speaker.unwrap_or(tts.default_speaker);
    let wav = tts.synth(&words.join(" "), speaker, steps, speed, seed, &mut stats)?;
    let took = start.elapsed().as_secs_f64();
    let secs = wav.len() as f64 / SR as f64;
    fs::write(&out, wav_bytes(&wav))?;
    println!("{secs:.1}s of audio in {took:.2}s (real-time factor {:.2}) -> {out}", took / secs.max(1e-9));
    println!(
        "encoder {:.2}s, decoder {:.2}s, vocoder {:.2}s, istft {:.3}s",
        stats.encoder, stats.decoder, stats.vocoder, stats.istft
    );
    let mut ops: Vec<_> = stats.ops.iter().collect();
    ops.sort_by(|a, b| b.1.total_cmp(a.1));
    for (op, s) in ops.iter().take(5) {
        println!("  {op}: {s:.2}s");
    }
    Ok(())
}
