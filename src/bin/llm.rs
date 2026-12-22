use hie::{hpk::Hpk, llama::Llama, tensor::read_bin, tokenizer::Bpe};
use std::{collections::HashMap, env, error::Error, fs, time::Instant};

const USAGE: &str = "usage: llm model.bin|model.hpk tokenizer.txt --user TEXT [--system TEXT] [--max-new N] [--int8] [--threads N] [--ref ref.bin]";
const SYSTEM: &str = "Kai masanin aikin gona ne mai ba da shawara ta gaskiya a Hausa da Turanci. Idan ba ka da tabbas, ka faɗi gaskiya.";

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let (mut files, mut user, mut system) = (Vec::new(), String::new(), SYSTEM.to_string());
    let (mut max_new, mut int8, mut threads, mut reference) = (180usize, false, 1usize, None);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(USAGE);
        match a.as_str() {
            "--user" => user = value()?,
            "--system" => system = value()?,
            "--max-new" => max_new = value()?.parse()?,
            "--threads" => threads = value()?.parse()?,
            "--ref" => reference = Some(value()?),
            "--int8" => int8 = true,
            _ => files.push(a),
        }
    }
    if files.len() != 2 || user.is_empty() {
        return Err(USAGE.into());
    }
    let start = Instant::now();
    let model = if files[0].ends_with(".hpk") {
        Llama::read_hpk(Hpk::open(&files[0])?, threads)?
    } else {
        Llama::load(read_bin(&fs::read(&files[0])?)?, int8, threads)?
    };
    let tok = Bpe::load(&fs::read_to_string(&files[1])?)?;
    println!("loaded in {:.2?} (threads: {threads}, int8: {int8})", start.elapsed());

    let prompt = format!("<|system|>{system}<|end|><|user|>{user}<|end|><|assistant|>");
    let ids = tok.encode(&prompt);
    let end = tok.special_id("<|end|>").ok_or("tokenizer has no <|end|>")?;
    let start = Instant::now();
    let out = model.generate(&ids, max_new, end, 1.1, |_| true)?;
    let took = start.elapsed().as_secs_f64();
    println!("{} prompt tokens, {} new tokens in {took:.1}s ({:.1} tokens/s)", ids.len(), out.len(), out.len() as f64 / took.max(1e-9));
    println!("REPLY: {}", tok.decode(&out).trim());

    if let Some(path) = reference {
        let r: HashMap<_, _> = read_bin(&fs::read(path)?)?.into_iter().collect();
        let as_i64 = |v: &[u32]| v.iter().map(|&x| x as i64).collect::<Vec<_>>();
        let same_prompt = r.get("prompt_ids").ok_or("no prompt_ids")?.ints()? == &as_i64(&ids)[..];
        let same_gen = r.get("gen_ids").ok_or("no gen_ids")?.ints()? == &as_i64(&out)[..];
        println!("prompt tokens: {}", if same_prompt { "IDENTICAL" } else { "DIFFERENT" });
        println!("generated tokens: {}", if same_gen { "IDENTICAL" } else { "DIFFERENT" });
    }
    Ok(())
}
