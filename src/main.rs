use hie::{mmap::Map, Model, SIZE};
use std::{env, error::Error, fs, time::Instant};

/// Reads a binary PPM (P6), 224x224, and applies ImageNet normalization.
fn read_ppm(path: &str) -> Result<Vec<f32>, Box<dyn Error>> {
    let data = fs::read(path)?;
    let mut pos = 0;
    let mut header = Vec::new();
    while header.len() < 4 {
        while pos < data.len() && data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if data.get(pos) == Some(&b'#') {
            while pos < data.len() && data[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < data.len() && !data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if start == pos {
            return Err("bad PPM header".into());
        }
        header.push(String::from_utf8_lossy(&data[start..pos]).into_owned());
    }
    let size = SIZE.to_string();
    if header != ["P6", size.as_str(), size.as_str(), "255"] {
        return Err("need a 224x224 8-bit P6 PPM".into());
    }
    let pixels = data.get(pos + 1..pos + 1 + SIZE * SIZE * 3).ok_or("PPM is truncated")?;
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    Ok(pixels
        .iter()
        .enumerate()
        .map(|(i, &p)| (p as f32 / 255.0 - mean[i % 3]) / std[i % 3])
        .collect())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 && args.len() != 4 {
        return Err("usage: hie model.hie image.ppm [threads]".into());
    }
    let threads = match args.get(3) {
        Some(n) => n.parse()?,
        None => std::thread::available_parallelism().map_or(1, |n| n.get()),
    };
    let map = Map::open(&args[1])?;
    let model = Model::load(map.bytes())?;
    let image = read_ppm(&args[2])?;
    let start = Instant::now();
    let probs = model.predict(&image, threads)?;
    let elapsed = start.elapsed();
    let mut ranked: Vec<_> = probs.iter().zip(&model.labels).collect();
    ranked.sort_by(|a, b| b.0.total_cmp(a.0));
    for (p, label) in ranked.iter().take(3) {
        println!("{label}: {:.1}%", **p * 100.0);
    }
    println!("inference: {elapsed:.2?} (threads: {threads})");
    Ok(())
}
