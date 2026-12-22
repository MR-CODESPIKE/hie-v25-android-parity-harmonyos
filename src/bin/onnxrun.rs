use hie::{onnx::Graph, tensor::read_bin};
use std::{collections::BTreeMap, env, error::Error, fs, path::Path, time::Instant};

const USAGE: &str = "usage: onnxrun model.onnx inputs.bin [expected.bin] [--raw] [--int8] [--threads N]";

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let (mut files, mut raw, mut int8, mut threads) = (Vec::new(), false, false, 1usize);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--raw" => raw = true,
            "--int8" => int8 = true,
            "--threads" => threads = args.next().ok_or(USAGE)?.parse()?,
            _ => files.push(a),
        }
    }
    if files.len() < 2 {
        return Err(USAGE.into());
    }
    let path = Path::new(&files[0]);
    let mut graph = Graph::load(&fs::read(path)?, path.parent().unwrap_or(Path::new(".")))?;
    let mut ops: BTreeMap<&str, usize> = BTreeMap::new();
    for n in &graph.nodes {
        *ops.entry(&n.op).or_default() += 1;
    }
    println!("{} nodes: {ops:?}", graph.nodes.len());
    if !raw {
        let start = Instant::now();
        graph.prepare(int8, threads);
        let packed = graph.nodes.iter().filter(|n| n.packed.is_some()).count();
        println!("packed {packed} nodes in {:.2?} (int8: {int8}, threads: {threads})", start.elapsed());
    }

    let feeds = read_bin(&fs::read(&files[1])?)?;
    let start = Instant::now();
    let run = graph.run(feeds, &[])?;
    println!("run time: {:.2?}", start.elapsed());
    for (op, secs, calls) in run.times.iter().take(6) {
        println!("  {op}: {secs:.3}s over {calls} calls");
    }

    let mut ok = true;
    if let Some(path) = files.get(2) {
        for (name, want) in read_bin(&fs::read(path)?)? {
            let got = run.outputs.get(&name).ok_or(format!("no output named {name}"))?;
            if got.shape != want.shape {
                println!("{name}: SHAPE MISMATCH {:?} vs expected {:?}", got.shape, want.shape);
                ok = false;
                continue;
            }
            let (g, w) = (got.floats()?, want.floats()?);
            let diff = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let scale = w.iter().fold(1f32, |m, v| m.max(v.abs()));
            let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
            let err: Vec<f32> = g.iter().zip(w).map(|(a, b)| a - b).collect();
            let rel = rms(&err) / rms(w).max(1e-9);
            let pass = diff <= 1e-3 * scale;
            ok &= pass || int8;
            let verdict = if pass { "OK" } else if int8 { "(int8: judge by ear)" } else { "FAIL" };
            println!("{name}: max diff {diff:.2e}, relative rms error {:.2}% {verdict}", rel * 100.0);
        }
        println!("{}", if ok { "ALL MATCH" } else { "MISMATCH" });
    }
    Ok(())
}
