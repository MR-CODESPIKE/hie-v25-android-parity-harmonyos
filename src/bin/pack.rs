use hie::{asr::Moonshine, hpk::Writer, llama::Llama, onnx::Graph, tensor::read_bin};
use std::{env, error::Error, fs, path::Path};

const USAGE: &str = "usage: pack asr asr.bin out.hpk [--int8]\n       pack onnx model.onnx out.hpk [--int8]\n       pack llm llm.bin out.hpk [--int8]";

fn main() -> Result<(), Box<dyn Error>> {
    let (mut files, mut int8) = (Vec::new(), false);
    for a in env::args().skip(1) {
        match a.as_str() {
            "--int8" => int8 = true,
            _ => files.push(a),
        }
    }
    if files.len() != 3 {
        return Err(USAGE.into());
    }
    let (kind, src, out) = (files[0].as_str(), Path::new(&files[1]), Path::new(&files[2]));
    let mut w = Writer::new();
    match kind {
        "asr" => Moonshine::load(read_bin(&fs::read(src)?)?, int8, 1)?.write_hpk(&mut w),
        "llm" => Llama::load(read_bin(&fs::read(src)?)?, int8, 1)?.write_hpk(&mut w),
        "onnx" => {
            let bytes = fs::read(src)?;
            let mut g = Graph::load(&bytes, src.parent().unwrap_or(Path::new(".")))?;
            g.prepare(int8, 1);
            let packed = g.nodes.iter().filter(|n| n.packed.is_some()).count();
            println!("{} of {} nodes packed", packed, g.nodes.len());
            g.write_pack(&bytes, &mut w)?;
        }
        _ => return Err(USAGE.into()),
    }
    println!("{} -> {} ({:.1} MB)", src.display(), out.display(), w.len() as f64 / 1e6);
    w.save(out)?;
    Ok(())
}
