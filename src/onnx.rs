//! Loads an ONNX file (graph in the .onnx, weights memory-mapped from the
//! external .data file) and runs it node by node.
use crate::{
    fast::{self, Packed},
    hpk::{Entry, Hpk, Writer},
    ops::{self, Attrs},
    pb::*,
    tensor::*,
};
use std::{collections::HashMap, path::Path, rc::Rc, time::Instant};

pub struct Node {
    pub op: String,
    pub ins: Vec<String>,
    pub outs: Vec<String>,
    pub attrs: Attrs,
    /// Pre-arranged weights for the heavy operators (see `Graph::prepare`).
    pub packed: Option<Packed>,
}

pub struct Graph {
    pub nodes: Vec<Node>,
    init: HashMap<String, Rc<Tensor>>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    last: HashMap<String, usize>,
    threads: usize,
}

pub struct Run {
    pub outputs: HashMap<String, Rc<Tensor>>,
    /// (op, seconds, calls), slowest first
    pub times: Vec<(String, f64, usize)>,
}

impl Graph {
    /// `dir` is where external weight files are looked up.
    pub fn load(bytes: &[u8], dir: &Path) -> Res<Graph> {
        Graph::load_ext(bytes, dir, false)
    }

    fn load_ext(bytes: &[u8], dir: &Path, skip_external: bool) -> Res<Graph> {
        let mut maps = Maps::new(skip_external);
        let mut model = Pb::new(bytes);
        let mut graph: Option<&[u8]> = None;
        while !model.done() {
            let (f, w) = model.tag()?;
            if f == 7 && w == 2 {
                graph = Some(model.bytes()?);
            } else {
                model.skip(w)?;
            }
        }
        let mut g = Pb::new(graph.ok_or("model has no graph")?);
        let (mut nodes, mut inputs, mut outputs) = (Vec::new(), Vec::new(), Vec::new());
        let mut init = HashMap::new();
        while !g.done() {
            let (f, w) = g.tag()?;
            match (f, w) {
                (1, 2) => nodes.push(parse_node(g.bytes()?, dir, &mut maps)?),
                (5, 2) => {
                    let (name, t) = parse_tensor(g.bytes()?, dir, &mut maps)?;
                    init.insert(name, Rc::new(t));
                }
                (11, 2) => inputs.push(value_name(g.bytes()?)?),
                (12, 2) => outputs.push(value_name(g.bytes()?)?),
                _ => g.skip(w)?,
            }
        }
        inputs.retain(|n| !init.contains_key(n));
        let mut last = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            for name in &n.ins {
                last.insert(name.clone(), i);
            }
        }
        Ok(Graph { nodes, init, inputs, outputs, last, threads: 1 })
    }

    /// Loads a graph from a file made by `pack onnx`: the graph is embedded, and
    /// packed weights and small constants are memory-mapped, so nothing is converted.
    pub fn load_packed(h: &mut Hpk, threads: usize) -> Res<Graph> {
        let blob = match h.entries.remove("graph") {
            Some(Entry::Blob(b)) => b,
            _ => return Err("pack file has no graph".to_string()),
        };
        let mut g = Graph::load_ext(blob, Path::new("."), true)?;
        g.threads = threads.max(1);
        for (name, entry) in std::mem::take(&mut h.entries) {
            if let Some(i) = name.strip_prefix("node.") {
                let i: usize = i.parse().map_err(|_| "bad node index in pack file")?;
                match (g.nodes.get_mut(i), entry) {
                    (Some(node), Entry::Packed(p)) => node.packed = Some(p),
                    _ => return Err(format!("pack file entry {name} does not match the graph")),
                }
            } else if let Some(init) = name.strip_prefix("init.") {
                let t = match entry {
                    Entry::F32 { shape, data } => Tensor { shape, data: Data::F(data) },
                    Entry::I64 { shape, data } => Tensor { shape, data: Data::I(data) },
                    _ => return Err(format!("bad pack entry {name}")),
                };
                g.init.insert(init.to_string(), Rc::new(t));
            }
        }
        Ok(g)
    }

    /// Writes the embedded graph, the packed weights and the constants that
    /// unpacked nodes still need. Call after `prepare`.
    pub fn write_pack(&self, onnx_bytes: &[u8], w: &mut Writer) -> Res<()> {
        w.blob("graph", onnx_bytes);
        let mut needed = std::collections::HashSet::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(p) = &node.packed {
                w.packed(&format!("node.{i}"), p);
            }
            for (j, name) in node.ins.iter().enumerate() {
                let inside_packed = node.packed.is_some() && (j == 1 || j == 2);
                if !name.is_empty() && !inside_packed {
                    needed.insert(name.clone());
                }
            }
        }
        let mut names: Vec<&String> = self.init.keys().filter(|n| needed.contains(*n)).collect();
        names.sort();
        for name in names {
            let t = &self.init[name];
            let key = format!("init.{name}");
            match &t.data {
                Data::F(v) => w.tensor_f32(&key, &t.shape, v),
                Data::I(v) => w.tensor_i64(&key, &t.shape, v),
                Data::B(_) => return Err(format!("{name}: bool constants are not supported in pack files")),
            }
        }
        Ok(())
    }

    /// Re-packs constant weights of MatMul, Gemm, Conv and ConvTranspose into
    /// batched kernels, as int8 if asked. Call once after `load`.
    pub fn prepare(&mut self, int8: bool, threads: usize) {
        self.threads = threads.max(1);
        for node in &mut self.nodes {
            node.packed = fast::pack_node(node, &self.init, int8);
        }
    }

    /// Runs the graph. Intermediate tensors are freed after their last use;
    /// names in `extra` are kept and returned along with the graph outputs.
    pub fn run(&self, feeds: Vec<(String, Tensor)>, extra: &[String]) -> Res<Run> {
        let mut vals: HashMap<String, Rc<Tensor>> = self.init.clone();
        for (n, t) in feeds {
            vals.insert(n, Rc::new(t));
        }
        for n in &self.inputs {
            if !vals.contains_key(n) {
                return Err(format!("missing input {n}"));
            }
        }
        let mut times: HashMap<String, (f64, usize)> = HashMap::new();
        for (i, node) in self.nodes.iter().enumerate() {
            let ins: Vec<Option<Rc<Tensor>>> = node
                .ins
                .iter()
                .map(|n| {
                    if n.is_empty() {
                        Ok(None)
                    } else {
                        vals.get(n).cloned().map(Some).ok_or_else(|| format!("node {i} ({}): {n} was not computed", node.op))
                    }
                })
                .collect::<Res<_>>()?;
            let refs: Vec<Option<&Tensor>> = ins.iter().map(|o| o.as_deref()).collect();
            let start = Instant::now();
            let outs = match &node.packed {
                Some(p) => fast::run_packed(&node.op, &node.attrs, p, &refs, self.threads),
                None => ops::run(&node.op, &node.attrs, &refs, node.outs.len()),
            }
            .map_err(|e| format!("node {i} ({}): {e}", node.op))?;
            let e = times.entry(node.op.clone()).or_insert((0.0, 0));
            e.0 += start.elapsed().as_secs_f64();
            e.1 += 1;
            for (name, t) in node.outs.iter().zip(outs) {
                if !name.is_empty() {
                    vals.insert(name.clone(), Rc::new(t));
                }
            }
            for n in &node.ins {
                if self.last.get(n) == Some(&i) && !self.outputs.contains(n) && !extra.contains(n) {
                    vals.remove(n);
                }
            }
        }
        let mut outputs = HashMap::new();
        for n in self.outputs.iter().chain(extra) {
            let t = vals.get(n).ok_or_else(|| format!("output {n} was not computed"))?;
            outputs.insert(n.clone(), t.clone());
        }
        let mut times: Vec<_> = times.into_iter().map(|(k, (s, c))| (k, s, c)).collect();
        times.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(Run { outputs, times })
    }
}
