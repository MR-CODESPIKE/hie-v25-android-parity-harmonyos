//! Just enough protobuf to read an ONNX model, with no crates.
use crate::{
    mmap::Map,
    onnx::Node,
    ops::{Attr, Attrs},
    tensor::*,
};
use std::{borrow::Cow, collections::HashMap, path::Path};

/// Memory-mapped external weight files, kept for the life of the process.
pub struct Maps {
    pub map: HashMap<String, &'static [u8]>,
    /// leave external weights unread (they come from a pack file instead)
    pub skip_external: bool,
}

impl Maps {
    pub fn new(skip_external: bool) -> Maps {
        Maps { map: HashMap::new(), skip_external }
    }
}

pub struct Pb<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Pb<'a> {
    pub fn new(d: &'a [u8]) -> Self {
        Pb { d, p: 0 }
    }
    pub fn done(&self) -> bool {
        self.p >= self.d.len()
    }
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self.p.checked_add(n).ok_or("bad length")?;
        let s = self.d.get(self.p..end).ok_or("unexpected end of model file")?;
        self.p = end;
        Ok(s)
    }
    pub fn varint(&mut self) -> Res<u64> {
        let (mut v, mut shift) = (0u64, 0u32);
        loop {
            let b = *self.d.get(self.p).ok_or("unexpected end of model file")?;
            self.p += 1;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
            if shift > 63 {
                return Err("bad varint".to_string());
            }
        }
    }
    pub fn tag(&mut self) -> Res<(u32, u8)> {
        let v = self.varint()?;
        Ok(((v >> 3) as u32, (v & 7) as u8))
    }
    pub fn fixed32(&mut self) -> Res<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub fn bytes(&mut self) -> Res<&'a [u8]> {
        let n = self.varint()? as usize;
        self.take(n)
    }
    pub fn skip(&mut self, wire: u8) -> Res<()> {
        match wire {
            0 => {
                self.varint()?;
            }
            1 => {
                self.take(8)?;
            }
            2 => {
                self.bytes()?;
            }
            5 => {
                self.take(4)?;
            }
            _ => return Err(format!("unsupported wire type {wire}")),
        }
        Ok(())
    }
}

fn text(b: &[u8]) -> Res<String> {
    String::from_utf8(b.to_vec()).map_err(|_| "bad utf8 in model".to_string())
}

fn packed(b: &[u8]) -> Res<Vec<i64>> {
    let mut p = Pb::new(b);
    let mut v = Vec::new();
    while !p.done() {
        v.push(p.varint()? as i64);
    }
    Ok(v)
}

fn f32_from(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// ValueInfoProto / StringStringEntryProto: field 1 is the name or key.
pub fn value_name(b: &[u8]) -> Res<String> {
    let mut p = Pb::new(b);
    let mut name = String::new();
    while !p.done() {
        let (f, w) = p.tag()?;
        if f == 1 && w == 2 {
            name = text(p.bytes()?)?;
        } else {
            p.skip(w)?;
        }
    }
    Ok(name)
}

fn entry(b: &[u8]) -> Res<(String, String)> {
    let mut p = Pb::new(b);
    let (mut k, mut v) = (String::new(), String::new());
    while !p.done() {
        let (f, w) = p.tag()?;
        match (f, w) {
            (1, 2) => k = text(p.bytes()?)?,
            (2, 2) => v = text(p.bytes()?)?,
            _ => p.skip(w)?,
        }
    }
    Ok((k, v))
}

pub fn parse_tensor(b: &[u8], dir: &Path, maps: &mut Maps) -> Res<(String, Tensor)> {
    let mut p = Pb::new(b);
    let (mut dims, mut dtype, mut name) = (Vec::<usize>::new(), 0u64, String::new());
    let mut raw: &[u8] = &[];
    let (mut floats, mut i32s, mut i64s) = (Vec::<f32>::new(), Vec::<i64>::new(), Vec::<i64>::new());
    let mut ext: HashMap<String, String> = HashMap::new();
    while !p.done() {
        let (f, w) = p.tag()?;
        match (f, w) {
            (1, 2) => dims.extend(packed(p.bytes()?)?.into_iter().map(|x| x as usize)),
            (1, 0) => dims.push(p.varint()? as usize),
            (2, 0) => dtype = p.varint()?,
            (4, 2) => floats.extend(f32_from(p.bytes()?)),
            (5, 2) => i32s.extend(packed(p.bytes()?)?),
            (7, 2) => i64s.extend(packed(p.bytes()?)?),
            (8, 2) => name = text(p.bytes()?)?,
            (9, 2) => raw = p.bytes()?,
            (13, 2) => {
                let (k, v) = entry(p.bytes()?)?;
                ext.insert(k, v);
            }
            _ => p.skip(w)?,
        }
    }
    let n: usize = dims.iter().product();

    if maps.skip_external && ext.contains_key("location") {
        let data = match dtype {
            1 => Data::F(Cow::Owned(Vec::new())),
            6 | 7 => Data::I(Vec::new()),
            9 => Data::B(Vec::new()),
            _ => return Err(format!("{name}: unsupported tensor type {dtype}")),
        };
        return Ok((name, Tensor { shape: dims, data }));
    }
    let mut stat: Option<&'static [u8]> = None;
    if let Some(loc) = ext.get("location") {
        let map: &'static [u8] = match maps.map.get(loc) {
            Some(m) => *m,
            None => {
                let path = dir.join(loc);
                let m = Map::open(path.to_str().ok_or("bad path")?).map_err(|e| format!("{loc}: {e}"))?;
                let m: &'static Map = Box::leak(Box::new(m));
                let bytes = m.bytes();
                maps.map.insert(loc.clone(), bytes);
                bytes
            }
        };
        let off: usize = ext.get("offset").and_then(|s| s.parse().ok()).unwrap_or(0);
        let len: usize = ext.get("length").and_then(|s| s.parse().ok()).unwrap_or(map.len().saturating_sub(off));
        stat = Some(map.get(off..off + len).ok_or("external data out of range")?);
    }
    let src: &[u8] = stat.unwrap_or(raw);

    let data = match dtype {
        1 => {
            if src.is_empty() {
                Data::F(Cow::Owned(floats))
            } else if src.len() != n * 4 {
                return Err(format!("{name}: wrong data size"));
            } else if let Some(s) = stat {
                // SAFETY: any bit pattern is a valid f32.
                let (head, body, tail) = unsafe { s.align_to::<f32>() };
                if head.is_empty() && tail.is_empty() {
                    Data::F(Cow::Borrowed(body))
                } else {
                    Data::F(Cow::Owned(f32_from(s)))
                }
            } else {
                Data::F(Cow::Owned(f32_from(src)))
            }
        }
        7 => Data::I(if src.is_empty() {
            i64s
        } else {
            src.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
        }),
        6 => Data::I(if src.is_empty() {
            i32s
        } else {
            src.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()
        }),
        9 => Data::B(if src.is_empty() { i32s.iter().map(|&v| v as u8).collect() } else { src.to_vec() }),
        _ => return Err(format!("{name}: unsupported tensor type {dtype}")),
    };
    Ok((name, Tensor { shape: dims, data }))
}

fn parse_attr(b: &[u8], dir: &Path, maps: &mut Maps) -> Res<(String, Attr)> {
    let mut p = Pb::new(b);
    let (mut name, mut s) = (String::new(), String::new());
    let (mut x, mut i, mut ty) = (0f32, 0i64, 0u64);
    let (mut t, mut floats, mut ints) = (None, Vec::<f32>::new(), Vec::<i64>::new());
    while !p.done() {
        let (f, w) = p.tag()?;
        match (f, w) {
            (1, 2) => name = text(p.bytes()?)?,
            (2, 5) => x = f32::from_bits(p.fixed32()?),
            (3, 0) => i = p.varint()? as i64,
            (4, 2) => s = text(p.bytes()?)?,
            (5, 2) => t = Some(parse_tensor(p.bytes()?, dir, maps)?.1),
            (7, 2) => floats.extend(f32_from(p.bytes()?)),
            (7, 5) => floats.push(f32::from_bits(p.fixed32()?)),
            (8, 2) => ints.extend(packed(p.bytes()?)?),
            (8, 0) => ints.push(p.varint()? as i64),
            (20, 0) => ty = p.varint()?,
            _ => p.skip(w)?,
        }
    }
    let attr = match ty {
        1 => Attr::F(x),
        2 => Attr::I(i),
        3 => Attr::S(s),
        4 => Attr::T(t.ok_or("missing tensor attribute")?),
        6 => Attr::Fs(floats),
        7 => Attr::Is(ints),
        _ => return Err(format!("unsupported attribute type {ty} ({name})")),
    };
    Ok((name, attr))
}

pub fn parse_node(b: &[u8], dir: &Path, maps: &mut Maps) -> Res<Node> {
    let mut p = Pb::new(b);
    let (mut ins, mut outs, mut attrs) = (Vec::new(), Vec::new(), Vec::new());
    let mut op = String::new();
    while !p.done() {
        let (f, w) = p.tag()?;
        match (f, w) {
            (1, 2) => ins.push(text(p.bytes()?)?),
            (2, 2) => outs.push(text(p.bytes()?)?),
            (4, 2) => op = text(p.bytes()?)?,
            (5, 2) => attrs.push(parse_attr(p.bytes()?, dir, maps)?),
            _ => p.skip(w)?,
        }
    }
    Ok(Node { op, ins, outs, attrs: Attrs(attrs), packed: None })
}
