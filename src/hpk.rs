//! Pre-packed model files ("HPK1"): weights already arranged (and quantized)
//! for the kernels, so loading is a memory map with no conversion.
use crate::{
    fast::{Packed, Q},
    mmap::Map,
    tensor::*,
};
use std::{borrow::Cow, collections::HashMap, fs, io, path::Path};

const MAGIC: &[u8] = b"HPK1";

pub enum Entry {
    F32 { shape: Vec<usize>, data: Cow<'static, [f32]> },
    I64 { shape: Vec<usize>, data: Vec<i64> },
    Packed(Packed),
    Blob(&'static [u8]),
}

pub struct Hpk {
    pub entries: HashMap<String, Entry>,
}

struct Cur {
    d: &'static [u8],
    p: usize,
}

impl Cur {
    fn take(&mut self, n: usize) -> Res<&'static [u8]> {
        let d: &'static [u8] = self.d;
        let end = self.p.checked_add(n).ok_or("bad length")?;
        let s = d.get(self.p..end).ok_or("pack file is truncated")?;
        self.p = end;
        Ok(s)
    }
    fn align(&mut self, a: usize) {
        self.p = self.p.div_ceil(a) * a;
    }
    fn u32(&mut self) -> Res<usize> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }
    fn f32s(&mut self, n: usize) -> Res<Cow<'static, [f32]>> {
        self.align(4);
        let b = self.take(n.checked_mul(4).ok_or("bad length")?)?;
        // SAFETY: every bit pattern is a valid f32; alignment is checked.
        let (head, body, tail) = unsafe { b.align_to::<f32>() };
        if head.is_empty() && tail.is_empty() {
            Ok(Cow::Borrowed(body))
        } else {
            Ok(Cow::Owned(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()))
        }
    }
    fn dims(&mut self) -> Res<Vec<usize>> {
        let rank = self.u32()?;
        (0..rank).map(|_| self.u32()).collect()
    }
}

impl Hpk {
    pub fn open(path: &str) -> Res<Hpk> {
        let map = Map::open(path).map_err(|e| format!("{path}: {e}"))?;
        let map: &'static Map = Box::leak(Box::new(map));
        let mut c = Cur { d: map.bytes(), p: 0 };
        if c.take(4)? != MAGIC {
            return Err(format!("{path}: not an HPK1 file"));
        }
        let count = c.u32()?;
        let mut entries = HashMap::new();
        for _ in 0..count {
            let len = c.u32()?;
            let name = String::from_utf8(c.take(len)?.to_vec()).map_err(|_| "bad name in pack file")?;
            c.align(4);
            let entry = match c.u32()? {
                0 => {
                    let shape = c.dims()?;
                    let n: usize = shape.iter().product();
                    Entry::F32 { data: c.f32s(n)?, shape }
                }
                1 => {
                    let shape = c.dims()?;
                    let n: usize = shape.iter().product();
                    c.align(8);
                    let b = c.take(n * 8)?;
                    let data = b.chunks_exact(8).map(|x| i64::from_le_bytes(x.try_into().unwrap())).collect();
                    Entry::I64 { shape, data }
                }
                2 => {
                    let (n, k, taps, qkind, has_bias, has_chan) =
                        (c.u32()?, c.u32()?, c.u32()?, c.u32()?, c.u32()?, c.u32()?);
                    let bias = if has_bias == 1 {
                        let l = c.u32()?;
                        Some(c.f32s(l)?)
                    } else {
                        None
                    };
                    let chan_bias = if has_chan == 1 {
                        let l = c.u32()?;
                        Some(c.f32s(l)?)
                    } else {
                        None
                    };
                    let q = if qkind == 0 {
                        Q::F32(c.f32s(n * k)?)
                    } else {
                        let scale = c.f32s(n)?;
                        let bytes = c.take(n * k)?;
                        // SAFETY: i8 and u8 have the same size and alignment.
                        let w = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) };
                        Q::I8 { w: Cow::Borrowed(w), scale }
                    };
                    Entry::Packed(Packed { n, k, taps, q, bias, chan_bias })
                }
                3 => {
                    let len = c.u32()?;
                    c.align(4);
                    Entry::Blob(c.take(len)?)
                }
                other => return Err(format!("unknown record kind {other} for {name}")),
            };
            entries.insert(name, entry);
        }
        Ok(Hpk { entries })
    }

    fn take(&mut self, name: &str) -> Res<Entry> {
        self.entries.remove(name).ok_or_else(|| format!("pack file has no entry {name}"))
    }

    pub fn packed(&mut self, name: &str) -> Res<Packed> {
        match self.take(name)? {
            Entry::Packed(p) => Ok(p),
            _ => Err(format!("{name} is not a packed layer")),
        }
    }

    pub fn vector(&mut self, name: &str) -> Res<Vec<f32>> {
        match self.take(name)? {
            Entry::F32 { data, .. } => Ok(data.into_owned()),
            _ => Err(format!("{name} is not an f32 tensor")),
        }
    }

    pub fn ints(&mut self, name: &str) -> Res<Vec<i64>> {
        match self.take(name)? {
            Entry::I64 { data, .. } => Ok(data),
            _ => Err(format!("{name} is not an int64 tensor")),
        }
    }
}

pub struct Writer {
    buf: Vec<u8>,
    count: u32,
}

impl Default for Writer {
    fn default() -> Self {
        Self::new()
    }
}

impl Writer {
    pub fn new() -> Writer {
        let mut buf = MAGIC.to_vec();
        buf.extend(0u32.to_le_bytes());
        Writer { buf, count: 0 }
    }
    fn pad(&mut self, a: usize) {
        while self.buf.len() % a != 0 {
            self.buf.push(0);
        }
    }
    fn u32(&mut self, v: usize) {
        self.buf.extend((v as u32).to_le_bytes());
    }
    fn head(&mut self, name: &str, kind: usize) {
        self.u32(name.len());
        self.buf.extend(name.as_bytes());
        self.pad(4);
        self.u32(kind);
        self.count += 1;
    }
    fn f32s(&mut self, v: &[f32]) {
        self.pad(4);
        for x in v {
            self.buf.extend(x.to_le_bytes());
        }
    }
    fn dims(&mut self, shape: &[usize]) {
        self.u32(shape.len());
        for &d in shape {
            self.u32(d);
        }
    }
    pub fn tensor_f32(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        self.head(name, 0);
        self.dims(shape);
        self.f32s(v);
    }
    pub fn vector(&mut self, name: &str, v: &[f32]) {
        self.tensor_f32(name, &[v.len()], v);
    }
    pub fn tensor_i64(&mut self, name: &str, shape: &[usize], v: &[i64]) {
        self.head(name, 1);
        self.dims(shape);
        self.pad(8);
        for x in v {
            self.buf.extend(x.to_le_bytes());
        }
    }
    pub fn blob(&mut self, name: &str, bytes: &[u8]) {
        self.head(name, 3);
        self.u32(bytes.len());
        self.pad(4);
        self.buf.extend(bytes);
    }
    pub fn packed(&mut self, name: &str, p: &Packed) {
        self.head(name, 2);
        let qkind = if matches!(p.q, Q::F32(_)) { 0 } else { 1 };
        for v in [p.n, p.k, p.taps, qkind, p.bias.is_some() as usize, p.chan_bias.is_some() as usize] {
            self.u32(v);
        }
        for b in [&p.bias, &p.chan_bias].into_iter().flatten() {
            self.u32(b.len());
            self.f32s(b);
        }
        match &p.q {
            Q::F32(w) => self.f32s(w),
            Q::I8 { w, scale } => {
                self.f32s(scale);
                self.buf.extend(w.iter().map(|&v| v as u8));
            }
        }
    }
    pub fn len(&self) -> usize {
        self.buf.len()
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    pub fn save(mut self, path: &Path) -> io::Result<()> {
        let n = self.count.to_le_bytes();
        self.buf[4..8].copy_from_slice(&n);
        fs::write(path, &self.buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_through_a_file() {
        let w: Vec<f32> = (0..40 * 24).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut p8 = Packed::new(w.clone(), 40, 24, 3, true);
        p8.bias = Some(Cow::Owned((0..40).map(|i| i as f32 * 0.1).collect()));
        let pf = Packed::new(w, 40, 24, 1, false);
        let mut wr = Writer::new();
        wr.packed("a", &p8);
        wr.packed("b", &pf);
        wr.vector("v", &[1.0, 2.0, 3.0]);
        wr.tensor_i64("c", &[2], &[7, -8]);
        wr.blob("g", b"hello");
        let path = std::env::temp_dir().join(format!("hie_test_{}.hpk", std::process::id()));
        wr.save(&path).unwrap();
        let mut h = Hpk::open(path.to_str().unwrap()).unwrap();
        let x: Vec<f32> = (0..5 * 24).map(|i| (i as f32 * 0.7).cos()).collect();
        for (name, orig) in [("a", &p8), ("b", &pf)] {
            let got = h.packed(name).unwrap();
            assert_eq!((got.n, got.k, got.taps), (orig.n, orig.k, orig.taps));
            let (mut o1, mut o2) = (vec![0f32; 5 * 40], vec![0f32; 5 * 40]);
            orig.apply(&x, 5, &mut o1, 1);
            got.apply(&x, 5, &mut o2, 1);
            assert_eq!(o1, o2, "{name}");
        }
        assert_eq!(h.vector("v").unwrap(), [1.0, 2.0, 3.0]);
        assert_eq!(h.ints("c").unwrap(), [7, -8]);
        assert!(matches!(h.entries.get("g"), Some(Entry::Blob(b)) if &b[..] == &b"hello"[..]));
        fs::remove_file(path).ok();
    }
}
