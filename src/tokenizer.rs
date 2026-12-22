//! Byte-level BPE tokenizer (GPT-2 style: Digits split, then the ByteLevel regex),
//! matching the Hugging Face `tokenizers` behaviour for the FarmBot model.
use std::collections::{HashMap, HashSet};

pub struct Bpe {
    vocab: HashMap<String, u32>,
    pieces: Vec<String>,
    ranks: HashMap<(String, String), usize>,
    specials: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
    to_char: [char; 256],
    from_char: HashMap<char, u8>,
}

fn byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let keep: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut to = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0u32..256 {
        let c = if keep.contains(&b) {
            b
        } else {
            extra += 1;
            255 + extra
        };
        to[b as usize] = char::from_u32(c).unwrap();
    }
    let from = to.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
    (to, from)
}

fn pretokens(s: &[char]) -> Vec<String> {
    let n = s.len();
    let (mut out, mut i) = (Vec::new(), 0);
    let is_l = |c: char| c.is_alphabetic();
    let is_n = |c: char| c.is_numeric();
    let is_ws = |c: char| c.is_whitespace();
    while i < n {
        if s[i] == '\'' {
            let mut hit = 0;
            for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
                let l = suf.chars().count();
                if i + 1 + l <= n && s[i + 1..i + 1 + l].iter().copied().eq(suf.chars()) {
                    hit = l;
                    break;
                }
            }
            if hit > 0 {
                out.push(s[i..i + 1 + hit].iter().collect());
                i += 1 + hit;
                continue;
            }
        }
        let start = i;
        let mut j = i;
        if s[i] == ' ' && i + 1 < n && !is_ws(s[i + 1]) {
            j = i + 1;
        }
        let d = s[j];
        if is_l(d) {
            while j < n && is_l(s[j]) {
                j += 1;
            }
        } else if is_n(d) {
            while j < n && is_n(s[j]) {
                j += 1;
            }
        } else if !is_ws(d) {
            while j < n && !is_ws(s[j]) && !is_l(s[j]) && !is_n(s[j]) {
                j += 1;
            }
        } else {
            let mut e = i;
            while e < n && is_ws(s[e]) {
                e += 1;
            }
            let end = if e < n && e - i > 1 { e - 1 } else { e };
            out.push(s[i..end].iter().collect());
            i = end;
            continue;
        }
        out.push(s[start..j].iter().collect());
        i = j;
    }
    out
}

impl Bpe {
    /// Reads the file made by tools/llama_convert.py (#vocab, #merges, #special sections).
    pub fn load(text: &str) -> Result<Bpe, String> {
        let (to_char, from_char) = byte_tables();
        let (mut vocab, mut ranks, mut specials) = (HashMap::new(), HashMap::new(), Vec::new());
        let mut section = "";
        for line in text.lines() {
            // only these exact lines are headers; other lines may start with '#' (the token "#")
            if matches!(line, "#vocab" | "#merges" | "#special") {
                section = match line {
                    "#vocab" => "v",
                    "#merges" => "m",
                    _ => "s",
                };
                continue;
            }
            match section {
                "v" | "s" => {
                    let (tok, id) = line.rsplit_once('\t').ok_or("bad vocab line")?;
                    let id: u32 = id.parse().map_err(|_| "bad id")?;
                    if section == "v" {
                        vocab.insert(tok.to_string(), id);
                    } else {
                        specials.push((tok.to_string(), id));
                    }
                }
                "m" => {
                    let (a, b) = line.split_once(' ').ok_or("bad merge line")?;
                    let rank = ranks.len();
                    ranks.insert((a.to_string(), b.to_string()), rank);
                }
                _ => return Err("tokenizer file has no section header".to_string()),
            }
        }
        let max = vocab.values().chain(specials.iter().map(|(_, i)| i)).copied().max().ok_or("empty vocabulary")?;
        let mut pieces = vec![String::new(); max as usize + 1];
        for (t, &i) in &vocab {
            pieces[i as usize] = t.clone();
        }
        for (t, i) in &specials {
            pieces[*i as usize] = t.clone();
        }
        let special_ids = specials.iter().map(|(_, i)| *i).collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Ok(Bpe { vocab, pieces, ranks, specials, special_ids, to_char, from_char })
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.specials.iter().find(|(t, _)| t == name).map(|(_, i)| *i)
    }

    fn bpe(&self, word: &str) -> Vec<u32> {
        let mut sym: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..sym.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(sym[i].clone(), sym[i + 1].clone())) {
                    if best.map_or(true, |b| r < b.0) {
                        best = Some((r, i));
                    }
                }
            }
            match best {
                None => break,
                Some((_, i)) => {
                    let merged = format!("{}{}", sym[i], sym[i + 1]);
                    sym[i] = merged;
                    sym.remove(i + 1);
                }
            }
        }
        sym.iter().filter_map(|s| self.vocab.get(s).copied()).collect()
    }

    fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut pieces: Vec<Vec<char>> = Vec::new();
        let mut cur: Vec<char> = Vec::new();
        for c in text.chars() {
            if c.is_numeric() {
                if !cur.is_empty() {
                    pieces.push(std::mem::take(&mut cur));
                }
                pieces.push(vec![c]);
            } else {
                cur.push(c);
            }
        }
        if !cur.is_empty() {
            pieces.push(cur);
        }
        let mut out = Vec::new();
        for chunk in pieces {
            for tok in pretokens(&chunk) {
                let mapped: String = tok.bytes().map(|b| self.to_char[b as usize]).collect();
                out.extend(self.bpe(&mapped));
            }
        }
        out
    }

    /// Text -> ids; special tokens such as <|end|> written in the text become their ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let (mut out, mut rest) = (Vec::new(), text);
        while !rest.is_empty() {
            let mut hit: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str()) {
                    if hit.map_or(true, |h| p < h.0) {
                        hit = Some((p, s.as_str(), *id));
                    }
                }
            }
            match hit {
                Some((p, s, id)) => {
                    out.extend(self.encode_plain(&rest[..p]));
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    out.extend(self.encode_plain(rest));
                    break;
                }
            }
        }
        out
    }

    /// Ids -> text, special tokens skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            if let Some(p) = self.pieces.get(id as usize) {
                bytes.extend(p.chars().filter_map(|c| self.from_char.get(&c).copied()));
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Bpe {
        let mut text = String::from("#vocab\n");
        let (to, _) = byte_tables();
        let mut id = 0;
        for b in 0..256usize {
            text.push_str(&format!("{}\t{}\n", to[b], id));
            id += 1;
        }
        let space = to[b' ' as usize];
        text.push_str(&format!("h{}\t{}\n", 'i', id));
        text.push_str(&format!("{}h\t{}\n", space, id + 1));
        text.push_str(&format!("#merges\nh i\n#special\n<|end|>\t{}\n", id + 2));
        Bpe::load(&text).unwrap()
    }

    #[test]
    fn pretokenizes_like_gpt2() {
        let t = |s: &str| pretokens(&s.chars().collect::<Vec<_>>());
        assert_eq!(t("Sannu, ina kwana?"), ["Sannu", ",", " ina", " kwana", "?"]);
        assert_eq!(t("it's  ok\n"), ["it", "'s", " ", " ok", "\n"]);
    }

    #[test]
    fn encodes_merges_specials_and_decodes() {
        let b = tiny();
        let ids = b.encode("hi hi<|end|>x");
        assert_eq!(ids.len(), 5);
        assert_eq!(ids[3], 258);
        assert_eq!(b.decode(&ids), "hi hix".replace("hi hix", "hi hix"));
    }
}
