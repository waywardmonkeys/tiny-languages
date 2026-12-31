//! CLI binary translator: Classic 68K Mac (`meta.json` from `mac68k_decompile.py`)
//! -> statically verified `execution_tape` binary (`.tape`) + optional disassembly!

use execution_tape::disasm::disassemble;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use tiny_m68k::translator::{CodeSegment, Mac68kImage, translate_image};

/// Minimal, zero-dependency JSON reader for the deterministic `meta.json`
/// emitted by `mac68k_decompile.py`.
fn load_meta_json(path: &PathBuf) -> Result<Mac68kImage, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let root = parse_json(&text)?;
    let obj = root.as_obj()?;

    let name = obj
        .get("app_name")
        .and_then(JVal::as_str)
        .unwrap_or("mac68k")
        .to_string();
    let entry_point = obj
        .get("entry_point")
        .and_then(JVal::as_u64)
        .ok_or("missing entry_point")? as u32;
    let a5_addr = obj
        .get("a5_addr")
        .and_then(JVal::as_u64)
        .ok_or("missing a5_addr")? as u32;
    let below_a5 = obj.get("below_a5").and_then(JVal::as_u64).unwrap_or(0) as u32;
    let a5_above_file = obj
        .get("a5_above_file")
        .and_then(JVal::as_str)
        .ok_or("missing a5_above_file")?;
    let a5_above = fs::read(a5_above_file)?;

    let mut segments = Vec::new();
    for seg_v in obj
        .get("segments")
        .and_then(JVal::as_arr)
        .ok_or("missing segments")?
    {
        let so = seg_v.as_obj()?;
        let id = so.get("id").and_then(JVal::as_u64).ok_or("seg id")? as u16;
        let sname = so
            .get("name")
            .and_then(JVal::as_str)
            .ok_or("seg name")?
            .to_string();
        let base = so.get("base").and_then(JVal::as_u64).ok_or("seg base")? as u32;
        let file = so.get("file").and_then(JVal::as_str).ok_or("seg file")?;
        let bytes = fs::read(file)?;
        segments.push(CodeSegment {
            id,
            name: sname,
            base,
            bytes,
        });
    }

    let mut jt_targets = Vec::new();
    if let Some(jts) = obj.get("jt_entries").and_then(JVal::as_arr) {
        for jv in jts {
            let jo = jv.as_obj()?;
            if jo.get("in_bounds").and_then(JVal::as_bool) != Some(true) {
                continue;
            }
            let jt_addr = jo.get("jt_addr").and_then(JVal::as_u64).unwrap_or(0) as u32;
            let target_addr = jo.get("target_addr").and_then(JVal::as_u64).unwrap_or(0) as u32;
            jt_targets.push((jt_addr, target_addr, None));
        }
    }

    let mut glue_wrappers = HashMap::new();
    if let Some(glues) = obj.get("glue_wrappers").and_then(JVal::as_arr) {
        for gv in glues {
            let go = gv.as_obj()?;
            let addr = go.get("addr").and_then(JVal::as_u64).unwrap_or(0) as u32;
            let gname = go
                .get("name")
                .and_then(JVal::as_str)
                .unwrap_or("Mac_Glue")
                .to_string();
            let mut traps = Vec::new();
            if let Some(tarr) = go.get("traps").and_then(JVal::as_arr) {
                for tv in tarr {
                    if let Some(ts) = tv.as_str()
                        && let Ok(w) = u16::from_str_radix(ts.trim_start_matches("0x"), 16)
                    {
                        traps.push(w);
                    }
                }
            }
            glue_wrappers.insert(addr, (gname, traps));
        }
    }

    let mut named_addrs = HashMap::new();
    if let Some(ms) = obj.get("macsbug_symbols").and_then(JVal::as_arr) {
        for mv in ms {
            let mo = mv.as_obj()?;
            if let (Some(addr), Some(sname)) = (
                mo.get("addr").and_then(JVal::as_u64),
                mo.get("name").and_then(JVal::as_str),
            ) {
                named_addrs.insert(addr as u32, sname.to_string());
            }
        }
    }

    if let Some(extras) = obj.get("extra_entries").and_then(JVal::as_arr) {
        for ev in extras {
            if let Some(addr) = ev.as_u64() {
                named_addrs
                    .entry(addr as u32)
                    .or_insert_with(|| format!("reloc_{addr:06x}"));
            }
        }
    }

    Ok(Mac68kImage {
        name,
        entry_point,
        a5_addr,
        below_a5,
        a5_above,
        segments,
        jt_targets,
        glue_wrappers,
        named_addrs,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut meta_path: Option<PathBuf> = None;
    let mut emit_tape: Option<PathBuf> = None;
    let mut disasm_path: Option<PathBuf> = None;
    let mut run_after = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "tiny_m68k --meta <meta.json> [--emit-tape <out.tape>] [--disasm <out.asm>]\n\
                     Directly translates Classic 68K Mac CODE segments into verified execution_tape bytecode."
                );
                return Ok(());
            }
            "--meta" => meta_path = Some(PathBuf::from(args.next().ok_or("--meta requires path")?)),
            "--emit-tape" => {
                emit_tape = Some(PathBuf::from(
                    args.next().ok_or("--emit-tape requires path")?,
                ))
            }
            "--run" => run_after = true,
            "--disasm" => {
                disasm_path = Some(PathBuf::from(args.next().ok_or("--disasm requires path")?))
            }
            other => {
                if meta_path.is_none() {
                    meta_path = Some(PathBuf::from(other));
                } else {
                    return Err(format!("unexpected arg: {other}").into());
                }
            }
        }
    }

    let mp = meta_path.ok_or("missing --meta <meta.json>")?;
    let image = load_meta_json(&mp)?;
    let translated = translate_image(&image).map_err(|e| format!("translate error: {e}"))?;

    if let Some(out) = emit_tape {
        let bytes = translated.verified.encode();
        fs::write(&out, &bytes)?;
        println!(
            "Wrote {} ({} B, {} 68K insns -> {} tape funcs, {} Mac A-line traps)",
            out.display(),
            bytes.len(),
            translated.translated_insns,
            translated.program.functions.len(),
            translated.external_traps.len(),
        );
    }
    if let Some(dp) = disasm_path {
        fs::write(&dp, format!("{}", disassemble(&translated.program)))?;
    }
    if run_after {
        use execution_tape::trace::TraceMask;
        use execution_tape::value::FuncRef;
        use execution_tape::vm::{Limits, Vm};
        use std::io;
        use std::sync::Arc;
        use tiny_c::runtime::{CHostState, DynamicCHost, extract_data_segment, find_entry_func};

        let verified = Arc::new(translated.verified);
        let data = extract_data_segment(verified.module());
        let entry = find_entry_func(verified.module());
        let state = CHostState::new(io::empty(), io::stdout(), &data);
        let mut trap_log: Vec<String> = Vec::new();
        let host = DynamicCHost::new(state).with_external(Box::new(move |_st, sym, args| {
            println!(
                "[68k-trap] {sym}(sp=0x{:x}, d0=0x{:x}, a0=0x{:x})",
                args[0], args[1], args[2]
            );
            trap_log.push(sym.to_string());
            Err(execution_tape::host::HostError::UnknownSymbol)
        }));
        let limits = Limits {
            fuel: 10_000_000,
            max_host_calls: 10_000_000,
            ..Limits::default()
        };
        let mut vm = Vm::new(host, limits);
        let unit = vm.install(verified)?;
        match vm.run(FuncRef::new(unit, entry), &[], TraceMask::NONE, None) {
            Ok(rets) => println!("68K tape finished: {rets:?}"),
            Err(trap) => println!("68K tape trapped cleanly: {trap}"),
        }
    }
    Ok(())
}

// ============================================================================
// Tiny zero-dependency JSON parser for meta.json
// ============================================================================
#[derive(Debug)]
enum JVal {
    Null,
    Bool(bool),
    Num(i64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(HashMap<String, JVal>),
}

impl JVal {
    fn as_obj(&self) -> Result<&HashMap<String, JVal>, &'static str> {
        match self {
            JVal::Obj(m) => Ok(m),
            _ => Err("expected JSON object"),
        }
    }
    fn as_arr(&self) -> Option<&[JVal]> {
        match self {
            JVal::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            JVal::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            JVal::Num(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            JVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

struct JParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn parse_val(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("unexpected EOF in JSON".into());
        }
        match self.b[self.i] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JVal::Str(self.parse_str()?)),
            b't' => {
                self.i += 4;
                Ok(JVal::Bool(true))
            }
            b'f' => {
                self.i += 5;
                Ok(JVal::Bool(false))
            }
            b'n' => {
                self.i += 4;
                Ok(JVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected JSON byte: {}", c as char)),
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.i += 1; // skip '"'
        let mut s = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(s);
            }
            if c == b'\\' && self.i < self.b.len() {
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    _ => s.push(esc as char),
                }
            } else {
                s.push(c as char);
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_num(&mut self) -> Result<JVal, String> {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        Ok(JVal::Num(s.parse::<i64>().map_err(|e| e.to_string())?))
    }

    fn parse_arr(&mut self) -> Result<JVal, String> {
        self.i += 1; // '['
        let mut arr = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b']') {
                self.i += 1;
                return Ok(JVal::Arr(arr));
            }
            arr.push(self.parse_val()?);
            self.skip_ws();
            if self.b.get(self.i) == Some(&b',') {
                self.i += 1;
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JVal, String> {
        self.i += 1; // '{'
        let mut map = HashMap::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b'}') {
                self.i += 1;
                return Ok(JVal::Obj(map));
            }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) == Some(&b':') {
                self.i += 1;
            }
            let v = self.parse_val()?;
            map.insert(k, v);
            self.skip_ws();
            if self.b.get(self.i) == Some(&b',') {
                self.i += 1;
            }
        }
    }
}

fn parse_json(text: &str) -> Result<JVal, String> {
    JParser {
        b: text.as_bytes(),
        i: 0,
    }
    .parse_val()
}
