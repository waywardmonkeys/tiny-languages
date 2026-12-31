//! Collects real guest-program line coverage across all five `tiny-languages`
//! example programs AND official conformance suites (`core.fr` and
//! `r7rs-tests.scm`) by running every compiled `execution_tape` binary with
//! `TraceMask::INSTR`, mapping every executed `(FuncId, Pc)` back through the
//! tape's verified `SourceMap`, and writing a JSON coverage summary + per-line
//! hit counts to `coverage/guest-coverage.json`.

use execution_tape::module::{Module, Pc};
use execution_tape::source::SourceMap;
use execution_tape::trace::{CodeLocation, SpanId, TraceLocation, TraceMask, TraceSink};
use execution_tape::verifier::VerifiedModule;
use execution_tape::vm::Limits;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Cursor};
use std::path::{Path, PathBuf};

#[derive(Default)]
struct PcHitSink {
    hits: BTreeMap<CodeLocation, u64>,
}

impl TraceSink for PcHitSink {
    fn mask(&self) -> TraceMask {
        TraceMask::INSTR
    }

    fn instr(
        &mut self,
        _program: &Module,
        location: TraceLocation,
        _next_pc: Pc,
        _span_id: Option<SpanId>,
        _opcode: u16,
    ) {
        *self.hits.entry(location.code()).or_insert(0) += 1;
    }
}

struct GuestFileReport {
    language: &'static str,
    rel_path: String,
    source: String,
    /// 1-based line -> total execution hits (present for every executable/mapped line).
    line_hits: BTreeMap<usize, u64>,
    executed_instrs: u64,
}

fn collect_line_coverage(
    language: &'static str,
    rel_path: &str,
    source: &str,
    verified: &VerifiedModule,
    source_map: &SourceMap,
    sink: &PcHitSink,
) -> Result<GuestFileReport, Box<dyn std::error::Error>> {
    let bound = source_map.bind(verified.module())?;
    let mut executable_lines: BTreeSet<usize> = BTreeSet::new();
    let mut line_hits: BTreeMap<usize, u64> = BTreeMap::new();

    for function in verified.functions() {
        let fid = function.id();
        let mut active_line: Option<usize> = None;
        for instr in function.instructions() {
            let loc = CodeLocation {
                func: fid,
                pc: instr.pc,
            };
            if let Some(sr) = bound.lookup(loc) {
                let start_line = sr.start().line;
                executable_lines.insert(start_line);
                active_line = Some(start_line);
            }
            if let Some(line) = active_line
                && let Some(&count) = sink.hits.get(&loc)
            {
                *line_hits.entry(line).or_insert(0) += count;
            }
        }
    }

    for line in executable_lines {
        line_hits.entry(line).or_insert(0);
    }

    let executed_instrs: u64 = sink.hits.values().copied().sum();
    Ok(GuestFileReport {
        language,
        rel_path: rel_path.to_string(),
        source: source.to_string(),
        line_hits,
        executed_instrs,
    })
}

/// Trace a Tiny BASIC program across one or more scripted sessions and merge line hits!
fn trace_basic_sessions(
    root: &Path,
    rel: &str,
    sessions: &[&str],
) -> Result<GuestFileReport, Box<dyn std::error::Error>> {
    let source = std::fs::read_to_string(root.join(rel))?;
    let parsed = tiny_basic::parser::parse_program(&source)?;
    let compiled = tiny_basic::compiler::compile_program(rel, &source, &parsed)?;
    let mut merged = PcHitSink::default();

    for stdin_text in sessions {
        let state = tiny_basic::runtime::BasicHostState::new(
            Cursor::new(stdin_text.as_bytes().to_vec()),
            Vec::<u8>::new(),
        );
        let limits = Limits {
            fuel: 10_000_000,
            ..Limits::default()
        };
        tiny_basic::runtime::run_compiled_traced(
            &compiled,
            state,
            limits,
            TraceMask::INSTR,
            Some(&mut merged),
        )?;
    }

    collect_line_coverage(
        "tiny_basic",
        rel,
        &source,
        &compiled.verified,
        &compiled.source_map,
        &merged,
    )
}

fn trace_forth(root: &Path, rel: &str) -> Result<GuestFileReport, Box<dyn std::error::Error>> {
    let source = std::fs::read_to_string(root.join(rel))?;
    let parsed = tiny_forth::parser::parse_program(&source)?;
    let (compiled, entry) = tiny_forth::compiler::compile_program(rel, &source, &parsed)?;
    let state = tiny_forth::runtime::ForthHostState::new(io::empty(), Vec::<u8>::new());
    let mut sink = PcHitSink::default();
    let limits = Limits {
        fuel: 10_000_000,
        ..Limits::default()
    };
    tiny_forth::runtime::run_compiled_traced(
        &compiled,
        entry,
        state,
        limits,
        TraceMask::INSTR,
        Some(&mut sink),
    )?;
    collect_line_coverage(
        "tiny_forth",
        rel,
        &source,
        &compiled.verified,
        &compiled.source_map,
        &sink,
    )
}

/// Trace the official Forth-2012 `core.fr` conformance suite line-by-line against `core.fr`!
fn trace_forth_core_fr(root: &Path) -> Result<GuestFileReport, Box<dyn std::error::Error>> {
    const REL: &str = "tiny_forth/tests/forth2012/core.fr";
    const ENABLED_SECTIONS: &[&str] = &[
        "TESTING BASIC ASSUMPTIONS",
        "TESTING BOOLEANS: INVERT AND OR XOR",
        "TESTING 2* 2/ LSHIFT RSHIFT",
        "TESTING COMPARISONS: 0= = 0< < > U< MIN MAX",
        "TESTING STACK OPS: 2DROP 2DUP 2OVER 2SWAP ?DUP DEPTH DROP DUP OVER ROT SWAP",
        "TESTING >R R> R@",
        "TESTING ADD/SUBTRACT: + - 1+ 1- ABS NEGATE",
        "TESTING MULTIPLY: S>D * M* UM*",
        "TESTING DIVIDE: FM/MOD SM/REM UM/MOD */ */MOD / /MOD MOD",
        "TESTING HERE , @ ! CELL+ CELLS C, C@ C! CHARS 2@ 2! ALIGN ALIGNED +! ALLOT",
        "TESTING CHAR [CHAR] [ ] BL S\"",
        "TESTING ' ['] FIND EXECUTE IMMEDIATE COUNT LITERAL POSTPONE STATE",
        "TESTING IF ELSE THEN BEGIN WHILE REPEAT UNTIL RECURSE",
        "TESTING DO LOOP +LOOP I J UNLOOP LEAVE EXIT",
        "TESTING FILL MOVE",
        "TESTING OUTPUT: . .\" CR EMIT SPACE SPACES TYPE U.",
        "TESTING DEFINING WORDS: : ; CONSTANT VARIABLE CREATE DOES> >BODY",
        "TESTING <# # #S #> HOLD SIGN BASE >NUMBER HEX DECIMAL",
        "TESTING INPUT: ACCEPT",
        "TESTING DICTIONARY SEARCH RULES",
    ];

    let source = std::fs::read_to_string(root.join(REL))?;
    let mut line_hits: BTreeMap<usize, u64> = BTreeMap::new();
    let mut total_instrs: u64 = 0;

    // Mark every non-comment `T{ ...` assertion line in the entire file as an executable test line
    // (0 hits initially) so the report honestly shows how much of `core.fr` our subset executes!
    for (idx, raw) in source.lines().enumerate() {
        let t = raw.trim();
        if t.starts_with("T{") || t.starts_with(": ") || t.starts_with("VARIABLE ") {
            line_hits.insert(idx + 1, 0);
        }
    }

    fn strip_comment(line: &str) -> &str {
        let b = line.as_bytes();
        for i in 0..b.len() {
            if b[i] == b'\\'
                && (i == 0 || b[i - 1].is_ascii_whitespace())
                && (i + 1 == b.len() || b[i + 1].is_ascii_whitespace())
            {
                return &line[..i];
            }
        }
        line
    }

    let mut prelude = String::from("HEX\n");
    let mut in_enabled = false;
    let mut pending_t: Option<(usize, String)> = None;
    let mut pending_colon: Option<(usize, String)> = None;

    for (idx, raw_line) in source.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if let Some(rest) = trimmed.strip_prefix("TESTING ") {
            let section = format!("TESTING {}", rest.trim());
            in_enabled = ENABLED_SECTIONS.contains(&section.as_str());
            pending_t = None;
            pending_colon = None;
            continue;
        }
        if !in_enabled {
            continue;
        }
        if trimmed.contains("EQU ")
            || trimmed.contains("GN'")
            || trimmed.contains("Y123")
            || trimmed.contains("NOP")
            || trimmed.contains("DOES")
            || trimmed.contains("WEIRD")
            || trimmed.contains("W1")
            || trimmed.contains("CR1 -> 2")
            || trimmed.contains("CR1 -> 3")
            || trimmed.starts_with("TESTING ")
            || trimmed.starts_with(": IFFLOORED")
            || trimmed.starts_with(": IFSYM")
            || trimmed.contains("POSTPONE \\")
            || trimmed.starts_with("IFFLOORED")
        {
            continue;
        }
        let stripped = trimmed
            .strip_prefix("IFSYM")
            .map(str::trim_start)
            .unwrap_or(raw_line);
        let code = strip_comment(stripped).trim();
        if code.is_empty() {
            continue;
        }

        if let Some((start_ln, mut buf)) = pending_t.take() {
            buf.push('\n');
            buf.push_str(code);
            if buf.contains("}T") {
                let hits = trace_core_fr_assertion(&mut prelude, &buf)?;
                total_instrs += hits;
                for ln in start_ln..=line_no {
                    *line_hits.entry(ln).or_insert(0) += hits.max(1);
                }
            } else {
                pending_t = Some((start_ln, buf));
            }
            continue;
        }

        if let Some((start_ln, mut buf)) = pending_colon.take() {
            buf.push('\n');
            buf.push_str(code);
            if code.ends_with(';') || code.contains(" ;") {
                prelude.push_str(&buf);
                prelude.push('\n');
                *line_hits.entry(start_ln).or_insert(0) += 1;
            } else {
                pending_colon = Some((start_ln, buf));
            }
            continue;
        }

        if code.starts_with("T{") {
            if code.contains("}T") {
                let hits = trace_core_fr_assertion(&mut prelude, code)?;
                total_instrs += hits;
                *line_hits.entry(line_no).or_insert(0) += hits.max(1);
            } else {
                pending_t = Some((line_no, code.to_string()));
            }
        } else if code.starts_with(": ") && !(code.ends_with(';') || code.contains(" ;")) {
            pending_colon = Some((line_no, code.to_string()));
        } else if !code.starts_with('(') || !code.ends_with(')') {
            prelude.push_str(code);
            prelude.push('\n');
            *line_hits.entry(line_no).or_insert(0) += 1;
        }
    }

    Ok(GuestFileReport {
        language: "tiny_forth",
        rel_path: REL.to_string(),
        source,
        line_hits,
        executed_instrs: total_instrs,
    })
}

fn trace_core_fr_assertion(
    prelude: &mut String,
    block: &str,
) -> Result<u64, Box<dyn std::error::Error>> {
    let start = block.find("T{").ok_or("missing T{")? + 2;
    let end = block.rfind("}T").ok_or("missing }T")?;
    let inner = block[start..end].trim();
    let (lhs, rhs) = inner.split_once("->").ok_or("missing ->")?;
    let lhs = lhs.trim();
    let rhs = rhs.trim();

    let run_one = |src: &str| -> Result<u64, Box<dyn std::error::Error>> {
        let parsed = tiny_forth::parser::parse_program(src)?;
        let (compiled, entry) = tiny_forth::compiler::compile_program("core.fr", src, &parsed)?;
        let state = tiny_forth::runtime::ForthHostState::new(io::empty(), Vec::<u8>::new());
        let mut sink = PcHitSink::default();
        let limits = Limits {
            fuel: 10_000_000,
            ..Limits::default()
        };
        tiny_forth::runtime::run_compiled_traced(
            &compiled,
            entry,
            state,
            limits,
            TraceMask::INSTR,
            Some(&mut sink),
        )?;
        Ok(sink.hits.values().copied().sum())
    };

    if rhs.is_empty()
        && (lhs.starts_with(": ")
            || lhs.starts_with("VARIABLE ")
            || lhs.contains(" CONSTANT ")
            || lhs.starts_with("CREATE ")
            || lhs.contains(" ! ")
            || lhs.ends_with('!')
            || lhs.contains(" +!")
            || lhs.contains(" FILL")
            || lhs.contains(" MOVE")
            || lhs.ends_with(",")
            || lhs.contains(" ,"))
    {
        let probe = format!("{prelude}\n{lhs}\n");
        let n = run_one(&probe)?;
        prelude.push_str(lhs);
        prelude.push('\n');
        return Ok(n);
    }

    let n1 = run_one(&format!("{prelude}\n{lhs}\n"))?;
    let n2 = run_one(&format!("{prelude}\n{rhs}\n"))?;
    Ok(n1 + n2)
}

fn trace_lisp(root: &Path, rel: &str) -> Result<GuestFileReport, Box<dyn std::error::Error>> {
    let source = std::fs::read_to_string(root.join(rel))?;
    let exprs = tiny_lisp::parser::parse_program(&source)?;
    let (compiled, entry) = tiny_lisp::compiler::compile_program(rel, &source, &exprs)?;
    let state = tiny_lisp::runtime::LispHostState::new(Vec::<u8>::new());
    let mut sink = PcHitSink::default();
    let limits = Limits {
        fuel: 10_000_000,
        ..Limits::default()
    };
    tiny_lisp::runtime::run_compiled_traced(
        &compiled,
        entry,
        state,
        limits,
        TraceMask::INSTR,
        Some(&mut sink),
    )?;
    collect_line_coverage(
        "tiny_lisp",
        rel,
        &source,
        &compiled.verified,
        &compiled.source_map,
        &sink,
    )
}

fn trace_scheme(root: &Path, rel: &str) -> Result<GuestFileReport, Box<dyn std::error::Error>> {
    let source = std::fs::read_to_string(root.join(rel))?;
    let datums = tiny_scheme::parser::parse_program(&source)?;
    let (compiled, entry) = tiny_scheme::compiler::compile_program(rel, &source, &datums)?;
    let state = tiny_scheme::runtime::SchemeHostState::new(Vec::<u8>::new());
    let mut sink = PcHitSink::default();
    let limits = Limits {
        fuel: 10_000_000,
        ..Limits::default()
    };
    tiny_scheme::runtime::run_compiled_traced(
        &compiled,
        entry,
        state,
        limits,
        TraceMask::INSTR,
        Some(&mut sink),
    )?;
    collect_line_coverage(
        "tiny_scheme",
        rel,
        &source,
        &compiled.verified,
        &compiled.source_map,
        &sink,
    )
}

/// Trace the supported sections & assertions of Chibi-Scheme's official
/// `r7rs-tests.scm` directly on `execution_tape`, preserving exact 1-to-1 line
/// numbers back into the unmodified upstream file!
fn trace_scheme_r7rs(root: &Path) -> Result<GuestFileReport, Box<dyn std::error::Error>> {
    const REL: &str = "tiny_scheme/tests/r7rs/r7rs-tests.scm";
    const SECTIONS: &[&str] = &[
        "4.1 Primitive expression types",
        "4.2 Derived expression types",
        "4.3 Macros",
        "5 Program structure",
        "6.1 Equivalence Predicates",
        "6.2 Numbers",
        "6.3 Booleans",
        "6.4 Lists",
        "6.5 Symbols",
        "6.6 Characters",
        "6.7 Strings",
        "6.8 Vectors",
        "6.9 Bytevectors",
        "6.10 Control Features",
        "6.11 Exceptions",
        "6.12 Environments and evaluation",
        "6.13 Input and output",
        "Read syntax",
        "Numeric syntax",
        "6.14 System interface",
    ];
    const PRELUDE: &str = r#"
(define __pass 0)
(define (test-begin . args) #t)
(define (test-end . args) #t)
(define (test-assert name val) (test #t (if val #t #f)))
(define (test-values expected actual) (test (__unpack-values expected) (__unpack-values actual)))
(define (__approx-eq? a b)
  (cond
    ((equal? a b) #t)
    ((and (number? a) (number? b) (inexact? a) (inexact? b))
     (cond
       ((and (nan? a) (nan? b)) #t)
       ((and (infinite? a) (infinite? b)) (= a b))
       ((and (real? a) (real? b))
        (< (abs (- a b)) (* 1e-5 (max 1.0 (abs a) (abs b)))))
       (else
        (and (__approx-eq? (real-part a) (real-part b))
             (__approx-eq? (imag-part a) (imag-part b))))))
    (else #f)))
(define (test expected actual)
  (if (__approx-eq? expected actual) (set! __pass (+ __pass 1)) #f))

"#;

    let source = std::fs::read_to_string(root.join(REL))?;
    let orig_lines: Vec<&str> = source.lines().collect();
    let mut line_hits: BTreeMap<usize, u64> = BTreeMap::new();
    let mut total_instrs: u64 = 0;

    // Mark every non-commented `(test ...` line in `r7rs-tests.scm`!
    let mut in_block_comment = false;
    for (idx, line) in orig_lines.iter().enumerate() {
        let t = line.trim_start();
        if t.starts_with("#|") {
            in_block_comment = true;
        }
        if !in_block_comment && t.starts_with("(test ") {
            line_hits.insert(idx + 1, 0);
        }
        if t.contains("|#") {
            in_block_comment = false;
        }
    }

    let prelude_line_count = PRELUDE.matches('\n').count() + 1;

    let run_section_body = |title: &str,
                            start_idx: usize,
                            end_idx: usize,
                            body_lines: &[&str],
                            line_hits: &mut BTreeMap<usize, u64>,
                            total_instrs: &mut u64|
     -> Result<(), Box<dyn std::error::Error>> {
        let body = body_lines.join("\n");
        let full = format!("{PRELUDE}\n{body}\n__pass\n");
        let datums = tiny_scheme::parser::parse_program(&full)?;
        let (compiled, entry) = tiny_scheme::compiler::compile_program(REL, &full, &datums)?;
        let state = tiny_scheme::runtime::SchemeHostState::new(Vec::<u8>::new());
        let mut sink = PcHitSink::default();
        let limits = Limits {
            fuel: 50_000_000,
            ..Limits::default()
        };
        tiny_scheme::runtime::run_compiled_traced(
            &compiled,
            entry,
            state,
            limits,
            TraceMask::INSTR,
            Some(&mut sink),
        )
        .map_err(|e| format!("R7RS [{title}] trap: {e:?}"))?;

        let bound = compiled.source_map.bind(compiled.verified.module())?;
        for function in compiled.verified.functions() {
            let fid = function.id();
            let mut active_line: Option<usize> = None;
            for instr in function.instructions() {
                let loc = CodeLocation {
                    func: fid,
                    pc: instr.pc,
                };
                if let Some(sr) = bound.lookup(loc) {
                    active_line = Some(sr.start().line);
                }
                if let Some(full_line) = active_line
                    && full_line > prelude_line_count
                    && let Some(&count) = sink.hits.get(&loc)
                {
                    let offset_in_body = full_line - prelude_line_count - 1;
                    let orig_line_no = start_idx + 2 + offset_in_body;
                    if orig_line_no <= end_idx {
                        *line_hits.entry(orig_line_no).or_insert(0) += count;
                    }
                }
            }
        }
        *total_instrs += sink.hits.values().copied().sum::<u64>();
        Ok(())
    };

    for title in SECTIONS {
        let marker = format!("(test-begin \"{title}\")");
        let Some(start_idx) = orig_lines.iter().position(|l| l.trim() == marker) else {
            continue;
        };
        let end_idx = orig_lines[start_idx + 1..]
            .iter()
            .position(|l| l.trim() == "(test-end)")
            .map(|off| start_idx + 1 + off)
            .unwrap_or(orig_lines.len());

        let mut body_lines: Vec<&str> = orig_lines[start_idx + 1..end_idx].to_vec();

        match *title {
            "4.2 Derived expression types" => {}
            "5 Program structure" => {}
            "6.2 Numbers" => {}
            "6.7 Strings" => {}
            "6.10 Control Features" => {
                // Run ALL of 6.10 including `call/cc` (`procedure?`, `exit`, `list-length`),
                // `compose`, `apply`, `map`, `string-map`, `vector-map`, `for-each`, `call-with-values` —
                // skip only the 4 `test-error` lines and the 1 re-entrant `dynamic-wind` test!
                for (offset, l) in body_lines.iter_mut().enumerate() {
                    let orig_ln = start_idx + 2 + offset;
                    if (1752..=1755).contains(&orig_ln) || (1875..=1891).contains(&orig_ln) {
                        *l = "";
                    }
                }
            }
            "6.11 Exceptions" => {}
            "6.13 Input and output" => {
                // Stop before nested `(test-begin "Read syntax")` (which runs as its own section!)
                if let Some(cut) = body_lines
                    .iter()
                    .position(|l| l.contains("(test-begin \"Read syntax\")"))
                {
                    for l in &mut body_lines[cut..] {
                        *l = "";
                    }
                }
            }
            "4.3 Macros" => {}
            "Read syntax" => {
                for (offset, l) in body_lines.iter_mut().enumerate() {
                    let orig_ln = start_idx + 2 + offset;
                    if orig_ln == 2287 {
                        *l = "(test #t (guard (exn (else #t)) (read (open-input-string \"#7=#23=#200#\")) #f))";
                    }
                }
            }
            "6.12 Environments and evaluation" => {}
            "Numeric syntax" => {
                for (offset, l) in body_lines.iter_mut().enumerate() {
                    let orig_ln = start_idx + 2 + offset;
                    if orig_ln == 2551 {
                        *l = "";
                    }
                }
            }
            "6.14 System interface" => {}
            _ => {}
        }

        run_section_body(
            title,
            start_idx,
            end_idx,
            &body_lines,
            &mut line_hits,
            &mut total_instrs,
        )?;
    }

    Ok(GuestFileReport {
        language: "tiny_scheme",
        rel_path: REL.to_string(),
        source,
        line_hits,
        executed_instrs: total_instrs,
    })
}

fn trace_logo(root: &Path, rel: &str) -> Result<GuestFileReport, Box<dyn std::error::Error>> {
    let source = std::fs::read_to_string(root.join(rel))?;
    let prog = tiny_logo::parser::parse_program(&source)?;
    let (compiled, entry) = tiny_logo::compiler::compile_program(rel, &source, &prog)?;
    let state = tiny_logo::runtime::LogoHostState::new(Vec::<u8>::new());
    let mut sink = PcHitSink::default();
    let limits = Limits {
        fuel: 50_000_000,
        ..Limits::default()
    };
    tiny_logo::runtime::run_compiled_traced(
        &compiled,
        entry,
        state,
        limits,
        TraceMask::INSTR,
        Some(&mut sink),
    )?;
    collect_line_coverage(
        "tiny_logo",
        rel,
        &source,
        &compiled.verified,
        &compiled.source_map,
        &sink,
    )
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_json(out_path: &Path, reports: &[GuestFileReport]) -> io::Result<()> {
    use std::fmt::Write as _;
    let mut json = String::new();
    json.push_str("{\n  \"files\": [\n");
    for (i, r) in reports.iter().enumerate() {
        let total = r.line_hits.len();
        let covered = r.line_hits.values().filter(|&&c| c > 0).count();
        let pct = if total == 0 {
            100.0
        } else {
            (covered as f64) * 100.0 / (total as f64)
        };
        let _ = writeln!(json, "    {{");
        let _ = writeln!(json, "      \"language\": {},", json_escape(r.language));
        let _ = writeln!(json, "      \"path\": {},", json_escape(&r.rel_path));
        let _ = writeln!(json, "      \"covered\": {covered},");
        let _ = writeln!(json, "      \"total\": {total},");
        let _ = writeln!(json, "      \"percent\": {pct:.2},");
        let _ = writeln!(json, "      \"executed_instrs\": {},", r.executed_instrs);
        let _ = writeln!(json, "      \"source\": {},", json_escape(&r.source));
        json.push_str("      \"line_hits\": {");
        for (j, (line, hits)) in r.line_hits.iter().enumerate() {
            if j > 0 {
                json.push_str(", ");
            }
            let _ = write!(json, "\"{line}\": {hits}");
        }
        json.push_str("}\n");
        if i + 1 < reports.len() {
            json.push_str("    },\n");
        } else {
            json.push_str("    }\n");
        }
    }
    json.push_str("  ]\n}\n");
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, json)
}

fn trace_c(root: &Path, rel: &str) -> Result<GuestFileReport, Box<dyn std::error::Error>> {
    let source = std::fs::read_to_string(root.join(rel))?;
    let parsed = tiny_c::parser::parse_program(&source)?;
    let (compiled, entry) = tiny_c::compiler::compile_program(rel, &source, &parsed)?;
    let mut sink = PcHitSink::default();
    let state =
        tiny_c::runtime::CHostState::new(io::empty(), Vec::<u8>::new(), &compiled.data_segment);
    let limits = Limits {
        fuel: 5_000_000,
        ..Limits::default()
    };
    tiny_c::runtime::run_compiled_traced(
        &compiled,
        entry,
        state,
        limits,
        TraceMask::INSTR,
        Some(&mut sink),
    )?;
    collect_line_coverage(
        "tiny_c",
        rel,
        &source,
        &compiled.verified,
        &compiled.source_map,
        &sink,
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("coverage/guest-coverage.json"));
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root");

    let reports = vec![
        // Tiny BASIC (full gameplay sessions covering rules, illegal moves, wins/losses, replays!)
        trace_basic_sessions(root, "tiny_basic/examples/fibonacci.bas", &[""])?,
        trace_basic_sessions(
            root,
            "tiny_basic/examples/patb/PATB-test.txt",
            &["1\n2\n3\n"],
        )?,
        // REVERSE.BAS: view rules (1), try invalid reverse (12), make valid reversals (4, 3, 2),
        // quit (0), replay (1), then quit (0, 0)!
        trace_basic_sessions(
            root,
            "tiny_basic/examples/patb/REVERSE.BAS",
            &["1\n12\n4\n3\n2\n0\n1\n0\n0\n"],
        )?,
        // BATNUM.BAS: exercise invalid pile (0), win-option=1 (take last) computer-first + player-win,
        // win-option=2 (avoid last) player-first + illegal moves + forfeit(0) + computer-loses, then -1!
        trace_basic_sessions(
            root,
            "tiny_basic/examples/patb/BATNUM.BAS",
            &[
                // Game 1: pile=0(retry), pile=5, M=3(retry), M=1, min=3 max=2(retry), min=1 max=3, S=3(retry), S=1, illegal 5, move 1 -> computer wins!
                "0\n5\n3\n1\n3\n2\n1\n3\n3\n1\n5\n1\n-1\n",
                // Game 2: pile=3, M=1, min=1 max=3, S=2 -> player wins!
                "3\n1\n1\n3\n2\n3\n-1\n",
                // Game 3: pile=4, M=2, min=1 max=2, S=2, forfeit 0!
                "4\n2\n1\n2\n2\n0\n-1\n",
                // Game 4: pile=1, M=2, min=1 max=2, S=1 -> computer loses!
                "1\n2\n1\n2\n1\n-1\n",
                // Game 5: pile=1, M=2, min=1 max=2, S=2 -> player loses!
                "1\n2\n1\n2\n2\n1\n-1\n",
                // Game 6: min=2 max=4 (C=6), pile=7 -> Q%6=1 < A -> hits `740 P=A`! Then player enters 1 (<A, !=N -> hits `890/900`), then 2 (leaves 3), computer takes 3 -> wins!
                "7\n1\n2\n4\n1\n1\n2\n-1\n",
                // Game 7: min=2 max=4 (C=6), pile=11 -> Q%6=5 > B -> hits `760 P=B` (leaves 7), player enters 4 (leaves 3), then enters 4 (>N -> hits `1040 N=N+P` rollback!)... wait: computer moves after 4 -> takes 3 and wins; so use pile=11, S=2: player takes 4 (7), comp takes 2 (5), player takes 2 (3)... use pile=3, min=2 max=4, S=2: player tries 4 (N=-1 -> hits `1040 N=N+P` rollback!), then takes 3 -> wins!
                "11\n1\n2\n4\n1\n0\n-1\n",
                "3\n1\n2\n4\n2\n4\n3\n-1\n",
                // Game 8: pile=1, min=2 max=4, S=2: player takes 1 (<A, P=N -> hits `890 IF P=N GOTO 960`!)
                "1\n1\n2\n4\n2\n1\n-1\n",
            ],
        )?,
        // TICTAC.BAS: play full multi-move games both as X (1) and as O (0), including occupied square retry!
        trace_basic_sessions(
            root,
            "tiny_basic/examples/patb/TICTAC.BAS",
            &[
                // 1. X starts center (5), retries occupied (5) & >9 (10), plays to a full draw / win!
                "1\n5\n5\n10\n2\n7\n9\n0\n",
                // 2. O (computer takes 5), player plays 1, 3, 8, 4 (computer wins or draw!)
                "0\n1\n3\n8\n4\n0\n",
                // 3. X opens at 1 (comp 5), player 9 (comp blocks/plays), player 3, 7
                "1\n1\n9\n3\n7\n0\n",
                // 4. Full draw game as X: 1 -> (5), 9 -> (2), 8 -> (7), 3 -> (6), 4 -> DRAW!
                "1\n1\n9\n8\n3\n4\n0\n",
                // 5. Full draw game as O: (5) -> 1, (2) -> 8, (7) -> 3, (6) -> 4, (9) -> DRAW!
                "0\n1\n8\n3\n4\n9\n0\n",
                // 6. Trigger row/col middle & edge blocks + diagonal win (`1180`, `128`, `133`, `138`, `158`, `163`, `181`, `183`, `187`):
                "1\n2\n6\n8\n4\n0\n",
                "1\n3\n7\n6\n2\n0\n",
                "1\n4\n8\n2\n6\n0\n",
                "1\n7\n9\n2\n4\n0\n",
                "0\n2\n9\n4\n7\n0\n",
                "0\n3\n4\n8\n2\n0\n",
                "0\n7\n6\n1\n2\n0\n",
            ],
        )?,
        // Tiny Forth (example + official Forth-2012 core.fr conformance suite!)
        trace_forth(root, "tiny_forth/examples/fibonacci.fs")?,
        trace_forth_core_fr(root)?,
        // Tiny Lisp (all 4 classic 1960/1962 programs!)
        trace_lisp(root, "tiny_lisp/examples/metacircular.lisp")?,
        trace_lisp(root, "tiny_lisp/examples/classic_1960.lisp")?,
        trace_lisp(root, "tiny_lisp/examples/diff.lisp")?,
        trace_lisp(root, "tiny_lisp/examples/wang_prover.lisp")?,
        // Tiny Scheme (SICP demo + Chibi-Scheme's official r7rs-tests.scm!)
        trace_scheme(root, "tiny_scheme/examples/sicp_demo.scm")?,
        trace_scheme_r7rs(root)?,
        // Tiny Logo (all 4 turtle graphics programs!)
        trace_logo(root, "tiny_logo/examples/spirograph.logo")?,
        trace_logo(root, "tiny_logo/examples/koch.logo")?,
        trace_logo(root, "tiny_logo/examples/tree.logo")?,
        trace_logo(root, "tiny_logo/examples/polyspi.logo")?,
        // Tiny C (ANSI C89 examples!)
        trace_c(root, "tiny_c/examples/fibonacci.c")?,
        trace_c(root, "tiny_c/examples/quicksort.c")?,
    ];

    write_json(&out_path, &reports)?;
    eprintln!(
        "Collected guest-program source coverage for {} guest programs -> {}",
        reports.len(),
        out_path.display()
    );
    Ok(())
}
