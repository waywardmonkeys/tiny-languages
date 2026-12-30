//! WebAssembly bindings exposing stateful interactive REPL sessions for all
//! five `tiny-languages` compilers (`tiny_basic`, `tiny_forth`, `tiny_lisp`,
//! `tiny_scheme`, `tiny_logo`) running on `execution_tape`.

use execution_tape::disasm::disassemble;
use execution_tape::program::{Pc, Program};
use execution_tape::trace::{SpanId, TraceLocation, TraceMask, TraceSink};
use execution_tape::vm::Limits;
use std::collections::{BTreeMap, HashMap};
use std::io;
use wasm_bindgen::prelude::*;

pub mod debug;
pub mod highlight;
pub mod host_bundle;
pub mod preflight;
use preflight::TapeHostCatalog;

const REPL_FUEL: u64 = 10_000_000;

/// `TraceSink` that counts total executed instructions and per-`(func, pc)` hits
/// so the browser disassembly inspector can annotate hot instructions!
#[derive(Default)]
struct InstrCounter {
    count: u64,
    hits: HashMap<(u32, u32), u64>,
}

impl TraceSink for InstrCounter {
    fn instr(
        &mut self,
        _program: &Program,
        loc: TraceLocation,
        _next_pc: Pc,
        _span_id: Option<SpanId>,
        _opcode: u16,
    ) {
        self.count += 1;
        *self.hits.entry((loc.func.0, loc.pc.0)).or_insert(0) += 1;
    }
}

impl InstrCounter {
    /// Render `disassemble(program)` annotated with `×N` execution hit counts on
    /// every executed PC!
    fn annotate_disasm(&self, program: &Program) -> String {
        let raw = format!("{}", disassemble(program));
        let mut out = String::with_capacity(raw.len() + 256);
        let mut cur_func: Option<u32> = None;
        for line in raw.lines() {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix("func f") {
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                cur_func = digits.parse::<u32>().ok();
                out.push_str(line);
                out.push('\n');
                continue;
            }
            if let Some(fid) = cur_func
                && let Some((pc_hex, _)) = trimmed.split_once(':')
                && !pc_hex.is_empty()
                && pc_hex.chars().all(|c| c.is_ascii_hexdigit())
                && let Ok(pc) = u32::from_str_radix(pc_hex, 16)
                && let Some(&n) = self.hits.get(&(fid, pc))
            {
                out.push_str(&format!("{line:<58} ; x{n}\n"));
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        out
    }
}

/// Supported languages in the browser REPL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Basic,
    Forth,
    Lisp,
    Scheme,
    Logo,
    C,
}

impl Language {
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "basic" | "tiny_basic" => Some(Self::Basic),
            "forth" | "tiny_forth" => Some(Self::Forth),
            "lisp" | "tiny_lisp" => Some(Self::Lisp),
            "scheme" | "tiny_scheme" => Some(Self::Scheme),
            "logo" | "tiny_logo" => Some(Self::Logo),
            "c" | "c89" | "tiny_c" => Some(Self::C),
            _ => None,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::Basic => "basic",
            Self::Forth => "forth",
            Self::Lisp => "lisp",
            Self::Scheme => "scheme",
            Self::Logo => "logo",
            Self::C => "c",
        }
    }

    pub fn prompt(self) -> &'static str {
        match self {
            Self::Basic => "BASIC> ",
            Self::Forth => "forth> ",
            Self::Lisp => "lisp> ",
            Self::Scheme => "scheme> ",
            Self::Logo => "logo? ",
            Self::C => "c89> ",
        }
    }
}

/// Outcome of one REPL evaluation (returned to JavaScript via `wasm-bindgen`).
#[wasm_bindgen]
#[derive(Debug, Clone, Default)]
pub struct EvalOutcome {
    output: String,
    value: String,
    error: String,
    svg: String,
    disasm: String,
    instrs: u64,
    fb_width: u32,
    fb_height: u32,
    fb_rgba: Vec<u8>,
}

#[wasm_bindgen]
impl EvalOutcome {
    #[wasm_bindgen(getter)]
    pub fn output(&self) -> String {
        self.output.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn value(&self) -> String {
        self.value.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn error(&self) -> String {
        self.error.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn svg(&self) -> String {
        self.svg.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn disasm(&self) -> String {
        self.disasm.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn instrs(&self) -> u64 {
        self.instrs
    }

    #[wasm_bindgen(getter)]
    pub fn ok(&self) -> bool {
        self.error.is_empty()
    }

    #[wasm_bindgen(getter)]
    pub fn fb_width(&self) -> u32 {
        self.fb_width
    }

    #[wasm_bindgen(getter)]
    pub fn fb_height(&self) -> u32 {
        self.fb_height
    }

    #[wasm_bindgen(getter)]
    pub fn fb_rgba(&self) -> Vec<u8> {
        self.fb_rgba.clone()
    }
}

impl EvalOutcome {
    fn err(msg: impl Into<String>) -> Self {
        Self {
            error: msg.into(),
            ..Self::default()
        }
    }
}

enum SessionState {
    Basic { lines: BTreeMap<u32, String> },
    Forth { defs: String, data_stack: Vec<i64> },
    Lisp { defs: String },
    Scheme { defs: String },
    Logo { defs: String, commands: String },
    C { decls: String },
}

impl SessionState {
    fn new(lang: Language) -> Self {
        match lang {
            Language::Basic => Self::Basic {
                lines: BTreeMap::new(),
            },
            Language::Forth => Self::Forth {
                defs: String::new(),
                data_stack: Vec::new(),
            },
            Language::Lisp => Self::Lisp {
                defs: String::new(),
            },
            Language::Scheme => Self::Scheme {
                defs: String::new(),
            },
            Language::Logo => Self::Logo {
                defs: String::new(),
                commands: String::new(),
            },
            Language::C => Self::C {
                decls: String::new(),
            },
        }
    }
}

/// Stateful browser REPL session for any of the five `tiny-languages`.
#[wasm_bindgen]
pub struct Repl {
    lang: Language,
    state: SessionState,
}

#[wasm_bindgen]
impl Repl {
    /// Create a fresh REPL session for `"basic"`, `"forth"`, `"lisp"`, `"scheme"`, or `"logo"`.
    #[wasm_bindgen(constructor)]
    pub fn new(language: &str) -> Result<Self, JsValue> {
        let lang = Language::parse(language)
            .ok_or_else(|| JsValue::from_str(&format!("unknown language: {language}")))?;
        Ok(Self {
            lang,
            state: SessionState::new(lang),
        })
    }

    /// Current language id (`"basic"`, `"forth"`, `"lisp"`, `"scheme"`, `"logo"`).
    #[wasm_bindgen(getter)]
    pub fn language(&self) -> String {
        self.lang.id().to_string()
    }

    /// Interactive prompt string for the current language.
    #[wasm_bindgen(getter)]
    pub fn prompt(&self) -> String {
        self.lang.prompt().to_string()
    }

    /// Reset all accumulated definitions, lines, stack, or canvas state.
    pub fn reset(&mut self) {
        self.state = SessionState::new(self.lang);
    }

    /// Assemble runnable source combining the current REPL session's definitions
    /// (or BASIC line buffer) with `input` so `DebugSession` can step through it.
    pub fn assemble_for_debug(&self, input: &str) -> String {
        let trimmed = input.trim();
        match &self.state {
            SessionState::Basic { lines } => {
                if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("RUN") {
                    assemble_basic(lines)
                } else if trimmed.contains('\n') || split_basic_numbered(trimmed).is_some() {
                    format!("{trimmed}\n")
                } else {
                    format!("1 {trimmed}\n")
                }
            }
            SessionState::Forth { defs, .. }
            | SessionState::Lisp { defs }
            | SessionState::Scheme { defs } => {
                if defs.is_empty() {
                    format!("{trimmed}\n")
                } else if trimmed.is_empty() {
                    defs.clone()
                } else {
                    format!("{defs}\n{trimmed}\n")
                }
            }
            SessionState::Logo { defs, commands } => {
                let mut out = String::new();
                if !defs.is_empty() {
                    out.push_str(defs);
                    out.push('\n');
                }
                if !commands.is_empty() {
                    out.push_str(commands);
                    out.push('\n');
                }
                if !trimmed.is_empty() {
                    out.push_str(trimmed);
                    out.push('\n');
                }
                out
            }
            SessionState::C { decls } => assemble_c_for_debug(decls, trimmed),
        }
    }

    /// Evaluate one line or multi-line snippet in the current REPL session.
    pub fn eval(&mut self, input: &str) -> EvalOutcome {
        self.eval_with_stdin(input, "")
    }

    /// Evaluate input with optional pre-supplied stdin (used by BASIC `INPUT`).
    pub fn eval_with_stdin(&mut self, input: &str, stdin_text: &str) -> EvalOutcome {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return EvalOutcome::default();
        }
        match &mut self.state {
            SessionState::Basic { lines } => eval_basic(lines, trimmed, stdin_text),
            SessionState::Forth { defs, data_stack } => eval_forth(defs, data_stack, trimmed),
            SessionState::Lisp { defs } => eval_lisp(defs, trimmed),
            SessionState::Scheme { defs } => eval_scheme(defs, trimmed),
            SessionState::Logo { defs, commands } => eval_logo(defs, commands, trimmed),
            SessionState::C { decls } => eval_c(decls, trimmed, stdin_text),
        }
    }
}

/// Decode, verify, and execute a standalone `.tape` (`execution_tape::Program`) binary
/// against the dynamic late-binding C host! Returns stdout, disassembly with hit counts,
/// instruction count, and any runtime trap (such as `HostCallFailed` on an unbound external).
#[wasm_bindgen]
pub fn run_tape(bytes: &[u8]) -> EvalOutcome {
    run_tape_with_host(bytes, None, None, None)
}

/// Decode, verify, and execute a standalone `.tape` binary with an optional
/// pluggable JS host bundle (`init(ctx)` and `dispatch(ctx, symbol, args)`).
#[wasm_bindgen]
pub fn run_tape_with_host(
    bytes: &[u8],
    js_init: Option<js_sys::Function>,
    js_dispatch: Option<js_sys::Function>,
    catalog: Option<TapeHostCatalog>,
) -> EvalOutcome {
    let program = match Program::decode(bytes) {
        Ok(p) => p,
        Err(e) => return EvalOutcome::err(format!("tape decode error: {e:?}")),
    };
    let verified = match execution_tape::verifier::verify_program_owned(
        program,
        &execution_tape::verifier::VerifyConfig::default(),
    ) {
        Ok(v) => v,
        Err(e) => return EvalOutcome::err(format!("tape verification failed: {e:?}")),
    };
    if let Some(host) = catalog
        && let Err(e) = host.validate(&verified)
    {
        return EvalOutcome::err(e);
    }
    let program_out = verified.program().clone();
    let entry = tiny_c::runtime::find_entry_func(&program_out);
    let data_seg = tiny_c::runtime::extract_data_segment(&program_out);
    let global_addrs = tiny_c::runtime::extract_global_addrs(&program_out);
    let state = tiny_c::runtime::CHostState::new(io::empty(), Vec::<u8>::new(), &data_seg)
        .with_global_addrs(global_addrs);
    let host = match host_bundle::make_dynamic_host(state, js_init, js_dispatch) {
        Ok(h) => h,
        Err(e) => return EvalOutcome::err(e),
    };
    let mut vm = execution_tape::vm::Vm::new(host, limits());
    let unit = match vm.install(std::sync::Arc::new(verified)) {
        Ok(u) => u,
        Err(e) => return EvalOutcome::err(format!("tape install failed: {e:?}")),
    };
    let mut counter = InstrCounter::default();
    let run_res = vm.run(
        execution_tape::value::FuncRef::new(unit, entry),
        &[],
        TraceMask::INSTR,
        Some(&mut counter),
    );
    let st = vm.host().state();
    let output = String::from_utf8_lossy(&st.writer).into_owned();
    let (fb_width, fb_height) = st
        .framebuffer
        .map(|f| (f.width, f.height))
        .unwrap_or((0, 0));
    let fb_rgba = st.blit_framebuffer_rgba().unwrap_or_default();
    let disasm = counter.annotate_disasm(&program_out);
    let instrs = counter.count;
    match run_res {
        Ok(rets) => {
            let value = match rets.first() {
                Some(execution_tape::value::Value::I64(n)) => format!("exit {n}"),
                _ => String::new(),
            };
            EvalOutcome {
                output,
                value,
                disasm,
                instrs,
                fb_width,
                fb_height,
                fb_rgba,
                ..EvalOutcome::default()
            }
        }
        Err(trap)
            if matches!(
                trap.trap,
                execution_tape::vm::Trap::TrapCode(tiny_c::compiler::TRAP_EXIT)
            ) =>
        {
            let code = st.exit_code.unwrap_or(0);
            EvalOutcome {
                output,
                value: format!("exit {code}"),
                disasm,
                instrs,
                fb_width,
                fb_height,
                fb_rgba,
                ..EvalOutcome::default()
            }
        }
        Err(trap) => EvalOutcome {
            output,
            error: format!("runtime trap: {trap}"),
            disasm,
            instrs,
            fb_width,
            fb_height,
            fb_rgba,
            ..EvalOutcome::default()
        },
    }
}

/// Decode & verify a `.tape` binary and return a short summary (`"N functions · M host imports"`).
#[wasm_bindgen]
pub fn inspect_tape_summary(bytes: &[u8]) -> Result<String, JsValue> {
    let program = Program::decode(bytes)
        .map_err(|e| JsValue::from_str(&format!("tape decode error: {e:?}")))?;
    let verified = execution_tape::verifier::verify_program_owned(
        program,
        &execution_tape::verifier::VerifyConfig::default(),
    )
    .map_err(|e| JsValue::from_str(&format!("tape verification failed: {e:?}")))?;
    let p = verified.program();
    let entry = tiny_c::runtime::find_entry_func(p);
    let entry_name = p.function_name(entry).unwrap_or("f0");
    Ok(format!(
        "{} funcs · {} imports · entry {} (f{}) · {} B",
        p.functions.len(),
        p.host_sigs.len(),
        entry_name,
        entry.0,
        bytes.len()
    ))
}

/// Built-in showcase example source for a language + example name.
#[wasm_bindgen]
pub fn example_source(language: &str, name: &str) -> String {
    match (language, name) {
        ("basic", "fibonacci") => include_str!("../../tiny_basic/examples/fibonacci.bas").into(),
        ("basic", "reverse") => include_str!("../../tiny_basic/examples/patb/REVERSE.BAS").into(),
        ("forth", "fibonacci") => include_str!("../../tiny_forth/examples/fibonacci.fs").into(),
        ("lisp", "classic_1960") => {
            include_str!("../../tiny_lisp/examples/classic_1960.lisp").into()
        }
        ("lisp", "metacircular") => {
            include_str!("../../tiny_lisp/examples/metacircular.lisp").into()
        }
        ("lisp", "diff") => include_str!("../../tiny_lisp/examples/diff.lisp").into(),
        ("scheme", "sicp_demo") => include_str!("../../tiny_scheme/examples/sicp_demo.scm").into(),
        ("logo", "spirograph") => include_str!("../../tiny_logo/examples/spirograph.logo").into(),
        ("logo", "koch") => include_str!("../../tiny_logo/examples/koch.logo").into(),
        ("logo", "tree") => include_str!("../../tiny_logo/examples/tree.logo").into(),
        ("logo", "polyspi") => include_str!("../../tiny_logo/examples/polyspi.logo").into(),
        ("c", "fibonacci") => include_str!("../../tiny_c/examples/fibonacci.c").into(),
        ("c", "quicksort") => include_str!("../../tiny_c/examples/quicksort.c").into(),
        _ => String::new(),
    }
}

// ============================================================================
// Per-language REPL engines
// ============================================================================

fn limits() -> Limits {
    Limits {
        fuel: REPL_FUEL,
        ..Limits::default()
    }
}

fn assemble_basic(lines: &BTreeMap<u32, String>) -> String {
    let mut src = String::new();
    for (num, text) in lines {
        src.push_str(&format!("{num} {text}\n"));
    }
    src
}

fn split_basic_numbered(line: &str) -> Option<(u32, &str)> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 {
        return None;
    }
    let num = line[..i].parse::<u32>().ok()?;
    Some((num, line[i..].trim()))
}

fn run_basic_source(src: &str, stdin_text: &str) -> EvalOutcome {
    let parsed = match tiny_basic::parser::parse_program(src) {
        Ok(p) => p,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let compiled = match tiny_basic::compiler::compile_program("repl.bas", src, &parsed) {
        Ok(c) => c,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let reader = io::Cursor::new(stdin_text.as_bytes().to_vec());
    let state = tiny_basic::runtime::BasicHostState::new(reader, Vec::<u8>::new());
    let mut counter = InstrCounter::default();
    match tiny_basic::runtime::run_compiled_traced(
        &compiled,
        state,
        limits(),
        TraceMask::INSTR,
        Some(&mut counter),
    ) {
        Ok(vm) => {
            let output = String::from_utf8_lossy(&vm.host().state().writer).into_owned();
            EvalOutcome {
                output,
                disasm: counter.annotate_disasm(&compiled.program),
                instrs: counter.count,
                ..EvalOutcome::default()
            }
        }
        Err(trap) => EvalOutcome::err(format!("runtime trap: {trap}")),
    }
}

fn eval_basic(lines: &mut BTreeMap<u32, String>, input: &str, stdin_text: &str) -> EvalOutcome {
    // Multi-line pasted BASIC programs store every numbered line (and auto-RUN if all lines are numbered!)
    if input.contains('\n') {
        let mut stored = 0usize;
        let mut run_after = false;
        for raw_line in input.lines() {
            let t = raw_line.trim();
            if t.is_empty() {
                continue;
            }
            if t.eq_ignore_ascii_case("RUN") {
                run_after = true;
                continue;
            }
            if let Some((num, rest)) = split_basic_numbered(t) {
                if rest.is_empty() {
                    lines.remove(&num);
                } else {
                    if let Err(e) = tiny_basic::parser::parse_statements(rest) {
                        return EvalOutcome::err(e.to_string());
                    }
                    lines.insert(num, rest.to_string());
                    stored += 1;
                }
            } else {
                return EvalOutcome::err(format!("expected numbered BASIC line, got: {t}"));
            }
        }
        if run_after {
            let src = assemble_basic(lines);
            return run_basic_source(&src, stdin_text);
        }
        return EvalOutcome {
            value: format!("stored {stored} lines (type RUN to execute)"),
            ..EvalOutcome::default()
        };
    }

    if let Some((num, rest)) = split_basic_numbered(input) {
        if rest.is_empty() {
            lines.remove(&num);
            return EvalOutcome {
                value: format!("deleted line {num}"),
                ..EvalOutcome::default()
            };
        }
        if let Err(e) = tiny_basic::parser::parse_statements(rest) {
            return EvalOutcome::err(e.to_string());
        }
        lines.insert(num, rest.to_string());
        return EvalOutcome::default();
    }

    match input.to_ascii_uppercase().as_str() {
        "CLEAR" | "NEW" => {
            lines.clear();
            EvalOutcome {
                value: "program cleared".into(),
                ..EvalOutcome::default()
            }
        }
        "LIST" => EvalOutcome {
            output: assemble_basic(lines),
            ..EvalOutcome::default()
        },
        "RUN" => {
            if lines.is_empty() {
                return EvalOutcome::default();
            }
            let src = assemble_basic(lines);
            run_basic_source(&src, stdin_text)
        }
        _ => {
            let src = format!("1 {input}\n");
            run_basic_source(&src, stdin_text)
        }
    }
}

fn format_forth_stack(stack: &[i64]) -> String {
    let items: Vec<String> = stack.iter().map(i64::to_string).collect();
    format!("ok  <{}> {}", stack.len(), items.join(" "))
        .trim_end()
        .into()
}

fn eval_forth(defs: &mut String, data_stack: &mut Vec<i64>, input: &str) -> EvalOutcome {
    let line_parsed = match tiny_forth::parser::parse_program(input) {
        Ok(p) => p,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let has_defs = line_parsed
        .items
        .iter()
        .any(|it| !matches!(it, tiny_forth::ast::TopItem::Exec(_)));

    let candidate = if defs.is_empty() {
        format!("{input}\n")
    } else {
        format!("{defs}\n{input}\n")
    };
    let parsed = match tiny_forth::parser::parse_program(&candidate) {
        Ok(p) => p,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let (compiled, entry) =
        match tiny_forth::compiler::compile_program("repl.fs", &candidate, &parsed) {
            Ok(c) => c,
            Err(e) => return EvalOutcome::err(e.to_string()),
        };

    let mut state = tiny_forth::runtime::ForthHostState::new(io::empty(), Vec::<u8>::new());
    if !has_defs {
        state.data_stack = data_stack.clone();
    }
    let mut counter = InstrCounter::default();
    match tiny_forth::runtime::run_compiled_traced(
        &compiled,
        entry,
        state,
        limits(),
        TraceMask::INSTR,
        Some(&mut counter),
    ) {
        Ok(vm) => {
            let output = String::from_utf8_lossy(&vm.host().state().writer).into_owned();
            *data_stack = vm.host().state().data_stack.clone();
            if has_defs {
                defs.push_str(input);
                defs.push('\n');
            }
            EvalOutcome {
                output,
                value: format_forth_stack(data_stack),
                disasm: counter.annotate_disasm(&compiled.program),
                instrs: counter.count,
                ..EvalOutcome::default()
            }
        }
        Err(trap) => {
            data_stack.clear();
            EvalOutcome::err(format!("runtime trap: {trap:?}"))
        }
    }
}

fn is_lisp_def(expr: &tiny_lisp::ast::SExpr) -> bool {
    matches!(
        expr.as_list()
            .and_then(|items| items.first().and_then(|h| h.as_symbol())),
        Some("DEFUN" | "DEFINE" | "SETQ")
    )
}

fn eval_lisp(defs: &mut String, input: &str) -> EvalOutcome {
    let line_exprs = match tiny_lisp::parser::parse_program(input) {
        Ok(e) => e,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let candidate = if defs.is_empty() {
        format!("{input}\n")
    } else {
        format!("{defs}\n{input}\n")
    };
    let all_exprs = match tiny_lisp::parser::parse_program(&candidate) {
        Ok(e) => e,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let (compiled, entry) =
        match tiny_lisp::compiler::compile_program("repl.lisp", &candidate, &all_exprs) {
            Ok(c) => c,
            Err(e) => return EvalOutcome::err(e.to_string()),
        };
    let state = tiny_lisp::runtime::LispHostState::new(Vec::<u8>::new());
    let mut counter = InstrCounter::default();
    match tiny_lisp::runtime::run_compiled_traced(
        &compiled,
        entry,
        state,
        limits(),
        TraceMask::INSTR,
        Some(&mut counter),
    ) {
        Ok((vm, res)) => {
            let output = String::from_utf8_lossy(&vm.host().state().writer).into_owned();
            let value = vm.host().state().format_val(res);
            if line_exprs.iter().any(is_lisp_def) {
                for expr in &line_exprs {
                    if is_lisp_def(expr) {
                        defs.push_str(&input[expr.range.clone()]);
                        defs.push('\n');
                    }
                }
            }
            EvalOutcome {
                output,
                value,
                disasm: counter.annotate_disasm(&compiled.program),
                instrs: counter.count,
                ..EvalOutcome::default()
            }
        }
        Err(trap) => EvalOutcome::err(format!("runtime trap: {trap}")),
    }
}

fn is_scheme_def(datum: &tiny_scheme::ast::Datum) -> bool {
    matches!(
        datum
            .as_list()
            .and_then(|items| items.first().and_then(|h| h.as_symbol())),
        Some("define" | "define-values" | "define-record-type" | "define-syntax" | "set!")
    )
}

fn eval_scheme(defs: &mut String, input: &str) -> EvalOutcome {
    let line_datums = match tiny_scheme::parser::parse_program(input) {
        Ok(d) => d,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let candidate = if defs.is_empty() {
        format!("{input}\n")
    } else {
        format!("{defs}\n{input}\n")
    };
    let all_datums = match tiny_scheme::parser::parse_program(&candidate) {
        Ok(d) => d,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let (compiled, entry) =
        match tiny_scheme::compiler::compile_program("repl.scm", &candidate, &all_datums) {
            Ok(c) => c,
            Err(e) => return EvalOutcome::err(e.to_string()),
        };
    let state = tiny_scheme::runtime::SchemeHostState::new(Vec::<u8>::new());
    let mut counter = InstrCounter::default();
    match tiny_scheme::runtime::run_compiled_traced(
        &compiled,
        entry,
        state,
        limits(),
        TraceMask::INSTR,
        Some(&mut counter),
    ) {
        Ok((vm, res)) => {
            let output = String::from_utf8_lossy(&vm.host().state().writer).into_owned();
            let value = if res == tiny_scheme::compiler::VAL_VOID {
                String::new()
            } else {
                vm.host().state().format_val(res, true)
            };
            for datum in &line_datums {
                if is_scheme_def(datum) {
                    defs.push_str(&input[datum.range.clone()]);
                    defs.push('\n');
                }
            }
            EvalOutcome {
                output,
                value,
                disasm: counter.annotate_disasm(&compiled.program),
                instrs: counter.count,
                ..EvalOutcome::default()
            }
        }
        Err(trap) => EvalOutcome::err(format!("runtime trap: {trap}")),
    }
}

fn eval_logo(defs: &mut String, commands: &mut String, input: &str) -> EvalOutcome {
    let upper = input.to_ascii_uppercase();
    if matches!(upper.as_str(), "CS" | "CLEARSCREEN") {
        commands.clear();
        let fresh = tiny_logo::runtime::LogoHostState::new(Vec::<u8>::new());
        let svg = fresh.render_svg(600, 600);
        return EvalOutcome {
            svg,
            ..EvalOutcome::default()
        };
    }

    let line_prog = match tiny_logo::parser::parse_program(input) {
        Ok(p) => p,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let has_procs = !line_prog.procs.is_empty();
    let has_stmts = !line_prog.stmts.is_empty();

    // Build combined source: persisted procedures + persisted turtle commands + new input
    let candidate = format!("{defs}\n{commands}\n{input}\n");
    let prog = match tiny_logo::parser::parse_program(&candidate) {
        Ok(p) => p,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let (compiled, entry) =
        match tiny_logo::compiler::compile_program("repl.logo", &candidate, &prog) {
            Ok(c) => c,
            Err(e) => return EvalOutcome::err(e.to_string()),
        };
    let state = tiny_logo::runtime::LogoHostState::new(Vec::<u8>::new());
    let mut counter = InstrCounter::default();
    match tiny_logo::runtime::run_compiled_traced(
        &compiled,
        entry,
        state,
        limits(),
        TraceMask::INSTR,
        Some(&mut counter),
    ) {
        Ok(vm) => {
            let host = vm.host().state();
            let output = String::from_utf8_lossy(&host.writer).into_owned();
            let svg = host.render_svg(600, 600);
            if has_procs && !has_stmts {
                defs.push_str(input);
                defs.push('\n');
            } else if has_procs {
                // Both procedures and top-level drawing statements (e.g. a full example program)
                defs.clear();
                commands.clear();
                commands.push_str(input);
                commands.push('\n');
            } else {
                commands.push_str(input);
                commands.push('\n');
            }
            EvalOutcome {
                output,
                svg,
                disasm: counter.annotate_disasm(&compiled.program),
                instrs: counter.count,
                ..EvalOutcome::default()
            }
        }
        Err(trap) => EvalOutcome::err(format!("runtime trap: {trap}")),
    }
}

fn assemble_c_for_debug(decls: &str, trimmed: &str) -> String {
    if trimmed.is_empty() {
        return if decls.is_empty() {
            "int main(void) { return 0; }\n".into()
        } else {
            format!("{decls}\nint main(void) {{ return 0; }}\n")
        };
    }
    // If input already defines `main`, run it directly (with any prior decls).
    let with_decls = if decls.is_empty() {
        format!("{trimmed}\n")
    } else {
        format!("{decls}\n{trimmed}\n")
    };
    if let Ok(parsed) = tiny_c::parser::parse_program(&with_decls)
        && parsed
            .items
            .iter()
            .any(|it| matches!(it, tiny_c::ast::ExternalDecl::FuncDef(f) if f.name == "main"))
    {
        return with_decls;
    }
    let as_expr =
        format!("{decls}\nint main(void) {{ printf(\"%d\\n\", (int)({trimmed})); return 0; }}\n");
    if tiny_c::parser::parse_program(&as_expr).is_ok() {
        return as_expr;
    }
    format!("{decls}\nint main(void) {{ {trimmed} return 0; }}\n")
}

fn eval_c(decls: &mut String, input: &str, stdin_text: &str) -> EvalOutcome {
    // 1. If input is a full translation unit defining `main(...)`, run it directly!
    if let Ok(parsed) = tiny_c::parser::parse_program(input)
        && parsed
            .items
            .iter()
            .any(|it| matches!(it, tiny_c::ast::ExternalDecl::FuncDef(f) if f.name == "main"))
    {
        return run_c_source(input, stdin_text, false);
    }

    // 2. If input is a top-level declaration (function, struct, enum, typedef, global), persist it.
    let as_decl = format!("{decls}\n{input}\nint main(void) {{ return 0; }}\n");
    if let Ok(parsed) = tiny_c::parser::parse_program(&as_decl)
        && let Ok((compiled, _)) = tiny_c::compiler::compile_program("repl.c", &as_decl, &parsed)
    {
        decls.push_str(input);
        decls.push('\n');
        return EvalOutcome {
            value: "defined".into(),
            disasm: format!("{}", disassemble(&compiled.program)),
            ..EvalOutcome::default()
        };
    }

    // 3. Otherwise evaluate as an expression (returning its value) or statement inside `main()`.
    let as_expr = format!("{decls}\nint main(void) {{ return (long)({input}); }}\n");
    if tiny_c::parser::parse_program(&as_expr).is_ok() {
        return run_c_source(&as_expr, stdin_text, true);
    }
    let as_stmt = format!("{decls}\nint main(void) {{ {input} return 0; }}\n");
    run_c_source(&as_stmt, stdin_text, false)
}

fn run_c_source(src: &str, stdin_text: &str, show_ret_value: bool) -> EvalOutcome {
    let parsed = match tiny_c::parser::parse_program(src) {
        Ok(p) => p,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let (compiled, entry) = match tiny_c::compiler::compile_program("repl.c", src, &parsed) {
        Ok(c) => c,
        Err(e) => return EvalOutcome::err(e.to_string()),
    };
    let reader = io::Cursor::new(stdin_text.as_bytes().to_vec());
    let state = tiny_c::runtime::CHostState::new(reader, Vec::<u8>::new(), &compiled.data_segment);
    let mut counter = InstrCounter::default();
    let verified = std::sync::Arc::new(compiled.verified.clone());
    let mut vm = execution_tape::vm::Vm::new(tiny_c::runtime::DynamicCHost::new(state), limits());
    let unit = vm.install(verified).expect("install verified C unit");
    match vm.run(
        execution_tape::value::FuncRef::new(unit, entry),
        &[],
        TraceMask::INSTR,
        Some(&mut counter),
    ) {
        Ok(rets) => {
            let code = match rets.first() {
                Some(execution_tape::value::Value::I64(n)) => *n,
                _ => 0,
            };
            let output = String::from_utf8_lossy(&vm.host().state().writer).into_owned();
            let value = if show_ret_value {
                code.to_string()
            } else if code != 0 {
                format!("exit {code}")
            } else {
                String::new()
            };
            EvalOutcome {
                output,
                value,
                disasm: counter.annotate_disasm(&compiled.program),
                instrs: counter.count,
                ..EvalOutcome::default()
            }
        }
        Err(trap)
            if matches!(
                trap.trap,
                execution_tape::vm::Trap::TrapCode(tiny_c::compiler::TRAP_EXIT)
            ) =>
        {
            let output = String::from_utf8_lossy(&vm.host().state().writer).into_owned();
            let code = vm.host().state().exit_code.unwrap_or(0);
            EvalOutcome {
                output,
                value: format!("exit {code}"),
                disasm: counter.annotate_disasm(&compiled.program),
                instrs: counter.count,
                ..EvalOutcome::default()
            }
        }
        Err(trap) => {
            let output = String::from_utf8_lossy(&vm.host().state().writer).into_owned();
            EvalOutcome {
                output,
                error: format!("runtime trap: {trap}"),
                disasm: counter.annotate_disasm(&compiled.program),
                instrs: counter.count,
                ..EvalOutcome::default()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_parsing_and_prompts() {
        for (raw, expected) in [
            ("basic", Language::Basic),
            ("tiny_forth", Language::Forth),
            ("LISP", Language::Lisp),
            ("scheme", Language::Scheme),
            ("logo", Language::Logo),
            ("c", Language::C),
            ("c89", Language::C),
        ] {
            let lang = Language::parse(raw).unwrap();
            assert_eq!(lang, expected);
            assert!(!lang.id().is_empty());
            assert!(!lang.prompt().is_empty());
        }
        assert!(Language::parse("cobol").is_none());
    }

    #[test]
    fn basic_repl_stateful_lines_list_run_and_immediate() {
        let mut r = Repl::new("basic").unwrap();
        assert_eq!(r.language(), "basic");
        assert_eq!(r.prompt(), "BASIC> ");
        assert!(r.eval("   ").ok());
        assert!(r.eval("10 LET A = 21").ok());
        assert!(r.eval("20 PRINT A * 2").ok());
        let listed = r.eval("LIST");
        assert!(listed.output().contains("10 LET A = 21"));
        let ran = r.eval("RUN");
        assert_eq!(ran.output().trim(), "42");
        assert!(ran.instrs() > 0);
        assert!(ran.disasm().contains("func f"));
        assert!(ran.disasm().contains("; x"));
        // Immediate expression
        let imm = r.eval("PRINT 6 * 7");
        assert_eq!(imm.output().trim(), "42");
        // Delete line & clear
        assert!(r.eval("10").value().contains("deleted"));
        assert!(r.eval("CLEAR").value().contains("cleared"));
        assert!(r.eval("RUN").output().is_empty());
        // Multi-line example load + RUN
        let fib = example_source("basic", "fibonacci");
        assert!(r.eval(&fib).value().contains("stored"));
        assert!(r.eval("RUN").output().contains("55"));
        // Error path
        assert!(!r.eval("10 PRINT 1-").ok());
        r.reset();
    }

    #[test]
    fn forth_repl_definitions_and_persistent_stack() {
        let mut r = Repl::new("forth").unwrap();
        assert!(r.eval(": SQUARE DUP * ;").ok());
        let out = r.eval("7 SQUARE");
        assert!(out.ok());
        assert_eq!(out.value(), "ok  <1> 49");
        let dot = r.eval(".");
        assert_eq!(dot.output().trim(), "49");
        assert_eq!(dot.value(), "ok  <0>");
        assert!(!r.eval("1 0 /").ok());
        assert!(!example_source("forth", "fibonacci").is_empty());
    }

    #[test]
    fn lisp_repl_persists_defun_and_evaluates() {
        let mut r = Repl::new("lisp").unwrap();
        assert!(r.eval("(DEFUN SQ (X) (TIMES X X))").ok());
        let res = r.eval("(SQ 9)");
        assert!(res.ok());
        assert_eq!(res.value(), "81");
        assert!(!r.eval("(UNBOUND 1)").ok());
        assert!(!example_source("lisp", "metacircular").is_empty());
    }

    #[test]
    fn scheme_repl_persists_define_and_macros() {
        let mut r = Repl::new("scheme").unwrap();
        assert!(
            r.eval("(define (fact n) (if (<= n 1) 1 (* n (fact (- n 1)))))")
                .ok()
        );
        let res = r.eval("(fact 6)");
        assert!(res.ok());
        assert_eq!(res.value(), "720");
        assert!(res.disasm().contains("scheme_apply"));
        assert!(
            r.eval("(define-syntax dbl (syntax-rules () ((_ x) (+ x x))))")
                .ok()
        );
        assert_eq!(r.eval("(dbl 21)").value(), "42");
        assert!(!r.eval("(car 1)").ok());
        assert!(!example_source("scheme", "sicp_demo").is_empty());
    }

    #[test]
    fn logo_repl_draws_svg_and_persists_procs() {
        let mut r = Repl::new("logo").unwrap();
        assert!(r.eval("TO SQ :N REPEAT 4 [FD :N RT 90] END").ok());
        let drawn = r.eval("SQ 80");
        assert!(drawn.ok());
        assert!(drawn.svg().contains("<svg"));
        assert!(drawn.svg().contains("<line"));
        let cleared = r.eval("CS");
        assert!(cleared.svg().contains("<svg"));
        assert!(!cleared.svg().contains("<line"));
        let spiro = example_source("logo", "spirograph");
        let ran = r.eval(&spiro);
        assert!(ran.ok());
        assert!(ran.svg().contains("<line"));
        assert!(example_source("logo", "unknown").is_empty());
    }

    #[test]
    fn c_repl_persists_decls_and_runs_examples() {
        let mut r = Repl::new("c").unwrap();
        assert_eq!(r.language(), "c");
        assert_eq!(r.prompt(), "c89> ");
        assert!(r.eval("int sq(int x) { return x * x; }").ok());
        let res = r.eval("sq(7)");
        assert!(res.ok());
        assert_eq!(res.value(), "49");
        let fib = example_source("c", "fibonacci");
        let ran = r.eval(&fib);
        assert!(ran.ok());
        assert!(ran.output().contains("fib(10) = 55"));
        let qs = example_source("c", "quicksort");
        let qran = r.eval(&qs);
        assert!(qran.ok());
        assert!(qran.output().starts_with("1 3 7 15 19 28 42 99"));
    }

    #[test]
    fn run_and_debug_binary_tape_with_external_ffi_trap() {
        let src = r#"
extern int Mac_InitFonts(void);
int main(void) {
    printf("Hello from tape!\n");
    Mac_InitFonts();
    return 0;
}
"#;
        let parsed = tiny_c::parser::parse_program(src).unwrap();
        let (compiled, _) = tiny_c::compiler::compile_program("wave.c", src, &parsed).unwrap();
        let bytes = compiled.program.encode();

        let out = run_tape(&bytes);
        assert!(!out.ok());
        assert_eq!(out.output(), "Hello from tape!\n");
        assert!(
            out.error().contains("Mac_InitFonts"),
            "got: {}",
            out.error()
        );
        assert!(out.disasm().contains("Mac_InitFonts"));

        let mut dbg = debug::DebugSession::create_from_tape(&bytes).unwrap();
        let s0 = dbg.snapshot();
        assert!(!s0.done());
        let s1 = dbg.step_instruction();
        assert!(!s1.done());
        let fin = dbg.continue_run();
        assert!(fin.done());
        assert_eq!(fin.output(), "Hello from tape!\n");
        assert!(
            fin.error().contains("Mac_InitFonts"),
            "got: {}",
            fin.error()
        );
    }
}
