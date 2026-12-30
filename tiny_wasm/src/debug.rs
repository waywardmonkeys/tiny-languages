//! Single-step debugger for source languages and translated 68k tapes.
//!
//! Uses `Vm::spawn` -> `Vm::resume` -> `Turn::drive(1)` -> `Turn::finish` ->
//! `TurnOutcome::Saved(ComputationId)` and `Vm::inspect(comp_id)` to pause at
//! every single instruction boundary, read live registers, call frames, source
//! spans, stdout, and language-native state (Forth stacks, Logo live SVG!).

use execution_tape::disasm::disassemble;
use execution_tape::host::ValueRef;
use execution_tape::host_binding::BoundHost;
use execution_tape::program::{ConstId, Pc, Program};
use execution_tape::source::SourceMap;
use execution_tape::trace::{CodeLocation, SpanId, TraceLocation, TraceMask, TraceSink};
use execution_tape::value::{FuncId, FuncRef, Value};
use execution_tape::vm::{
    ComputationId, DebugStop, GlobalValue, Limits, StepMode as Motion, TurnOptions, TurnOutcome, Vm,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

use crate::Language;

const DEBUG_FUEL: u64 = 10_000_000;

#[derive(Default)]
struct DebugTrace {
    count: u64,
    hits: HashMap<(u32, u32), u64>,
}

impl TraceSink for DebugTrace {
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

type BasicDebugVm =
    Vm<BoundHost<tiny_basic::runtime::BasicHostState<io::Cursor<Vec<u8>>, Vec<u8>>>>;
type ForthDebugVm = Vm<BoundHost<tiny_forth::runtime::ForthHostState<io::Empty, Vec<u8>>>>;
type LispDebugVm = Vm<BoundHost<tiny_lisp::runtime::LispHostState<Vec<u8>>>>;
type SchemeDebugVm = Vm<BoundHost<tiny_scheme::runtime::SchemeHostState<Vec<u8>>>>;
type LogoDebugVm = Vm<BoundHost<tiny_logo::runtime::LogoHostState<Vec<u8>>>>;
type CDebugVm = Vm<tiny_c::runtime::DynamicCHost<io::Empty, Vec<u8>>>;

enum DebugVm {
    Basic(BasicDebugVm),
    Forth(ForthDebugVm),
    Lisp(LispDebugVm),
    Scheme(SchemeDebugVm),
    Logo(LogoDebugVm),
    C(CDebugVm),
}

/// Snapshot of a paused (or finished) single-step debug session returned to JS.
#[wasm_bindgen]
#[derive(Debug, Clone, Default)]
pub struct DebugSnapshot {
    done: bool,
    hit_breakpoint: bool,
    func_id: i32,
    pc: i32,
    source_line: u32,
    guest_pc: Option<u32>,
    step_count: u64,
    output: String,
    value: String,
    error: String,
    svg: String,
    disasm: String,
    frames: String,
    registers: String,
    lang_state: String,
    fb_width: u32,
    fb_height: u32,
    fb_rgba: Vec<u8>,
}

#[wasm_bindgen]
impl DebugSnapshot {
    #[wasm_bindgen(getter)]
    pub fn done(&self) -> bool {
        self.done
    }

    #[wasm_bindgen(getter)]
    pub fn hit_breakpoint(&self) -> bool {
        self.hit_breakpoint
    }

    #[wasm_bindgen(getter)]
    pub fn func_id(&self) -> i32 {
        self.func_id
    }

    #[wasm_bindgen(getter)]
    pub fn pc(&self) -> i32 {
        self.pc
    }

    /// Address of the current 68k instruction. Absent during dispatch and on source tapes.
    #[wasm_bindgen(getter)]
    pub fn guest_pc(&self) -> Option<u32> {
        self.guest_pc
    }

    #[wasm_bindgen(getter)]
    pub fn source_line(&self) -> u32 {
        self.source_line
    }

    #[wasm_bindgen(getter)]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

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
    pub fn frames(&self) -> String {
        self.frames.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn registers(&self) -> String {
        self.registers.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn lang_state(&self) -> String {
        self.lang_state.clone()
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

type TapePc = (u32, u32);

// Keep machine addresses separate from one-based source lines. A span may
// cover many VM instructions. Break only at its entry, even on a self-loop.
enum Positions {
    Lines(HashMap<TapePc, u32>),
    M68k(Arc<execution_tape::verifier::VerifiedProgram>),
}

pub(crate) fn is_mac(program: &Program) -> bool {
    (0..program.const_pool.len()).any(|idx| {
        program.const_bytes(ConstId(idx as u32)).ok() == Some(tiny_c::runtime::M68K_DEBUG)
    })
}

pub(crate) fn guest_pc(
    program: &execution_tape::verifier::VerifiedProgram,
    key: TapePc,
    entry_only: bool,
) -> Option<u32> {
    let info = program.function(FuncId(key.0))?.instruction_at(Pc(key.1))?;
    if entry_only && !info.starts_span {
        return None;
    }
    u32::try_from(info.span?.get() - 1).ok()
}

impl Positions {
    fn at(&self, key: TapePc) -> Option<u32> {
        match self {
            Self::Lines(lines) => lines.get(&key).copied(),
            Self::M68k(program) => guest_pc(program, key, false),
        }
    }
}

/// Interactive single-step debugger wrapping a live paused `execution_tape::Vm`.
#[wasm_bindgen]
pub struct DebugSession {
    vm: DebugVm,
    program: Program,
    positions: Positions,
    saved: Option<ComputationId>,
    breakpoints: HashSet<(u32, u32)>,
    position_breakpoints: HashSet<u32>,
    hit_breakpoint: bool,
    trace: DebugTrace,
    raw_disasm: String,
    final_value: String,
    error: String,
}

#[wasm_bindgen]
impl DebugSession {
    /// Compile `source` for `language` and pause before its very first instruction!
    #[wasm_bindgen(constructor)]
    pub fn new(language: &str, source: &str) -> Result<Self, JsValue> {
        let lang = Language::parse(language)
            .ok_or_else(|| JsValue::from_str(&format!("unknown language: {language}")))?;
        Self::create(lang, source).map_err(|e| JsValue::from_str(&e))
    }

    /// Decode and verify a raw `execution_tape` binary (`.tape`) and pause
    /// before its entry function's very first instruction!
    pub fn from_tape(bytes: &[u8]) -> Result<Self, JsValue> {
        Self::create_from_tape_with_host(bytes, None, None, None).map_err(|e| JsValue::from_str(&e))
    }

    /// Decode and verify a `.tape` binary with a pluggable JS host bundle
    /// (`init(ctx)` and `dispatch(ctx, symbol, args)`), paused at entry!
    pub fn from_tape_with_host(
        bytes: &[u8],
        js_init: Option<js_sys::Function>,
        js_dispatch: Option<js_sys::Function>,
        catalog: Option<crate::TapeHostCatalog>,
    ) -> Result<Self, JsValue> {
        Self::create_from_tape_with_host(bytes, js_init, js_dispatch, catalog)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Return the current paused (or finished) state without executing any instruction.
    pub fn snapshot(&self) -> DebugSnapshot {
        self.build_snapshot()
    }

    /// Read a copy of the paused machine registers, if the tape is marked.
    pub fn mac_registers(&self) -> Option<MacRegisters> {
        let (DebugVm::C(vm), Positions::M68k(program)) = (&self.vm, &self.positions) else {
            return None;
        };
        MacRegisters::capture(vm, self.saved?, program)
    }

    /// Byte length of raw linear RAM, or zero on languages without C memory.
    pub fn memory_size(&self) -> u32 {
        match &self.vm {
            DebugVm::C(vm) => vm.host().state().memory.len() as u32,
            _ => 0,
        }
    }

    /// Copy a checked range of raw linear RAM without advancing execution.
    pub fn read_bytes(&self, addr: f64, len: f64) -> Result<Vec<u8>, JsValue> {
        let DebugVm::C(vm) = &self.vm else {
            return Err(JsValue::from_str("no linear memory"));
        };
        crate::host_bundle::copy_ram(&vm.host().state().memory, addr, len)
    }

    /// Toggle a bytecode breakpoint at `(func_id, pc)`. Returns `true` if now set.
    pub fn toggle_breakpoint(&mut self, func_id: u32, pc: u32) -> bool {
        let key = (func_id, pc);
        if !self.breakpoints.remove(&key) {
            self.breakpoints.insert(key);
            true
        } else {
            false
        }
    }

    /// Toggle a source-line breakpoint (1-based line number). Returns `true` if now set.
    pub fn toggle_line_breakpoint(&mut self, line: u32) -> bool {
        matches!(self.positions, Positions::Lines(_)) && self.toggle_position(line)
    }

    /// Toggle a breakpoint before a translated 68k instruction, by original address.
    pub fn toggle_guest_breakpoint(&mut self, address: u32) -> bool {
        matches!(self.positions, Positions::M68k(_)) && self.toggle_position(address)
    }

    fn toggle_position(&mut self, line: u32) -> bool {
        if !self.position_breakpoints.remove(&line) {
            self.position_breakpoints.insert(line);
            true
        } else {
            false
        }
    }

    /// Update live mouse coordinates & button state for a C tape debug session.
    pub fn set_mouse(&mut self, x: i32, y: i32, down: bool) {
        if let DebugVm::C(vm) = &mut self.vm {
            let st = vm.host_mut().state_mut();
            st.mouse_x = x;
            st.mouse_y = y;
            st.mouse_down = down;
        }
    }

    /// Remove all bytecode and source-line breakpoints in this debug session.
    pub fn clear_breakpoints(&mut self) {
        self.breakpoints.clear();
        self.position_breakpoints.clear();
    }

    /// Execute **one** `execution_tape` VM instruction and pause again!
    pub fn step_instruction(&mut self) -> DebugSnapshot {
        self.run_step_mode(StepMode::Instruction)
    }

    /// Advance to the next source line or 68k instruction, or one VM instruction on unmapped tapes.
    pub fn step_line(&mut self) -> DebugSnapshot {
        self.run_step_mode(StepMode::Line)
    }

    /// Advance to the next line in this activation or stop when it retires.
    pub fn step_over(&mut self) -> DebugSnapshot {
        self.run_step_mode(StepMode::Over)
    }

    /// Run until this activation retires, including a tail call or unwind.
    pub fn step_out(&mut self) -> DebugSnapshot {
        self.run_step_mode(StepMode::Out)
    }

    /// Run until a bytecode or source-line breakpoint is hit, the program completes, or a trap occurs.
    pub fn continue_run(&mut self) -> DebugSnapshot {
        self.run_step_mode(StepMode::Continue)
    }
}

impl DebugSession {
    pub fn create_from_tape(bytes: &[u8]) -> Result<Self, String> {
        Self::create_from_tape_with_host(bytes, None, None, None)
    }

    pub fn create_from_tape_with_host(
        bytes: &[u8],
        js_init: Option<js_sys::Function>,
        js_dispatch: Option<js_sys::Function>,
        catalog: Option<crate::TapeHostCatalog>,
    ) -> Result<Self, String> {
        let program = Program::decode(bytes).map_err(|e| format!("tape decode error: {e:?}"))?;
        let verified = execution_tape::verifier::verify_program_owned(
            program,
            &execution_tape::verifier::VerifyConfig::default(),
        )
        .map_err(|e| format!("tape verification failed: {e:?}"))?;
        if let Some(host) = catalog {
            host.validate(&verified)?;
        }
        let verified = Arc::new(verified);
        let positions = if is_mac(verified.program()) {
            Positions::M68k(Arc::clone(&verified))
        } else {
            Positions::Lines(HashMap::new())
        };
        let program_out = verified.program().clone();
        let entry = tiny_c::runtime::find_entry_func(&program_out);
        let data_seg = tiny_c::runtime::extract_data_segment(&program_out);

        let limits = Limits {
            fuel: DEBUG_FUEL,
            max_saved_computations: 4,
            ..Limits::default()
        };
        let global_addrs = tiny_c::runtime::extract_global_addrs(&program_out);
        let state = tiny_c::runtime::CHostState::new(io::empty(), Vec::<u8>::new(), &data_seg)
            .with_global_addrs(global_addrs);
        let host = crate::host_bundle::make_dynamic_host(state, js_init, js_dispatch)?;
        let mut vm = Vm::new(host, limits);
        let unit = vm.install(verified).map_err(|e| format!("{e:?}"))?;
        let comp_id = vm
            .spawn(FuncRef::new(unit, entry), Vec::new())
            .map_err(|e| format!("{e:?}"))?;
        let raw_disasm = format!("{}", disassemble(&program_out));

        Ok(Self {
            vm: DebugVm::C(vm),
            program: program_out,
            positions,
            saved: Some(comp_id),
            breakpoints: HashSet::new(),
            position_breakpoints: HashSet::new(),
            hit_breakpoint: false,
            trace: DebugTrace::default(),
            raw_disasm,
            final_value: String::new(),
            error: String::new(),
        })
    }

    pub fn create(lang: Language, source: &str) -> Result<Self, String> {
        let limits = Limits {
            fuel: DEBUG_FUEL,
            max_saved_computations: 4,
            ..Limits::default()
        };

        let (vm, program, source_map, comp_id): (DebugVm, Program, SourceMap, ComputationId) =
            match lang {
                Language::Basic => {
                    let parsed =
                        tiny_basic::parser::parse_program(source).map_err(|e| e.to_string())?;
                    let compiled =
                        tiny_basic::compiler::compile_program("debug.bas", source, &parsed)
                            .map_err(|e| e.to_string())?;
                    let verified = Arc::new(compiled.verified.clone());
                    let funcs =
                        tiny_basic::runtime::build_host_functions::<io::Cursor<Vec<u8>>, Vec<u8>>();
                    let bindings = funcs.bind(&verified).expect("BASIC host sigs match");
                    let state = tiny_basic::runtime::BasicHostState::new(
                        io::Cursor::new(Vec::new()),
                        Vec::<u8>::new(),
                    );
                    let mut vm = Vm::new(bindings.with_state(state), limits);
                    let unit = vm.install(verified).map_err(|e| format!("{e:?}"))?;
                    let id = vm
                        .spawn(FuncRef::new(unit, FuncId(0)), Vec::new())
                        .map_err(|e| format!("{e:?}"))?;
                    (
                        DebugVm::Basic(vm),
                        compiled.program,
                        compiled.source_map,
                        id,
                    )
                }
                Language::Forth => {
                    let parsed =
                        tiny_forth::parser::parse_program(source).map_err(|e| e.to_string())?;
                    let (compiled, entry) =
                        tiny_forth::compiler::compile_program("debug.fs", source, &parsed)
                            .map_err(|e| e.to_string())?;
                    let verified = Arc::new(compiled.verified.clone());
                    let funcs = tiny_forth::runtime::build_host_functions::<io::Empty, Vec<u8>>();
                    let bindings = funcs.bind(&verified).expect("Forth host sigs match");
                    let state =
                        tiny_forth::runtime::ForthHostState::new(io::empty(), Vec::<u8>::new());
                    let mut vm = Vm::new(bindings.with_state(state), limits);
                    let unit = vm.install(verified).map_err(|e| format!("{e:?}"))?;
                    let id = vm
                        .spawn(FuncRef::new(unit, entry), Vec::new())
                        .map_err(|e| format!("{e:?}"))?;
                    (
                        DebugVm::Forth(vm),
                        compiled.program,
                        compiled.source_map,
                        id,
                    )
                }
                Language::Lisp => {
                    let exprs =
                        tiny_lisp::parser::parse_program(source).map_err(|e| e.to_string())?;
                    let (compiled, entry) =
                        tiny_lisp::compiler::compile_program("debug.lisp", source, &exprs)
                            .map_err(|e| e.to_string())?;
                    let verified = Arc::new(compiled.verified.clone());
                    let funcs = tiny_lisp::runtime::build_host_functions::<Vec<u8>>();
                    let bindings = funcs.bind(&verified).expect("Lisp host sigs match");
                    let state = tiny_lisp::runtime::LispHostState::new(Vec::<u8>::new());
                    let mut vm = Vm::new(bindings.with_state(state), limits);
                    let unit = vm.install(verified).map_err(|e| format!("{e:?}"))?;
                    let id = vm
                        .spawn(FuncRef::new(unit, entry), Vec::new())
                        .map_err(|e| format!("{e:?}"))?;
                    (DebugVm::Lisp(vm), compiled.program, compiled.source_map, id)
                }
                Language::Scheme => {
                    let datums =
                        tiny_scheme::parser::parse_program(source).map_err(|e| e.to_string())?;
                    let (compiled, entry) =
                        tiny_scheme::compiler::compile_program("debug.scm", source, &datums)
                            .map_err(|e| e.to_string())?;
                    let verified = Arc::new(compiled.verified.clone());
                    let funcs = tiny_scheme::runtime::build_host_functions::<Vec<u8>>();
                    let bindings = funcs.bind(&verified).expect("Scheme host sigs match");
                    let state = tiny_scheme::runtime::SchemeHostState::new(Vec::<u8>::new());
                    let mut vm = Vm::new(bindings.with_state(state), limits);
                    let unit = vm.install(verified).map_err(|e| format!("{e:?}"))?;
                    let id = vm
                        .spawn(FuncRef::new(unit, entry), Vec::new())
                        .map_err(|e| format!("{e:?}"))?;
                    (
                        DebugVm::Scheme(vm),
                        compiled.program,
                        compiled.source_map,
                        id,
                    )
                }
                Language::Logo => {
                    let prog =
                        tiny_logo::parser::parse_program(source).map_err(|e| e.to_string())?;
                    let (compiled, entry) =
                        tiny_logo::compiler::compile_program("debug.logo", source, &prog)
                            .map_err(|e| e.to_string())?;
                    let verified = Arc::new(compiled.verified.clone());
                    let funcs = tiny_logo::runtime::build_host_functions::<Vec<u8>>();
                    let bindings = funcs.bind(&verified).expect("Logo host sigs match");
                    let state = tiny_logo::runtime::LogoHostState::new(Vec::<u8>::new());
                    let mut vm = Vm::new(bindings.with_state(state), limits);
                    let unit = vm.install(verified).map_err(|e| format!("{e:?}"))?;
                    let id = vm
                        .spawn(FuncRef::new(unit, entry), Vec::new())
                        .map_err(|e| format!("{e:?}"))?;
                    (DebugVm::Logo(vm), compiled.program, compiled.source_map, id)
                }
                Language::C => {
                    let parsed =
                        tiny_c::parser::parse_program(source).map_err(|e| e.to_string())?;
                    let (compiled, entry) =
                        tiny_c::compiler::compile_program("debug.c", source, &parsed)
                            .map_err(|e| e.to_string())?;
                    let verified = Arc::new(compiled.verified.clone());
                    let state = tiny_c::runtime::CHostState::new(
                        io::empty(),
                        Vec::<u8>::new(),
                        &compiled.data_segment,
                    );
                    let mut vm = Vm::new(tiny_c::runtime::DynamicCHost::new(state), limits);
                    let unit = vm.install(verified).map_err(|e| format!("{e:?}"))?;
                    let id = vm
                        .spawn(FuncRef::new(unit, entry), Vec::new())
                        .map_err(|e| format!("{e:?}"))?;
                    (DebugVm::C(vm), compiled.program, compiled.source_map, id)
                }
            };

        let mut source_lines = HashMap::new();
        if let Ok(bound) = source_map.bind(&program) {
            let dis = disassemble(&program);
            for func_dis in &dis.functions {
                let fid = func_dis.func();
                let mut active_line: Option<u32> = None;
                for instr in func_dis.instrs() {
                    if let Some(sr) = bound.lookup(CodeLocation {
                        func: fid,
                        pc: instr.pc(),
                    }) {
                        active_line = Some(sr.start().line as u32);
                    }
                    if let Some(ln) = active_line {
                        source_lines.insert((fid.0, instr.pc().0), ln);
                    }
                }
            }
        }
        let raw_disasm = format!("{}", disassemble(&program));

        Ok(Self {
            vm,
            program,
            positions: Positions::Lines(source_lines),
            saved: Some(comp_id),
            breakpoints: HashSet::new(),
            position_breakpoints: HashSet::new(),
            hit_breakpoint: false,
            trace: DebugTrace::default(),
            raw_disasm,
            final_value: String::new(),
            error: String::new(),
        })
    }

    fn run_step_mode(&mut self, mode: StepMode) -> DebugSnapshot {
        self.hit_breakpoint = false;
        let Some(comp_id) = self.saved.take() else {
            return self.build_snapshot();
        };
        let (outcome, hit_bp) = match &mut self.vm {
            DebugVm::Basic(vm) => drive_step_mode(
                vm,
                comp_id,
                mode,
                &self.positions,
                &self.breakpoints,
                &self.position_breakpoints,
                &mut self.trace,
            ),
            DebugVm::Forth(vm) => drive_step_mode(
                vm,
                comp_id,
                mode,
                &self.positions,
                &self.breakpoints,
                &self.position_breakpoints,
                &mut self.trace,
            ),
            DebugVm::Lisp(vm) => drive_step_mode(
                vm,
                comp_id,
                mode,
                &self.positions,
                &self.breakpoints,
                &self.position_breakpoints,
                &mut self.trace,
            ),
            DebugVm::Scheme(vm) => drive_step_mode(
                vm,
                comp_id,
                mode,
                &self.positions,
                &self.breakpoints,
                &self.position_breakpoints,
                &mut self.trace,
            ),
            DebugVm::Logo(vm) => drive_step_mode(
                vm,
                comp_id,
                mode,
                &self.positions,
                &self.breakpoints,
                &self.position_breakpoints,
                &mut self.trace,
            ),
            DebugVm::C(vm) => drive_step_mode(
                vm,
                comp_id,
                mode,
                &self.positions,
                &self.breakpoints,
                &self.position_breakpoints,
                &mut self.trace,
            ),
        };
        self.hit_breakpoint = hit_bp;
        self.apply_outcome(outcome);
        self.build_snapshot()
    }

    fn apply_outcome(&mut self, outcome: Result<TurnOutcome, String>) {
        match outcome {
            Ok(TurnOutcome::Saved(next_id)) => {
                self.saved = Some(next_id);
            }
            Ok(TurnOutcome::Returned(vals)) => {
                self.final_value = format_returned_value(&self.vm, &vals);
            }
            Ok(TurnOutcome::Trapped(trap)) => {
                self.error = format!("runtime trap: {trap}");
            }
            Ok(_) => {}
            Err(err) => {
                self.error = err;
            }
        }
    }

    fn build_snapshot(&self) -> DebugSnapshot {
        let (func_id, pc, frames, mut registers) = if let Some(id) = self.saved {
            match &self.vm {
                DebugVm::Basic(vm) => inspect_vm(vm, id, &self.program),
                DebugVm::Forth(vm) => inspect_vm(vm, id, &self.program),
                DebugVm::Lisp(vm) => inspect_vm(vm, id, &self.program),
                DebugVm::Scheme(vm) => inspect_vm(vm, id, &self.program),
                DebugVm::Logo(vm) => inspect_vm(vm, id, &self.program),
                DebugVm::C(vm) => inspect_vm(vm, id, &self.program),
            }
        } else {
            (-1, -1, String::new(), String::new())
        };

        let position = self
            .saved
            .and_then(|_| self.positions.at((func_id as u32, pc as u32)));
        let (source_line, guest_pc) = match self.positions {
            Positions::Lines(_) => (position.unwrap_or(0), None),
            Positions::M68k(_) => {
                if let Some(snapshot) = self.mac_registers() {
                    let mut machine = snapshot.render();
                    machine.push_str(&registers);
                    registers = machine;
                }
                (0, position)
            }
        };

        let (output, svg, lang_state) = inspect_host_state(&self.vm);
        let (fb_width, fb_height, fb_rgba) = match &self.vm {
            DebugVm::C(vm) => {
                let st = vm.host().state();
                let (w, h) = st
                    .framebuffer
                    .map(|f| (f.width, f.height))
                    .unwrap_or((0, 0));
                (w, h, st.blit_framebuffer_rgba().unwrap_or_default())
            }
            _ => (0, 0, Vec::new()),
        };
        let disasm = annotate_disasm(&self.raw_disasm, &self.trace.hits);

        DebugSnapshot {
            done: self.saved.is_none(),
            hit_breakpoint: self.hit_breakpoint,
            func_id,
            pc,
            source_line,
            guest_pc,
            step_count: self.trace.count,
            output,
            value: self.final_value.clone(),
            error: self.error.clone(),
            svg,
            disasm,
            frames,
            registers,
            lang_state,
            fb_width,
            fb_height,
            fb_rgba,
        }
    }
}

#[derive(Clone, Copy)]
enum StepMode {
    Instruction,
    Continue,
    Line,
    Over,
    Out,
}

fn drive_step_mode<H: execution_tape::host::Host>(
    vm: &mut Vm<H>,
    comp_id: ComputationId,
    mode: StepMode,
    positions: &Positions,
    breakpoints: &HashSet<(u32, u32)>,
    position_breakpoints: &HashSet<u32>,
    trace: &mut DebugTrace,
) -> (Result<TurnOutcome, String>, bool) {
    let opts = TurnOptions::default().trace(TraceMask::INSTR, trace);
    let mut turn = match vm.resume(comp_id, opts) {
        Ok(t) => t,
        Err(e) => return (Err(format!("{e:?}")), false),
    };

    let origin = turn.inspect().frames().next().expect("paused frame");
    let start = positions.at((origin.location.func.0, origin.location.pc.0));
    let mut previous = start;
    let motion = match mode {
        StepMode::Instruction => Motion::Into,
        StepMode::Over => Motion::Over(origin.activation.clone()),
        StepMode::Out => Motion::Out(origin.activation.clone()),
        StepMode::Line if matches!(positions, Positions::Lines(lines) if lines.is_empty()) => {
            Motion::Into
        }
        StepMode::Line | StepMode::Continue => Motion::Continue,
    };
    let mut hit_bp = false;
    while turn.work().instructions < DEBUG_FUEL {
        let remaining = DEBUG_FUEL - turn.work().instructions;
        let stop = if matches!(mode, StepMode::Continue)
            && breakpoints.is_empty()
            && position_breakpoints.is_empty()
        {
            turn.drive(remaining).map(DebugStop::Status)
        } else {
            turn.drive_until(remaining, &motion, |loc| {
                let key = (loc.func.0, loc.pc.0);
                let (current, entered) = match positions {
                    Positions::Lines(lines) => {
                        let line = lines.get(&key).copied();
                        (line, line != previous)
                    }
                    Positions::M68k(program) => (guest_pc(program, key, true), true),
                };
                hit_bp = breakpoints.contains(&key)
                    || (entered && current.is_some_and(|p| position_breakpoints.contains(&p)));
                previous = current;
                hit_bp
                    || (matches!(mode, StepMode::Line)
                        && current.is_some()
                        && (current != start || matches!(positions, Positions::M68k(_))))
            })
        };
        match stop {
            // Skip instructions on the same line only while the original frame still exists.
            Ok(DebugStop::Step(_))
                if matches!(mode, StepMode::Over)
                    && start.is_some()
                    && (previous.is_none()
                        || (matches!(positions, Positions::Lines(_)) && previous == start))
                    && turn
                        .inspect()
                        .frames()
                        .next()
                        .is_some_and(|f| f.activation == origin.activation) =>
            {
                continue;
            }
            Ok(_) => break,
            Err(trap) => return (Ok(TurnOutcome::Trapped(trap)), false),
        }
    }
    let res = turn
        .finish()
        .map_err(|_| "failed to save paused debug computation".to_string());
    (res, hit_bp)
}

/// Immutable register snapshot for a translated Mac tape.
#[wasm_bindgen]
pub struct MacRegisters {
    /// Original address of the current instruction, absent during dispatch.
    pub pc: Option<u32>,
    values: [Option<u32>; 22],
    unset: u32,
}

#[wasm_bindgen]
impl MacRegisters {
    /// Read D0–D7, A0–A7, X, N, Z, V, C or NEXT_PC. Unset values are absent.
    pub fn read(&self, name: &str) -> Option<u32> {
        self.values[Self::NAMES.iter().position(|n| *n == name)?]
    }
}

impl MacRegisters {
    const NAMES: [&str; 22] = [
        "D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "A0", "A1", "A2", "A3", "A4", "A5", "A6",
        "A7", "X", "N", "Z", "V", "C", "NEXT_PC",
    ];

    pub(crate) fn capture(
        vm: &CDebugVm,
        id: ComputationId,
        program: &execution_tape::verifier::VerifiedProgram,
    ) -> Option<Self> {
        let view = vm.inspect(id).ok()?;
        let loc = view.frames().next()?.location;
        let pc = guest_pc(program, (loc.func.0, loc.pc.0), false);
        let mut unset = 0;
        let values = std::array::from_fn(|i| match view.global(loc.unit, i as u32) {
            GlobalValue::Set(Value::I64(value)) => Some(*value as u32),
            GlobalValue::Unset => {
                unset |= 1 << i;
                None
            }
            _ => None,
        });
        Some(Self { pc, values, unset })
    }

    fn render(&self) -> String {
        let mut text = String::new();
        if let Some(pc) = self.pc {
            let _ = writeln!(text, "68k PC = 0x{pc:08X}");
        }
        for (index, name) in Self::NAMES.iter().enumerate() {
            match self.values[index] {
                Some(value) => {
                    let _ = writeln!(text, "{name} = 0x{value:08X}");
                }
                None if self.unset & (1 << index) != 0 => {
                    let _ = writeln!(text, "{name} = unset");
                }
                None => {
                    let _ = writeln!(text, "{name} = unavailable");
                }
            }
        }
        text
    }
}

fn inspect_vm<H: execution_tape::host::Host>(
    vm: &Vm<H>,
    id: ComputationId,
    program: &Program,
) -> (i32, i32, String, String) {
    let Ok(mut insp) = vm.inspect(id) else {
        return (-1, -1, String::new(), String::new());
    };
    let Some(top) = insp.frames().next() else {
        return (-1, -1, String::new(), String::new());
    };
    let func_id = top.location.func.0 as i32;
    let pc = top.location.pc.0 as i32;

    let mut frames_txt = String::new();
    for (idx, frame) in insp.frames().enumerate() {
        let fid = frame.location.func.0;
        let fname = program.function_name(frame.location.func).unwrap_or("anon");
        let marker = if idx == 0 { "▶" } else { " " };
        let _ = writeln!(
            frames_txt,
            "{marker} f{fid} ({fname}) @ {:04x}",
            frame.location.pc.0
        );
    }

    let mut regs_txt = String::new();
    if let Some(regs) = insp.registers(&top.activation) {
        for rv in regs {
            if let Some(val) = rv.value {
                // Skip effect token r0 (Unit) to keep the register strip crisp
                if matches!(val, ValueRef::Unit) {
                    continue;
                }
                let _ = writeln!(regs_txt, "r{} = {}", rv.register.0, format_value_ref(val));
            }
        }
    }

    (func_id, pc, frames_txt, regs_txt)
}

fn format_value_ref(val: ValueRef<'_>) -> String {
    match val {
        ValueRef::Unit => "()".into(),
        ValueRef::Bool(b) => b.to_string(),
        ValueRef::I64(n) => n.to_string(),
        ValueRef::U64(n) => n.to_string(),
        ValueRef::F64(f) => format!("{f}"),
        ValueRef::Str(s) => format!("{s:?}"),
        ValueRef::Bytes(b) => format!("bytes[{}]", b.len()),
        other => format!("{other:?}"),
    }
}

fn format_returned_value(vm: &DebugVm, vals: &[Value]) -> String {
    match (vm, vals) {
        (DebugVm::Lisp(v), [Value::I64(h)]) => v.host().state().format_val(*h),
        (DebugVm::Scheme(v), [Value::I64(h)]) => {
            if *h == tiny_scheme::compiler::VAL_VOID {
                String::new()
            } else {
                v.host().state().format_val(*h, true)
            }
        }
        (DebugVm::C(_), [Value::I64(code)]) => format!("exit {code}"),
        (DebugVm::Forth(v), _) => {
            let stack = &v.host().state().data_stack;
            let items: Vec<String> = stack.iter().map(i64::to_string).collect();
            format!("ok  <{}> {}", stack.len(), items.join(" "))
                .trim_end()
                .into()
        }
        _ => String::new(),
    }
}

fn inspect_host_state(vm: &DebugVm) -> (String, String, String) {
    match vm {
        DebugVm::Basic(v) => {
            let st = v.host().state();
            let out = String::from_utf8_lossy(&st.writer).into_owned();
            (out, String::new(), String::new())
        }
        DebugVm::Forth(v) => {
            let st = v.host().state();
            let out = String::from_utf8_lossy(&st.writer).into_owned();
            let ds: Vec<String> = st.data_stack.iter().map(i64::to_string).collect();
            let rs: Vec<String> = st.return_stack.iter().map(i64::to_string).collect();
            let lang_state = format!(
                "data stack <{}>: {}\nreturn stack <{}>: {}",
                ds.len(),
                ds.join(" "),
                rs.len(),
                rs.join(" ")
            );
            (out, String::new(), lang_state)
        }
        DebugVm::Lisp(v) => {
            let st = v.host().state();
            let out = String::from_utf8_lossy(&st.writer).into_owned();
            (out, String::new(), String::new())
        }
        DebugVm::Scheme(v) => {
            let st = v.host().state();
            let out = String::from_utf8_lossy(&st.writer).into_owned();
            (out, String::new(), String::new())
        }
        DebugVm::Logo(v) => {
            let st = v.host().state();
            let out = String::from_utf8_lossy(&st.writer).into_owned();
            let svg = st.render_svg(600, 600);
            let lang_state = format!(
                "turtle: ({:.1}, {:.1}) heading {:.1}° · pen {} · {} segments",
                st.x,
                st.y,
                st.heading,
                if st.pen_down { "down" } else { "up" },
                st.segments.len()
            );
            (out, svg, lang_state)
        }
        DebugVm::C(v) => {
            let st = v.host().state();
            let out = String::from_utf8_lossy(&st.writer).into_owned();
            let stack_used = st.memory.len().saturating_sub(st.stack_ptr);
            let lang_state = format!(
                "sp=0x{:x} ({stack_used} B stack) · heap=0x{:x}",
                st.stack_ptr, st.heap_ptr
            );
            (out, String::new(), lang_state)
        }
    }
}

fn annotate_disasm(raw: &str, hits: &HashMap<(u32, u32), u64>) -> String {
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
            && let Some(&n) = hits.get(&(fid, pc))
        {
            out.push_str(&format!("{line:<58} ; x{n}\n"));
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::example_source;

    fn tape(code: &[u8]) -> Vec<u8> {
        use tiny_m68k::translator::{CodeSegment, Mac68kImage, translate_image};
        let img = Mac68kImage {
            name: "test68k".into(),
            entry_point: 0x10000,
            a5_addr: 0x20000,
            below_a5: 0x100,
            a5_above: vec![0u8; 0x40],
            segments: vec![CodeSegment {
                id: 1,
                name: "CODE_1".into(),
                base: 0x10000,
                bytes: code.to_vec(),
            }],
            jt_targets: vec![],
            glue_wrappers: HashMap::new(),
            named_addrs: HashMap::new(),
        };
        let tr = translate_image(&img).expect("translate succeeds");

        tr.program.encode()
    }

    fn translated(code: &[u8]) -> DebugSession {
        DebugSession::create_from_tape(&tape(code)).unwrap()
    }

    #[test]
    fn preflight_reports_the_original_mac_instruction_without_running_it() {
        let bytes = tape(&[0xa8, 0xfe, 0xa8, 0xfe, 0x4e, 0x75]);
        let mut host = crate::TapeHostCatalog::new(false);
        let issues = host.check(&bytes).unwrap();
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].kind, "missing");
        assert_eq!(issues[0].symbol, "Mac_InitFonts");
        assert_eq!(issues[0].sites, 2);
        assert_eq!(issues[0].guest_pc, Some(0x10000));
        let fallback = crate::TapeHostCatalog::new(true);
        assert_eq!(fallback.check(&bytes).unwrap()[0].kind, "deferred");
        host.declare("Mac_InitFonts".into(), None, false);
        assert_eq!(host.check(&bytes).unwrap()[0].kind, "untyped");
        host.declare("Mac_InitFonts".into(), Some(3), true);
        assert_eq!(host.check(&bytes).unwrap()[0].kind, "signature");
        host.declare("Mac_InitFonts".into(), Some(4), true);
        assert!(host.check(&bytes).unwrap().is_empty());
        let result = DebugSession::create_from_tape_with_host(
            &bytes,
            None,
            None,
            Some(crate::TapeHostCatalog::default()),
        );
        assert!(result.err().unwrap().contains("68k 0x00010000"));
    }

    #[test]
    fn live_and_paused_views_agree_at_a_machine_boundary() {
        let bytes = tape(&[0x70, 42, 0x72, 1, 0x4e, 0x75]);
        let mut dbg = DebugSession::create_from_tape(&bytes).unwrap();
        let mut live = crate::host_bundle::TapeSession::new(&bytes, None, None, None).unwrap();
        assert_eq!(dbg.mac_registers().unwrap().read("D0"), None);
        dbg.toggle_guest_breakpoint(0x10002);
        let stop = dbg.continue_run();
        assert!(live.step_frame(stop.step_count() as u32));
        for reg in [dbg.mac_registers().unwrap(), live.mac_registers().unwrap()] {
            assert_eq!(reg.pc, Some(0x10002));
            assert_eq!(reg.read("D0"), Some(42));
            assert_eq!(reg.read("A7"), Some(0xfff00));
            assert_eq!(reg.read("D8"), None);
        }
        assert_eq!(dbg.memory_size(), live.memory_size());
        let mut copy = dbg.read_bytes(65536.0, 2.0).unwrap();
        assert_eq!(copy, [0x70, 42]);
        copy[0] = 0;
        assert_ne!(copy, dbg.read_bytes(65536.0, 2.0).unwrap());
        assert_eq!(live.read_bytes(65536.0, 2.0).unwrap(), [0x70, 42]);
        assert!(!live.step_frame(1024));
        assert!(live.mac_registers().is_none());
    }

    #[test]
    fn translated_registers_and_guest_breakpoints() {
        // MOVEQ #42,D0; MOVEQ #1,D1; RTS
        let mut dbg = translated(&[0x70, 42, 0x72, 1, 0x4e, 0x75]);
        assert!(dbg.snapshot().registers().contains("D0 = unset"));
        assert_eq!(dbg.snapshot().guest_pc(), None);
        assert!(!dbg.toggle_line_breakpoint(0x10000));
        assert!(dbg.toggle_guest_breakpoint(0x10000));
        let at_entry = dbg.continue_run();
        assert!(at_entry.hit_breakpoint());
        assert_eq!(at_entry.guest_pc(), Some(0x10000));
        assert_eq!(at_entry.source_line(), 0);
        assert!(at_entry.registers().contains("A7 = 0x000FFF00"));
        let inside = dbg.step_instruction();
        assert_eq!(inside.guest_pc(), Some(0x10000));
        let next = dbg.step_line();
        assert!(!next.hit_breakpoint());
        assert_eq!(next.guest_pc(), Some(0x10002));
        assert!(next.registers().contains("D0 = 0x0000002A"));
        assert!(dbg.toggle_guest_breakpoint(0x10004));
        let ret = dbg.continue_run();
        assert_eq!(ret.guest_pc(), Some(0x10004));
        assert!(ret.hit_breakpoint());
        assert!(ret.registers().contains("D1 = 0x00000001"));
        assert_eq!(dbg.continue_run().value(), "exit 42");
    }

    #[test]
    fn self_branch_reenters_the_same_guest_breakpoint() {
        let mut dbg = translated(&[0x60, 0xfe]); // BRA.S -2
        assert!(dbg.toggle_guest_breakpoint(0x10000));
        let first = dbg.continue_run();
        assert!(first.hit_breakpoint());
        let next = dbg.continue_run();
        assert!(next.hit_breakpoint());
        assert_eq!(next.guest_pc(), Some(0x10000));
        assert!(next.step_count() > first.step_count());
        dbg.clear_breakpoints();
        let over = dbg.step_over();
        assert_eq!(over.guest_pc(), Some(0x10000));
        assert_eq!(
            over.step_count() - next.step_count(),
            next.step_count() - first.step_count()
        );
    }

    #[test]
    fn single_step_basic_and_forth_to_completion() {
        let mut dbg = DebugSession::create(Language::Basic, "10 PRINT 6 * 7\n").unwrap();
        let start = dbg.snapshot();
        assert!(!start.done());
        assert_eq!(start.func_id(), 0);
        assert_eq!(start.pc(), 0);
        assert_eq!(start.step_count(), 0);
        assert!(start.frames().contains("f0"));

        let mut last = start;
        for _ in 0..200 {
            last = dbg.step_instruction();
            if last.done() {
                break;
            }
        }
        assert!(last.done());
        assert_eq!(last.output().trim(), "42");
        assert!(last.step_count() > 0);
        assert!(last.disasm().contains("; x"));

        // Forth single step exposes live data stack
        let mut fdbg = DebugSession::create(Language::Forth, "6 7 * .\n").unwrap();
        let mut fsnap = fdbg.snapshot();
        let mut saw_stack = false;
        for _ in 0..200 {
            fsnap = fdbg.step_instruction();
            if fsnap.lang_state().contains("42") {
                saw_stack = true;
            }
            if fsnap.done() {
                break;
            }
        }
        assert!(fsnap.done());
        assert_eq!(fsnap.output().trim(), "42");
        assert!(saw_stack);
    }

    #[test]
    fn single_step_lisp_scheme_and_logo_live_svg() {
        let mut ldbg = DebugSession::create(Language::Lisp, "(CONS 'A '(B))\n").unwrap();
        let mut lsnap = ldbg.snapshot();
        for _ in 0..500 {
            lsnap = ldbg.step_instruction();
            if lsnap.done() {
                break;
            }
        }
        assert!(lsnap.done());
        assert_eq!(lsnap.value(), "(A B)");

        let mut sdbg = DebugSession::create(Language::Scheme, "(+ 20 22)\n").unwrap();
        let mut ssnap = sdbg.snapshot();
        for _ in 0..5_000 {
            ssnap = sdbg.step_instruction();
            if ssnap.done() {
                break;
            }
        }
        assert!(ssnap.done());
        assert_eq!(ssnap.value(), "42");

        // Logo draws incrementally as we step!
        let mut gdbg = DebugSession::create(Language::Logo, "FD 50 RT 90 FD 50\n").unwrap();
        let init_svg = gdbg.snapshot().svg();
        assert!(init_svg.contains("<svg"));
        assert!(!init_svg.contains("<line"));
        let mut gsnap = gdbg.snapshot();
        for _ in 0..500 {
            gsnap = gdbg.step_instruction();
            if gsnap.done() {
                break;
            }
        }
        assert!(gsnap.done());
        assert!(gsnap.svg().contains("<line"));
        assert!(gsnap.lang_state().contains("2 segments"));

        // Verify fibonacci example starts cleanly
        let fib = example_source("basic", "fibonacci");
        let mut fib_dbg = DebugSession::create(Language::Basic, &fib).unwrap();
        let s1 = fib_dbg.step_instruction();
        assert!(!s1.done());
        assert_eq!(s1.step_count(), 1);
        assert!(!s1.registers().is_empty());
    }

    #[test]
    fn breakpoints_and_continue_run() {
        let fib = example_source("basic", "fibonacci");
        let mut dbg = DebugSession::create(Language::Basic, &fib).unwrap();
        // Step once to grab a real reachable PC, then set a breakpoint further down (`0x000c`!)
        assert!(dbg.toggle_breakpoint(0, 0x000c));
        let stopped = dbg.continue_run();
        assert!(!stopped.done());
        assert!(stopped.hit_breakpoint());
        assert_eq!(stopped.func_id(), 0);
        assert_eq!(stopped.pc(), 0x000c);
        assert_eq!(stopped.step_count(), 3);

        // Toggle breakpoint off and continue straight to completion at full speed!
        assert!(!dbg.toggle_breakpoint(0, 0x000c));
        dbg.clear_breakpoints();
        let finished = dbg.continue_run();
        assert!(finished.done());
        assert!(!finished.hit_breakpoint());
        assert!(finished.output().contains("F( 12 ) = 89"));
        assert_eq!(finished.step_count(), 604);
    }

    #[test]
    fn step_line_and_source_line_breakpoints() {
        let fib = example_source("basic", "fibonacci");
        let mut dbg = DebugSession::create(Language::Basic, &fib).unwrap();
        let s1 = dbg.step_line();
        assert!(!s1.done());
        assert!(s1.source_line() > 0);
        let first_line = s1.source_line();
        let s2 = dbg.step_line();
        assert!(!s2.done());
        assert_ne!(s2.source_line(), first_line);

        // Set a source-line breakpoint on the PRINT line inside the Fibonacci loop
        let print_line = fib
            .lines()
            .position(|l| l.contains("F("))
            .expect("fibonacci PRINT line") as u32
            + 1;
        assert!(dbg.toggle_line_breakpoint(print_line));
        let hit1 = dbg.continue_run();
        assert!(!hit1.done());
        assert!(hit1.hit_breakpoint());
        assert_eq!(hit1.source_line(), print_line);

        // Continue again -> re-enters the same PRINT line on the next loop iteration!
        let hit2 = dbg.continue_run();
        assert!(!hit2.done());
        assert!(hit2.hit_breakpoint());
        assert_eq!(hit2.source_line(), print_line);
        assert!(hit2.step_count() > hit1.step_count());

        assert!(!dbg.toggle_line_breakpoint(print_line));
        let done = dbg.continue_run();
        assert!(done.done());
        assert!(done.output().contains("F( 12 ) = 89"));
    }

    #[test]
    fn step_over_step_out_and_repl_debug_source() {
        // Multi-frame Lisp program so `step_over` skips helper internals and `step_out` returns to caller!
        let src = "(DEFUN HELPER (X)\n  (PLUS X 1))\n(DEFUN MAIN ()\n  (PLUS (HELPER 20) (HELPER 21)))\n(MAIN)\n";
        let mut dbg = DebugSession::create(Language::Lisp, src).unwrap();

        // Step in until we enter HELPER (call depth >= 2, line 2)
        let mut snap = dbg.snapshot();
        for _ in 0..200 {
            snap = dbg.step_instruction();
            if snap.frames().lines().count() >= 2 && snap.source_line() == 2 {
                break;
            }
        }
        let depth_in_helper = snap.frames().lines().count();
        assert!(depth_in_helper >= 2);

        // Step Out should return directly to a shallower call depth!
        let after_out = dbg.step_out();
        assert!(!after_out.done());
        assert!(after_out.frames().lines().count() < depth_in_helper);

        // Step Over from caller should advance cleanly and eventually finish with 43!
        let over = dbg.step_over();
        assert!(over.step_count() > after_out.step_count());
        let done = dbg.continue_run();
        assert!(done.done());
        assert_eq!(done.value(), "43");

        // Verify Repl::assemble_for_debug combines accumulated definitions with new expressions!
        let mut repl = crate::Repl::new("scheme").unwrap();
        assert!(repl.eval("(define (triple x) (* x 3))").ok());
        let combined = repl.assemble_for_debug("(triple 14)");
        let mut sdbg = DebugSession::create(Language::Scheme, &combined).unwrap();
        let res = sdbg.continue_run();
        assert!(res.done());
        assert_eq!(res.value(), "42");
    }

    #[test]
    fn single_step_c89_fibonacci() {
        let fib = example_source("c", "fibonacci");
        let mut dbg = DebugSession::create(Language::C, &fib).unwrap();
        let s0 = dbg.snapshot();
        assert!(!s0.done());
        let s1 = dbg.step_line();
        assert!(!s1.done());
        assert!(s1.lang_state().contains("sp=0x"));
        let fin = dbg.continue_run();
        assert!(fin.done());
        assert!(fin.output().contains("fib(10) = 55"));
    }
}
