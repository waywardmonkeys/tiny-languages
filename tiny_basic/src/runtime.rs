//! Host ABI bindings and runner for executing compiled Tiny BASIC tapes on
//! `execution_tape::vm::Vm`.

use crate::compiler::{
    CompiledBasic, SYM_ARR_GET, SYM_ARR_SET, SYM_FOR_PUSH, SYM_FOR_STEP, SYM_INPUT_NUM,
    SYM_POP_RET, SYM_PRINT_NL, SYM_PRINT_NUM, SYM_PRINT_SET_WIDTH, SYM_PRINT_SPC, SYM_PRINT_STR,
    SYM_PUSH_RET, SYM_RND, SYM_SIZE,
};
use execution_tape::host::{HostContext, HostError, HostSig, ValueRef};
use execution_tape::host_binding::HostFunctions;
use execution_tape::module::ValueType;
use execution_tape::trace::TraceMask;
use execution_tape::value::{FuncId, FuncRef, Value};
use execution_tape::vm::{Limits, TrapInfo, Vm};
use std::collections::VecDeque;
use std::io::{self, BufRead, Write};
use std::sync::Arc;

/// Maximum nested GOSUB depth.
const MAX_GOSUB_DEPTH: usize = 256;

/// Maximum nested FOR loop depth.
const MAX_FOR_DEPTH: usize = 128;

/// Default Palo Alto Tiny BASIC `@(...)` 16-bit integer array size (in cells).
const DEFAULT_ARRAY_CELLS: usize = 4096;

#[derive(Debug, Clone, Copy)]
struct ForFrame {
    var: i32,
    limit: i16,
    step: i16,
    site_id: i32,
}

/// Mutable I/O, array, PRNG, FOR loop, and GOSUB stack state owned by the host
/// during one BASIC run.
pub struct BasicHostState<R, W> {
    pub reader: R,
    pub writer: W,
    /// Optional scripted numeric inputs (used in tests / non-interactive runs).
    pub scripted_inputs: VecDeque<i16>,
    /// Current horizontal column on the output line (for comma zone spacing).
    col: usize,
    /// Active numeric field width set by PATB `#n` in PRINT (0 = default unpadded).
    print_width: usize,
    /// Runtime GOSUB return-site stack.
    gosub_stack: Vec<i32>,
    /// Runtime FOR/NEXT loop stack.
    for_stack: Vec<ForFrame>,
    /// Palo Alto Tiny BASIC single 16-bit signed integer array `@(0..N)`.
    array: Vec<i16>,
    /// Deterministic xorshift64 PRNG state for `RND(n)`.
    rng_state: u64,
}

impl<R, W> BasicHostState<R, W> {
    pub fn new(reader: R, writer: W) -> Self {
        Self {
            reader,
            writer,
            scripted_inputs: VecDeque::new(),
            col: 0,
            print_width: 0,
            gosub_stack: Vec::new(),
            for_stack: Vec::new(),
            array: vec![0i16; DEFAULT_ARRAY_CELLS],
            rng_state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn with_inputs(mut self, inputs: impl IntoIterator<Item = i16>) -> Self {
        self.scripted_inputs.extend(inputs);
        self
    }

    pub fn with_rng_seed(mut self, seed: u64) -> Self {
        self.rng_state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        self
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }
}

fn host_print_str<R, W: Write>(
    state: &mut BasicHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Str(s)] = args else {
        unreachable!("verified HostSig");
    };
    state
        .writer
        .write_all(s.as_bytes())
        .map_err(|_| HostError::Failed)?;
    let _ = state.writer.flush();
    state.col += s.chars().count();
    Ok(0)
}

fn host_print_set_width<R, W>(
    state: &mut BasicHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I32(w)] = args else {
        unreachable!("verified HostSig");
    };
    state.print_width = if *w > 0 { (*w as usize).min(255) } else { 0 };
    Ok(0)
}

fn host_print_num<R, W: Write>(
    state: &mut BasicHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I32(n)] = args else {
        unreachable!("verified HostSig");
    };
    let s = if state.print_width > 0 {
        format!("{n:>width$}", width = state.print_width)
    } else {
        format!("{n}")
    };
    state
        .writer
        .write_all(s.as_bytes())
        .map_err(|_| HostError::Failed)?;
    let _ = state.writer.flush();
    state.col += s.len();
    Ok(0)
}

fn host_print_spc<R, W: Write>(
    state: &mut BasicHostState<R, W>,
    _args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    state
        .writer
        .write_all(b" ")
        .map_err(|_| HostError::Failed)?;
    let _ = state.writer.flush();
    state.col += 1;
    Ok(0)
}

fn host_print_nl<R, W: Write>(
    state: &mut BasicHostState<R, W>,
    _args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    state
        .writer
        .write_all(b"\n")
        .map_err(|_| HostError::Failed)?;
    let _ = state.writer.flush();
    state.col = 0;
    state.print_width = 0;
    Ok(0)
}

fn host_input_num<R: BufRead, W: Write>(
    state: &mut BasicHostState<R, W>,
    _args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    if let Some(val) = state.scripted_inputs.pop_front() {
        rets[0] = Value::I32(i32::from(val));
        return Ok(0);
    }
    loop {
        state
            .writer
            .write_all(b"? ")
            .map_err(|_| HostError::Failed)?;
        let _ = state.writer.flush();
        let mut line = String::new();
        let n = state
            .reader
            .read_line(&mut line)
            .map_err(|_| HostError::Failed)?;
        if n == 0 {
            return Err(HostError::Failed);
        }
        state.col = 0;
        if let Ok(parsed) = line.trim().parse::<i16>() {
            rets[0] = Value::I32(i32::from(parsed));
            return Ok(0);
        }
        let _ = state.writer.write_all(b"REDO FROM START\n");
    }
}

fn host_push_ret<R, W>(
    state: &mut BasicHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I32(site_id)] = args else {
        unreachable!("verified HostSig");
    };
    if state.gosub_stack.len() >= MAX_GOSUB_DEPTH {
        return Err(HostError::Failed);
    }
    state.gosub_stack.push(*site_id);
    Ok(0)
}

fn host_pop_ret<R, W>(
    state: &mut BasicHostState<R, W>,
    _args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let Some(site_id) = state.gosub_stack.pop() else {
        rets[0] = Value::I32(0);
        return Ok(0);
    };
    rets[0] = Value::I32(site_id);
    Ok(0)
}

fn host_arr_get<R, W>(
    state: &mut BasicHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I32(idx)] = args else {
        unreachable!("verified HostSig");
    };
    if *idx < 0 || (*idx as usize) >= state.array.len() {
        return Err(HostError::Failed);
    }
    rets[0] = Value::I32(i32::from(state.array[*idx as usize]));
    Ok(0)
}

fn host_arr_set<R, W>(
    state: &mut BasicHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I32(idx), ValueRef::I32(val)] = args else {
        unreachable!("verified HostSig");
    };
    if *idx < 0 || (*idx as usize) >= state.array.len() {
        return Err(HostError::Failed);
    }
    state.array[*idx as usize] = *val as i16;
    Ok(0)
}

fn host_rnd<R, W>(
    state: &mut BasicHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I32(n)] = args else {
        unreachable!("verified HostSig");
    };
    if *n <= 0 {
        return Err(HostError::Failed);
    }
    let val = (state.next_rand() % (*n as u64)) as i32 + 1;
    rets[0] = Value::I32(val);
    Ok(0)
}

fn host_size<R, W>(
    state: &mut BasicHostState<R, W>,
    _args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    // Classic PATB SIZE returns available bytes (clamped to i16::MAX).
    let bytes = (state.array.len() * 2).min(i16::MAX as usize) as i32;
    rets[0] = Value::I32(bytes);
    Ok(0)
}

fn host_for_push<R, W>(
    state: &mut BasicHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [
        ValueRef::I32(var),
        ValueRef::I32(limit),
        ValueRef::I32(step),
        ValueRef::I32(site_id),
    ] = args
    else {
        unreachable!("verified HostSig");
    };
    // If re-entering a FOR loop for the same variable, pop any stale frame for it
    // (classic BASIC behavior when jumping out of a FOR loop and restarting it).
    if let Some(pos) = state.for_stack.iter().rposition(|f| f.var == *var) {
        state.for_stack.truncate(pos);
    }
    debug_assert!(state.for_stack.len() < MAX_FOR_DEPTH);
    state.for_stack.push(ForFrame {
        var: *var,
        limit: *limit as i16,
        step: *step as i16,
        site_id: *site_id,
    });
    Ok(0)
}

fn host_for_step<R, W>(
    state: &mut BasicHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I32(var), ValueRef::I32(cur)] = args else {
        unreachable!("verified HostSig");
    };
    let Some(pos) = state.for_stack.iter().rposition(|f| f.var == *var) else {
        rets[0] = Value::I32(*cur);
        rets[1] = Value::I32(-1);
        return Ok(0);
    };
    // Drop any abandoned inner frames above the matching FOR variable
    state.for_stack.truncate(pos + 1);
    let frame = state.for_stack[pos];
    let next_i32 = (*cur as i16) as i32 + i32::from(frame.step);
    let next_i16 = next_i32 as i16;
    let keep_going = if frame.step >= 0 {
        next_i32 <= i32::from(frame.limit)
    } else {
        next_i32 >= i32::from(frame.limit)
    };
    rets[0] = Value::I32(i32::from(next_i16));
    if keep_going {
        rets[1] = Value::I32(frame.site_id);
    } else {
        state.for_stack.pop();
        rets[1] = Value::I32(0);
    }
    Ok(0)
}

/// Build the `HostFunctions` registry for Tiny BASIC tapes.
pub fn build_host_functions<R: BufRead + 'static, W: Write + 'static>()
-> HostFunctions<BasicHostState<R, W>> {
    let mut funcs = HostFunctions::new();
    funcs
        .register(
            SYM_PRINT_STR,
            HostSig {
                args: vec![ValueType::Str],
                rets: vec![],
            },
            host_print_str,
        )
        .expect("register print_str");
    funcs
        .register(
            SYM_PRINT_NUM,
            HostSig {
                args: vec![ValueType::I32],
                rets: vec![],
            },
            host_print_num,
        )
        .expect("register print_num");
    funcs
        .register(
            SYM_PRINT_SPC,
            HostSig {
                args: vec![],
                rets: vec![],
            },
            host_print_spc,
        )
        .expect("register print_spc");
    funcs
        .register(
            SYM_PRINT_NL,
            HostSig {
                args: vec![],
                rets: vec![],
            },
            host_print_nl,
        )
        .expect("register print_nl");
    funcs
        .register(
            SYM_PRINT_SET_WIDTH,
            HostSig {
                args: vec![ValueType::I32],
                rets: vec![],
            },
            host_print_set_width,
        )
        .expect("register print_set_width");
    funcs
        .register(
            SYM_INPUT_NUM,
            HostSig {
                args: vec![],
                rets: vec![ValueType::I32],
            },
            host_input_num,
        )
        .expect("register input_num");
    funcs
        .register(
            SYM_PUSH_RET,
            HostSig {
                args: vec![ValueType::I32],
                rets: vec![],
            },
            host_push_ret,
        )
        .expect("register push_ret");
    funcs
        .register(
            SYM_POP_RET,
            HostSig {
                args: vec![],
                rets: vec![ValueType::I32],
            },
            host_pop_ret,
        )
        .expect("register pop_ret");
    funcs
        .register(
            SYM_ARR_GET,
            HostSig {
                args: vec![ValueType::I32],
                rets: vec![ValueType::I32],
            },
            host_arr_get,
        )
        .expect("register arr_get");
    funcs
        .register(
            SYM_ARR_SET,
            HostSig {
                args: vec![ValueType::I32, ValueType::I32],
                rets: vec![],
            },
            host_arr_set,
        )
        .expect("register arr_set");
    funcs
        .register(
            SYM_RND,
            HostSig {
                args: vec![ValueType::I32],
                rets: vec![ValueType::I32],
            },
            host_rnd,
        )
        .expect("register rnd");
    funcs
        .register(
            SYM_SIZE,
            HostSig {
                args: vec![],
                rets: vec![ValueType::I32],
            },
            host_size,
        )
        .expect("register size");
    funcs
        .register(
            SYM_FOR_PUSH,
            HostSig {
                args: vec![
                    ValueType::I32,
                    ValueType::I32,
                    ValueType::I32,
                    ValueType::I32,
                ],
                rets: vec![],
            },
            host_for_push,
        )
        .expect("register for_push");
    funcs
        .register(
            SYM_FOR_STEP,
            HostSig {
                args: vec![ValueType::I32, ValueType::I32],
                rets: vec![ValueType::I32, ValueType::I32],
            },
            host_for_step,
        )
        .expect("register for_step");
    funcs
}

/// Run a compiled Tiny BASIC tape with the given host state and VM limits.
pub fn run_compiled<R: BufRead + 'static, W: Write + 'static>(
    compiled: &CompiledBasic,
    state: BasicHostState<R, W>,
    limits: Limits,
) -> Result<Vm<execution_tape::host_binding::BoundHost<BasicHostState<R, W>>>, TrapInfo> {
    run_compiled_traced(compiled, state, limits, TraceMask::NONE, None)
}

/// Execute a compiled Tiny BASIC program with an optional `execution_tape` `TraceSink`.
pub fn run_compiled_traced<R: BufRead + 'static, W: Write + 'static>(
    compiled: &CompiledBasic,
    state: BasicHostState<R, W>,
    limits: Limits,
    mask: TraceMask,
    sink: Option<&mut dyn execution_tape::trace::TraceSink>,
) -> Result<Vm<execution_tape::host_binding::BoundHost<BasicHostState<R, W>>>, TrapInfo> {
    let funcs = build_host_functions::<R, W>();
    let verified = Arc::new(compiled.verified.clone());
    let bindings = funcs
        .bind(&verified)
        .expect("Tiny BASIC host signatures match");
    let mut vm = Vm::new(bindings.with_state(state), limits);
    let unit = vm
        .install(verified)
        .expect("install verified Tiny BASIC unit");
    vm.run(FuncRef::new(unit, FuncId(0)), &[], mask, sink)?;
    Ok(vm)
}

/// Convenience helper: parse, compile, and run Tiny BASIC source in memory,
/// returning captured stdout.
pub fn run_source_captured(
    source: &str,
    inputs: impl IntoIterator<Item = i16>,
) -> Result<String, Box<dyn std::error::Error>> {
    let parsed = crate::parser::parse_program(source)?;
    let compiled = crate::compiler::compile_program("inline.bas", source, &parsed)?;
    let state = BasicHostState::new(io::empty(), Vec::<u8>::new()).with_inputs(inputs);
    let limits = Limits {
        fuel: 1_000_000,
        ..Limits::default()
    };
    let vm = run_compiled(&compiled, state, limits)?;
    Ok(String::from_utf8(vm.host().state().writer.clone())?)
}
