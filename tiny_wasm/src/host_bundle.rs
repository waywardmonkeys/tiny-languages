//! Pluggable JavaScript host bundle bridge for C89 tapes running in WASM, plus
//! an interactive [`TapeSession`] that drives a `.tape` across browser
//! `requestAnimationFrame` slices with a live shared framebuffer & mouse input.

use execution_tape::disasm::disassemble;
use execution_tape::host::HostError;
use execution_tape::program::Program;
use execution_tape::trace::TraceMask;
use execution_tape::value::{FuncRef, Value};
use execution_tape::vm::{ComputationId, Limits, RunStatus, Trap, TurnOptions, TurnOutcome, Vm};
use std::cell::Cell;
use std::io::{self, Write};
use std::rc::Rc;
use std::sync::Arc;
use tiny_c::runtime::{
    CHostState, DynamicCHost, ExternalHostFn, FramebufferDesc, PixelFormat, extract_data_segment,
    extract_global_addrs, find_entry_func,
};
use wasm_bindgen::prelude::*;

type WasmCState = CHostState<io::Empty, Vec<u8>>;

/// Scoped handle passed to JS host bundle functions during a `host_call` or
/// bundle `init(ctx)`. Automatically invalidated as soon as the synchronous JS
/// callback returns.
#[wasm_bindgen]
pub struct TapeHostContext {
    ptr: Rc<Cell<*mut WasmCState>>,
}

impl TapeHostContext {
    fn state(&self) -> Result<&WasmCState, JsValue> {
        let p = self.ptr.get();
        // SAFETY: `ptr` is non-null exclusively during the synchronous JS call
        // that borrows `&mut WasmCState`, and is reset to null immediately after.
        unsafe { p.as_ref() }
            .ok_or_else(|| JsValue::from_str("TapeHostContext is no longer active"))
    }

    fn state_mut(&mut self) -> Result<&mut WasmCState, JsValue> {
        let p = self.ptr.get();
        // SAFETY: exclusive `&mut WasmCState` held for the duration of the call.
        unsafe { p.as_mut() }
            .ok_or_else(|| JsValue::from_str("TapeHostContext is no longer active"))
    }
}

#[wasm_bindgen]
impl TapeHostContext {
    /// Allocate `bytes` from the tape's C heap (returns address or `0` on OOM).
    pub fn alloc(&mut self, bytes: u32) -> Result<f64, JsValue> {
        Ok(self.state_mut()?.alloc(bytes as usize) as f64)
    }

    /// Look up the linear memory address of a C global variable by name
    /// (returns `0` if not present in the tape's `TINYCSYM` table).
    pub fn global_addr(&self, name: &str) -> Result<f64, JsValue> {
        Ok(self.state()?.global_addr(name).unwrap_or(0) as f64)
    }

    /// Declare a guest-memory framebuffer so the browser UI displays and
    /// repaints it on every Run, Debug step, and `requestAnimationFrame` tick.
    /// Supported `format`: `"mono1"` (Mac 1-bit MSB) or `"rgba32"`.
    pub fn set_framebuffer(
        &mut self,
        addr: f64,
        width: u32,
        height: u32,
        stride: u32,
        format: &str,
    ) -> Result<(), JsValue> {
        let fmt = match format {
            "mono1" => PixelFormat::Mono1,
            "rgba32" => PixelFormat::Rgba32,
            other => {
                return Err(JsValue::from_str(&format!(
                    "unsupported pixel format: {other}"
                )));
            }
        };
        self.state_mut()?.set_framebuffer(FramebufferDesc {
            addr: addr as i64,
            width,
            height,
            stride,
            format: fmt,
        });
        Ok(())
    }

    /// Live `<canvas>` mouse X coordinate (in framebuffer pixels).
    pub fn mouse_x(&self) -> Result<i32, JsValue> {
        Ok(self.state()?.mouse_x)
    }

    /// Live `<canvas>` mouse Y coordinate (in framebuffer pixels).
    pub fn mouse_y(&self) -> Result<i32, JsValue> {
        Ok(self.state()?.mouse_y)
    }

    /// Whether the primary mouse button is currently pressed on the `<canvas>`.
    pub fn mouse_down(&self) -> Result<bool, JsValue> {
        Ok(self.state()?.mouse_down)
    }

    /// Ask an interactive `TapeSession` to end the current `requestAnimationFrame`
    /// quantum cleanly so the browser can paint the framebuffer and poll input.
    pub fn yield_frame(&mut self) -> Result<(), JsValue> {
        self.state_mut()?.yield_requested = true;
        Ok(())
    }

    /// Most recent string formatted by guest `printf` (used by `__stdout` host hooks).
    pub fn last_stdout(&self) -> Result<String, JsValue> {
        Ok(self.state()?.last_stdout.clone())
    }

    /// Append text to the tape's stdout output stream.
    pub fn print(&mut self, text: &str) -> Result<(), JsValue> {
        self.state_mut()?
            .writer
            .write_all(text.as_bytes())
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn read_u8(&self, addr: f64) -> Result<u8, JsValue> {
        self.state()?
            .read_u8(addr as i64)
            .ok_or_else(|| JsValue::from_str("memory read out of bounds"))
    }

    pub fn read_i16(&self, addr: f64) -> Result<i16, JsValue> {
        self.state()?
            .read_i16(addr as i64)
            .ok_or_else(|| JsValue::from_str("memory read out of bounds"))
    }

    pub fn read_i32(&self, addr: f64) -> Result<i32, JsValue> {
        self.state()?
            .read_i32(addr as i64)
            .ok_or_else(|| JsValue::from_str("memory read out of bounds"))
    }

    pub fn read_i64(&self, addr: f64) -> Result<f64, JsValue> {
        self.state()?
            .read_i64(addr as i64)
            .map(|v| v as f64)
            .ok_or_else(|| JsValue::from_str("memory read out of bounds"))
    }

    pub fn write_u8(&mut self, addr: f64, val: u8) -> Result<(), JsValue> {
        if self.state_mut()?.write_u8(addr as i64, val) {
            Ok(())
        } else {
            Err(JsValue::from_str("memory write out of bounds"))
        }
    }

    pub fn write_i16(&mut self, addr: f64, val: i16) -> Result<(), JsValue> {
        if self.state_mut()?.write_i16(addr as i64, val) {
            Ok(())
        } else {
            Err(JsValue::from_str("memory write out of bounds"))
        }
    }

    pub fn write_i32(&mut self, addr: f64, val: i32) -> Result<(), JsValue> {
        if self.state_mut()?.write_i32(addr as i64, val) {
            Ok(())
        } else {
            Err(JsValue::from_str("memory write out of bounds"))
        }
    }

    pub fn write_i64(&mut self, addr: f64, val: f64) -> Result<(), JsValue> {
        if self.state_mut()?.write_i64(addr as i64, val as i64) {
            Ok(())
        } else {
            Err(JsValue::from_str("memory write out of bounds"))
        }
    }

    pub fn read_cstring(&self, addr: f64) -> Result<String, JsValue> {
        self.state()?
            .read_cstring(addr as i64)
            .ok_or_else(|| JsValue::from_str("cstring read out of bounds"))
    }

    pub fn write_cstring(&mut self, addr: f64, text: &str) -> Result<(), JsValue> {
        if self.state_mut()?.write_cstring(addr as i64, text) {
            Ok(())
        } else {
            Err(JsValue::from_str("cstring write out of bounds"))
        }
    }

    /// Current size of the linear C memory in bytes.
    pub fn memory_size(&self) -> Result<u32, JsValue> {
        Ok(self.state()?.memory.len() as u32)
    }
}

/// Build a [`DynamicCHost`] optionally backed by JS bundle `init` and `dispatch`
/// callbacks.
pub fn make_dynamic_host(
    mut state: WasmCState,
    js_init: Option<js_sys::Function>,
    js_dispatch: Option<js_sys::Function>,
) -> Result<DynamicCHost<io::Empty, Vec<u8>>, String> {
    if let Some(init_fn) = js_init {
        let slot = Rc::new(Cell::new(&mut state as *mut WasmCState));
        let js_ctx = JsValue::from(TapeHostContext {
            ptr: Rc::clone(&slot),
        });
        let res = init_fn.call1(&JsValue::NULL, &js_ctx);
        slot.set(std::ptr::null_mut());
        if let Err(err) = res {
            return Err(format!("host init() threw: {err:?}"));
        }
    }

    let mut host = DynamicCHost::new(state);
    if let Some(dispatch) = js_dispatch {
        let handler: ExternalHostFn<io::Empty, Vec<u8>> = Box::new(move |st, sym, args| {
            let js_args = js_sys::Array::new_with_length(args.len() as u32);
            for (i, &v) in args.iter().enumerate() {
                js_args.set(i as u32, JsValue::from_f64(v as f64));
            }
            let slot = Rc::new(Cell::new(st as *mut WasmCState));
            let js_ctx = JsValue::from(TapeHostContext {
                ptr: Rc::clone(&slot),
            });
            let js_sym = JsValue::from_str(sym);
            let res = dispatch.call3(&JsValue::NULL, &js_ctx, &js_sym, &js_args);
            slot.set(std::ptr::null_mut());
            match res {
                Ok(val) => {
                    if val.is_undefined() || val.is_null() {
                        Ok(None)
                    } else if let Some(n) = val.as_f64() {
                        Ok(Some(n as i64))
                    } else if let Some(b) = val.as_bool() {
                        Ok(Some(i64::from(b)))
                    } else {
                        Err(HostError::Failed)
                    }
                }
                Err(_) => Err(HostError::Failed),
            }
        });
        host = host.with_external(handler);
    }
    Ok(host)
}

fn ram_range(mem: &[u8], addr: f64, len: f64) -> Option<&[u8]> {
    // Reject fractional and wrapping JS inputs before conversion to a Wasm index.
    if ![addr, len]
        .into_iter()
        .all(|v| v >= 0.0 && v <= u32::MAX as f64 && v.fract() == 0.0)
    {
        return None;
    }
    let start = addr as usize;
    mem.get(start..start.checked_add(len as usize)?)
}

pub(crate) fn copy_ram(mem: &[u8], addr: f64, len: f64) -> Result<Vec<u8>, JsValue> {
    ram_range(mem, addr, len)
        .map(<[u8]>::to_vec)
        .ok_or_else(|| JsValue::from_str("memory read out of bounds"))
}

/// Interactive `requestAnimationFrame`-driven tape session!
///
/// Resumes a paused `execution_tape::Vm` computation for a bounded instruction
/// quantum per animation frame (stopping early whenever a host function calls
/// `ctx.yield_frame()`), exposing live stdout, mouse input, and zero-copy RGBA
/// framebuffer blitting to a browser `<canvas>`.
#[wasm_bindgen]
pub struct TapeSession {
    vm: Vm<DynamicCHost<io::Empty, Vec<u8>>>,
    program: Arc<execution_tape::verifier::VerifiedProgram>,
    saved: Option<ComputationId>,
    mac: bool,
    total_instrs: u64,
    value: String,
    error: String,
}

#[wasm_bindgen]
impl TapeSession {
    /// Decode & verify a `.tape` binary with an optional JS host bundle, ready
    /// to drive via [`TapeSession::step_frame`].
    #[wasm_bindgen(constructor)]
    pub fn new(
        bytes: &[u8],
        js_init: Option<js_sys::Function>,
        js_dispatch: Option<js_sys::Function>,
        catalog: Option<crate::TapeHostCatalog>,
    ) -> Result<Self, JsValue> {
        let program = Program::decode(bytes)
            .map_err(|e| JsValue::from_str(&format!("tape decode error: {e:?}")))?;
        let verified = execution_tape::verifier::verify_program_owned(
            program,
            &execution_tape::verifier::VerifyConfig::default(),
        )
        .map_err(|e| JsValue::from_str(&format!("tape verification failed: {e:?}")))?;
        if let Some(host) = catalog {
            host.validate(&verified)
                .map_err(|e| JsValue::from_str(&e))?;
        }
        let program_out = verified.program();
        let data_seg = extract_data_segment(program_out);
        let global_addrs = extract_global_addrs(program_out);
        let state = CHostState::new(io::empty(), Vec::<u8>::new(), &data_seg)
            .with_global_addrs(global_addrs);
        let host =
            make_dynamic_host(state, js_init, js_dispatch).map_err(|e| JsValue::from_str(&e))?;

        Self::start(verified, host)
    }

    fn start(
        verified: execution_tape::verifier::VerifiedProgram,
        host: DynamicCHost<io::Empty, Vec<u8>>,
    ) -> Result<Self, JsValue> {
        let mac = crate::debug::is_mac(verified.program());
        let program = Arc::new(verified);
        let entry = find_entry_func(program.program());
        // Generous per-turn limits so interactive games run smoothly across frames
        let limits = Limits {
            fuel: u64::MAX / 4,
            max_host_calls: u64::MAX / 4,
            max_saved_computations: 4,
            ..Limits::default()
        };
        let mut vm = Vm::new(host, limits);
        let unit = vm
            .install(Arc::clone(&program))
            .map_err(|e| JsValue::from_str(&format!("{e:?}")))?;
        let comp_id = vm
            .spawn(FuncRef::new(unit, entry), Vec::new())
            .map_err(|e| JsValue::from_str(&format!("{e:?}")))?;

        Ok(Self {
            vm,
            program,
            saved: Some(comp_id),
            mac,
            total_instrs: 0,
            value: String::new(),
            error: String::new(),
        })
    }

    /// Update live mouse pointer coordinates (in framebuffer pixels) and button state.
    pub fn set_mouse(&mut self, x: i32, y: i32, down: bool) {
        let st = self.vm.host_mut().state_mut();
        st.mouse_x = x;
        st.mouse_y = y;
        st.mouse_down = down;
    }

    /// Current live mouse pointer X coordinate.
    pub fn mouse_x(&self) -> i32 {
        self.vm.host().state().mouse_x
    }

    /// Current live mouse pointer Y coordinate.
    pub fn mouse_y(&self) -> i32 {
        self.vm.host().state().mouse_y
    }

    /// Current live mouse button state.
    pub fn mouse_down(&self) -> bool {
        self.vm.host().state().mouse_down
    }

    /// Linear memory size in bytes.
    pub fn memory_size(&self) -> u32 {
        self.vm.host().state().memory.len() as u32
    }

    /// Look up a tape global symbol address by name (returns `0` if absent).
    pub fn global_addr(&self, name: &str) -> f64 {
        self.vm.host().state().global_addr(name).unwrap_or(0) as f64
    }

    /// List all tape global symbol names as JSON (for AI/script introspection).
    pub fn global_names_json(&self) -> String {
        let mut names: Vec<&str> = self
            .vm
            .host()
            .state()
            .global_addrs
            .keys()
            .map(String::as_str)
            .collect();
        names.sort_unstable();
        let mut out = String::from("[");
        for (i, n) in names.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            for ch in n.chars() {
                if ch == '"' || ch == '\\' {
                    out.push('\\');
                }
                out.push(ch);
            }
            out.push('"');
        }
        out.push(']');
        out
    }

    /// Read one unsigned byte from guest linear memory.
    pub fn read_u8(&self, addr: f64) -> Result<u8, JsValue> {
        self.vm
            .host()
            .state()
            .read_u8(addr as i64)
            .ok_or_else(|| JsValue::from_str("memory read out of bounds"))
    }

    /// Read a little-endian signed 16-bit integer from guest linear memory.
    pub fn read_i16(&self, addr: f64) -> Result<i16, JsValue> {
        self.vm
            .host()
            .state()
            .read_i16(addr as i64)
            .ok_or_else(|| JsValue::from_str("memory read out of bounds"))
    }

    /// Read a little-endian signed 32-bit integer from guest linear memory.
    pub fn read_i32(&self, addr: f64) -> Result<i32, JsValue> {
        self.vm
            .host()
            .state()
            .read_i32(addr as i64)
            .ok_or_else(|| JsValue::from_str("memory read out of bounds"))
    }

    /// Copy a checked range of raw linear RAM between live frames.
    pub fn read_bytes(&self, addr: f64, len: f64) -> Result<Vec<u8>, JsValue> {
        copy_ram(&self.vm.host().state().memory, addr, len)
    }

    /// Snapshot the machine registers at this frame boundary, if marked.
    pub fn mac_registers(&self) -> Option<crate::debug::MacRegisters> {
        if !self.mac {
            return None;
        }
        crate::debug::MacRegisters::capture(&self.vm, self.saved?, &self.program)
    }

    /// Write one byte to guest linear memory.
    pub fn write_u8(&mut self, addr: f64, val: u8) -> Result<(), JsValue> {
        if self.vm.host_mut().state_mut().write_u8(addr as i64, val) {
            Ok(())
        } else {
            Err(JsValue::from_str("memory write out of bounds"))
        }
    }

    /// Write a little-endian 16-bit integer to guest linear memory.
    pub fn write_i16(&mut self, addr: f64, val: i16) -> Result<(), JsValue> {
        if self.vm.host_mut().state_mut().write_i16(addr as i64, val) {
            Ok(())
        } else {
            Err(JsValue::from_str("memory write out of bounds"))
        }
    }

    /// Write a little-endian 32-bit integer to guest linear memory.
    pub fn write_i32(&mut self, addr: f64, val: i32) -> Result<(), JsValue> {
        if self.vm.host_mut().state_mut().write_i32(addr as i64, val) {
            Ok(())
        } else {
            Err(JsValue::from_str("memory write out of bounds"))
        }
    }

    /// Read the guest linear address of the declared framebuffer (`0` if none).
    #[wasm_bindgen(getter)]
    pub fn fb_addr(&self) -> f64 {
        self.vm
            .host()
            .state()
            .framebuffer
            .map(|f| f.addr as f64)
            .unwrap_or(0.0)
    }

    /// Read the guest framebuffer stride in bytes (`0` if none).
    #[wasm_bindgen(getter)]
    pub fn fb_stride(&self) -> u32 {
        self.vm
            .host()
            .state()
            .framebuffer
            .map(|f| f.stride)
            .unwrap_or(0)
    }

    /// Run at most `max_instrs` instructions, stopping immediately after a host
    /// requests a frame. A zero budget only queries whether the session is live.
    pub fn step_frame(&mut self, max_instrs: u32) -> bool {
        if max_instrs == 0 {
            return self.saved.is_some();
        }
        let Some(comp_id) = self.saved.take() else {
            return false;
        };
        self.vm.host_mut().state_mut().yield_requested = false;
        let budget = u64::from(max_instrs);
        let opts = TurnOptions::default().yield_host_calls();
        let mut turn = match self.vm.resume(comp_id, opts) {
            Ok(t) => t,
            Err(e) => {
                self.error = format!("resume failed: {e:?}");
                return false;
            }
        };

        let mut trapped: Option<execution_tape::vm::TrapInfo> = None;
        while turn.work().instructions < budget {
            match turn.drive(budget - turn.work().instructions) {
                Ok(RunStatus::AwaitingHost) => {
                    let request = turn.pending_host_call().expect("awaiting host");
                    if let Err(trap) = request.dispatch() {
                        trapped = Some(trap);
                        break;
                    }
                    if turn.host().state().yield_requested {
                        break;
                    }
                }
                Ok(_) => break,
                Err(trap) => {
                    trapped = Some(trap);
                    break;
                }
            }
        }
        self.total_instrs = self.total_instrs.saturating_add(turn.work().instructions);

        if let Some(trap) = trapped {
            if matches!(trap.trap, Trap::TrapCode(tiny_c::compiler::TRAP_EXIT)) {
                let code = turn.host().state().exit_code.unwrap_or(0);
                self.value = format!("exit {code}");
            } else {
                self.error = format!("runtime trap: {trap}");
            }
            let _ = turn.finish();
            return false;
        }

        match turn.finish() {
            Ok(TurnOutcome::Saved(next_id)) => {
                self.saved = Some(next_id);
                true
            }
            Ok(TurnOutcome::Returned(vals)) => {
                if let Some(Value::I64(n)) = vals.first() {
                    self.value = format!("exit {n}");
                }
                false
            }
            Ok(TurnOutcome::Trapped(trap)) => {
                self.error = format!("runtime trap: {trap}");
                false
            }
            Ok(_) => false,
            Err(_) => {
                self.error = "failed to save paused tape session".into();
                false
            }
        }
    }

    #[wasm_bindgen(getter)]
    pub fn done(&self) -> bool {
        self.saved.is_none()
    }

    #[wasm_bindgen(getter)]
    pub fn instrs(&self) -> u64 {
        self.total_instrs
    }

    #[wasm_bindgen(getter)]
    pub fn output(&self) -> String {
        String::from_utf8_lossy(&self.vm.host().state().writer).into_owned()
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
    pub fn disasm(&self) -> String {
        format!("{}", disassemble(self.program.program()))
    }

    #[wasm_bindgen(getter)]
    pub fn fb_width(&self) -> u32 {
        self.vm
            .host()
            .state()
            .framebuffer
            .map(|f| f.width)
            .unwrap_or(0)
    }

    #[wasm_bindgen(getter)]
    pub fn fb_height(&self) -> u32 {
        self.vm
            .host()
            .state()
            .framebuffer
            .map(|f| f.height)
            .unwrap_or(0)
    }

    /// Return tightly packed `fb_width * fb_height * 4` RGBA pixels (empty if no framebuffer).
    pub fn blit_rgba(&self) -> Vec<u8> {
        self.vm
            .host()
            .state()
            .blit_framebuffer_rgba()
            .unwrap_or_default()
    }

    /// Keep `TraceMask` referenced cleanly if needed later; returns `true` if a framebuffer is declared.
    pub fn has_framebuffer(&self) -> bool {
        let _ = TraceMask::NONE;
        self.vm.host().state().framebuffer.is_some()
    }
}

#[cfg(test)]
mod frame_tests {
    use super::*;
    use execution_tape::asm::{Asm, FunctionSig, ProgramBuilder, Reg};
    use execution_tape::host::HostSig;
    use execution_tape::program::ValueType;

    #[test]
    fn memory_inspection_rejects_wrapping_or_fractional_indices() {
        let mem = &[1, 2, 3];
        assert_eq!(ram_range(mem, 1.0, 2.0), Some(&mem[1..]));
        assert_eq!(ram_range(mem, 3.0, 0.0), Some(&mem[3..]));
        for v in [
            f64::NAN,
            f64::INFINITY,
            -1.0,
            1.25,
            4.0,
            u32::MAX as f64 + 1.0,
        ] {
            assert!(ram_range(mem, v, 0.0).is_none());
            assert!(ram_range(mem, 0.0, v).is_none());
        }
    }

    fn session(fail: bool) -> TapeSession {
        let mut b = ProgramBuilder::new();
        let frame = b.host_sig_for(
            "frame",
            HostSig {
                args: vec![],
                rets: vec![],
            },
        );
        let main = b
            .declare_function(FunctionSig {
                arg_types: vec![],
                ret_types: vec![ValueType::I64],
            })
            .unwrap();
        let mut a = Asm::new();
        a.set_register_types(vec![ValueType::Unit]);
        let result = a.alloc_register(ValueType::I64);
        a.host_call_sig_id(Reg::EFFECT, frame, Reg::EFFECT, &[], &[]);
        a.const_i64(result, 42).ret(Reg::EFFECT, &[result]);
        b.define_function(main, a).unwrap();
        let program =
            execution_tape::verifier::verify_program_owned(b.build(), &Default::default()).unwrap();
        let host = DynamicCHost::new(CHostState::new(
            io::empty(),
            Vec::new(),
            &extract_data_segment(program.program()),
        ))
        .with_external(Box::new(move |state, _, _| {
            if fail {
                return Err(HostError::Failed);
            }
            state.yield_requested = true;
            Ok(Some(0))
        }));
        TapeSession::start(program, host).unwrap()
    }

    #[test]
    fn yield_stops_at_the_request_and_counts_only_executed_instructions() {
        let mut s = session(false);
        assert!(s.step_frame(0));
        assert_eq!(s.instrs(), 0);
        assert!(s.step_frame(512));
        assert_eq!(s.instrs(), 1);
        assert!(s.step_frame(1));
        assert!(!s.step_frame(512));
        assert_eq!(s.instrs(), 3);
        assert_eq!(s.value, "exit 42");
    }

    #[test]
    fn failed_request_counts_once() {
        let mut s = session(true);
        assert!(!s.step_frame(512));
        assert!(!s.error.is_empty());
        assert!(!s.step_frame(512));
        assert_eq!(s.instrs(), 1);
    }
}
