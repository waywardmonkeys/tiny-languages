//! Host ABI bindings and runner for executing compiled ANSI C89 tapes on
//! `execution_tape::vm::Vm`.
//!
//! Linear memory layout (default 1 MiB):
//! - `[0 .. static_len)`        : NULL guard (0..8) + string literals + globals
//! - `[heap_start .. sp)`       : bump/malloc heap (grows upward)
//! - `[sp .. memory.len())`     : call-frame local stack (grows downward)

use crate::compiler::{
    CompiledC, DataSegment, SYM_CALLOC, SYM_EXIT, SYM_FRAME_POP, SYM_FRAME_PUSH, SYM_FREE,
    SYM_GETCHAR, SYM_LOAD8S, SYM_LOAD8U, SYM_LOAD16BE, SYM_LOAD16S, SYM_LOAD16U, SYM_LOAD32BE,
    SYM_LOAD32S, SYM_LOAD32U, SYM_LOAD64, SYM_MALLOC, SYM_MEMCPY, SYM_MEMSET, SYM_PRINTF_ARG,
    SYM_PRINTF_FLUSH, SYM_PUTCHAR, SYM_PUTS, SYM_STORE8, SYM_STORE16, SYM_STORE16BE, SYM_STORE32,
    SYM_STORE32BE, SYM_STORE64, SYM_STRCMP, SYM_STRCPY, SYM_STRLEN, TRAP_EXIT,
};
use execution_tape::host::{Host, HostContext, HostError, HostSig, SigHash, ValueRef};
use execution_tape::host_binding::HostFunctions;
use execution_tape::program::{ConstId, Program, ValueType};
use execution_tape::trace::TraceMask;
use execution_tape::value::{FuncId, FuncRef, Value};
use execution_tape::vm::{Limits, Trap, TrapInfo, Vm};
use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::sync::Arc;

/// Constant-pool marker for the 68k register layout and instruction spans.
/// Spans 1 through 2^32 encode guest address + 1. Other spans are synthetic.
pub const M68K_DEBUG: &[u8] = b"TINY68K\x01";

/// Type alias for a `Vm` bound to [`CHostState`].
pub type CVm<R, W> = Vm<DynamicCHost<R, W>>;

/// Pixel encoding of a guest-memory framebuffer declared by a host bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Classic Macintosh 1-bit monochrome, MSB-first (`1` = black, `0` = white).
    Mono1,
    /// Packed 32-bit RGBA (`[R, G, B, A]` per pixel).
    Rgba32,
}

// Expand one packed byte into eight opaque MSB-first pixels at a time.
static MONO_RGBA: [[u8; 32]; 256] = {
    let mut rows = [[255; 32]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut x = 0;
        while x < 8 {
            if byte & (0x80 >> x) != 0 {
                rows[byte][4 * x] = 0;
                rows[byte][4 * x + 1] = 0;
                rows[byte][4 * x + 2] = 0;
            }
            x += 1;
        }
        byte += 1;
    }
    rows
};

/// Describes a framebuffer living inside [`CHostState::memory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FramebufferDesc {
    pub addr: i64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: PixelFormat,
}

/// Default linear C memory size (1 MiB).
const DEFAULT_MEM_BYTES: usize = 1024 * 1024;

/// Mutable C89 VM host state (linear byte memory, stack pointer, heap bump
/// pointer, staged `printf` varargs, exit status, and I/O streams).
pub struct CHostState<R, W> {
    pub reader: R,
    pub writer: W,
    pub scripted_input: VecDeque<u8>,
    pub memory: Vec<u8>,
    pub heap_ptr: usize,
    pub stack_ptr: usize,
    pub printf_args: Vec<i64>,
    pub exit_code: Option<i64>,
    /// Global symbol addresses (`name -> linear memory address`) extracted from the tape.
    pub global_addrs: HashMap<String, i64>,
    /// Optional framebuffer living inside `memory`, declared by a host bundle.
    pub framebuffer: Option<FramebufferDesc>,
    /// Live mouse input state fed by interactive hosts (e.g. browser `<canvas>`).
    pub mouse_x: i32,
    pub mouse_y: i32,
    pub mouse_down: bool,
    /// Set by a host handler (`ctx.yield_frame()`) to end the current rAF slice early.
    pub yield_requested: bool,
    /// Most recent string formatted by `printf` (readable by host bundles via `ctx.last_stdout()`).
    pub last_stdout: String,
}

impl<R, W> CHostState<R, W> {
    pub fn new(reader: R, writer: W, data: &DataSegment) -> Self {
        let mem_size = DEFAULT_MEM_BYTES.max(data.bytes.len() + 65_536);
        let mut memory = vec![0u8; mem_size];
        memory[..data.bytes.len()].copy_from_slice(&data.bytes);
        let heap_ptr = (data.bytes.len() + 15) & !15;
        Self {
            reader,
            writer,
            scripted_input: VecDeque::new(),
            memory,
            heap_ptr,
            stack_ptr: mem_size,
            printf_args: Vec::new(),
            exit_code: None,
            global_addrs: HashMap::new(),
            framebuffer: None,
            mouse_x: 0,
            mouse_y: 0,
            mouse_down: false,
            yield_requested: false,
            last_stdout: String::new(),
        }
    }

    pub fn with_input(mut self, bytes: impl IntoIterator<Item = u8>) -> Self {
        self.scripted_input.extend(bytes);
        self
    }

    fn check_range(&self, addr: i64, len: usize) -> Result<usize, HostError> {
        if addr <= 0 {
            return Err(HostError::Failed);
        }
        let start = usize::try_from(addr).map_err(|_| HostError::Failed)?;
        let end = start.checked_add(len).ok_or(HostError::Failed)?;
        if end > self.memory.len() {
            return Err(HostError::Failed);
        }
        Ok(start)
    }

    fn read_cstr(&self, addr: i64) -> Result<Vec<u8>, HostError> {
        if addr <= 0 {
            return Err(HostError::Failed);
        }
        let mut pos = addr as usize;
        let mut out = Vec::new();
        while pos < self.memory.len() {
            let b = self.memory[pos];
            if b == 0 {
                return Ok(out);
            }
            out.push(b);
            pos += 1;
        }
        Err(HostError::Failed)
    }

    fn alloc_heap(&mut self, bytes: usize) -> i64 {
        let size = bytes.max(1);
        let aligned = (self.heap_ptr + 7) & !7;
        let Some(end) = aligned.checked_add(size) else {
            return 0;
        };
        if end > self.stack_ptr {
            return 0;
        }
        self.heap_ptr = (end + 7) & !7;
        aligned as i64
    }

    /// Allocate `bytes` from the C heap (returns 0 on OOM).
    pub fn alloc(&mut self, bytes: usize) -> i64 {
        self.alloc_heap(bytes)
    }

    pub fn read_u8(&self, addr: i64) -> Option<u8> {
        let p = self.check_range(addr, 1).ok()?;
        Some(self.memory[p])
    }

    pub fn read_i16(&self, addr: i64) -> Option<i16> {
        let p = self.check_range(addr, 2).ok()?;
        Some(i16::from_le_bytes(self.memory[p..p + 2].try_into().ok()?))
    }

    pub fn read_i32(&self, addr: i64) -> Option<i32> {
        let p = self.check_range(addr, 4).ok()?;
        Some(i32::from_le_bytes(self.memory[p..p + 4].try_into().ok()?))
    }

    pub fn read_i64(&self, addr: i64) -> Option<i64> {
        let p = self.check_range(addr, 8).ok()?;
        Some(i64::from_le_bytes(self.memory[p..p + 8].try_into().ok()?))
    }

    pub fn write_u8(&mut self, addr: i64, val: u8) -> bool {
        let Ok(p) = self.check_range(addr, 1) else {
            return false;
        };
        self.memory[p] = val;
        true
    }

    pub fn write_i16(&mut self, addr: i64, val: i16) -> bool {
        let Ok(p) = self.check_range(addr, 2) else {
            return false;
        };
        self.memory[p..p + 2].copy_from_slice(&val.to_le_bytes());
        true
    }

    pub fn write_i32(&mut self, addr: i64, val: i32) -> bool {
        let Ok(p) = self.check_range(addr, 4) else {
            return false;
        };
        self.memory[p..p + 4].copy_from_slice(&val.to_le_bytes());
        true
    }

    pub fn write_i64(&mut self, addr: i64, val: i64) -> bool {
        let Ok(p) = self.check_range(addr, 8) else {
            return false;
        };
        self.memory[p..p + 8].copy_from_slice(&val.to_le_bytes());
        true
    }

    pub fn read_cstring(&self, addr: i64) -> Option<String> {
        let bytes = self.read_cstr(addr).ok()?;
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn write_cstring(&mut self, addr: i64, text: &str) -> bool {
        let bytes = text.as_bytes();
        let Ok(p) = self.check_range(addr, bytes.len() + 1) else {
            return false;
        };
        self.memory[p..p + bytes.len()].copy_from_slice(bytes);
        self.memory[p + bytes.len()] = 0;
        true
    }

    pub fn with_global_addrs(mut self, map: HashMap<String, i64>) -> Self {
        self.global_addrs = map;
        self
    }

    pub fn global_addr(&self, name: &str) -> Option<i64> {
        self.global_addrs.get(name).copied()
    }

    pub fn set_framebuffer(&mut self, desc: FramebufferDesc) {
        self.framebuffer = Some(desc);
    }

    /// Unpack the guest framebuffer into tightly packed `width * height * 4` RGBA bytes.
    /// Returns `None` if a row is too short or the framebuffer exceeds guest memory.
    pub fn blit_framebuffer_rgba(&self) -> Option<Vec<u8>> {
        let fb = self.framebuffer?;
        let w = fb.width as usize;
        let h = fb.height as usize;
        let stride = fb.stride as usize;
        let base = usize::try_from(fb.addr).ok()?;
        let row_bytes = w.checked_mul(4)?;
        let required = match fb.format {
            PixelFormat::Mono1 => w.div_ceil(8),
            PixelFormat::Rgba32 => row_bytes,
        };
        if stride < required {
            return None;
        }
        let src = self.memory.get(base..)?.get(..h.checked_mul(stride)?)?;
        let mut rgba = Vec::with_capacity(h.checked_mul(row_bytes)?);
        if w == 0 {
            return Some(rgba);
        }
        for row in src.chunks_exact(stride) {
            match fb.format {
                PixelFormat::Mono1 => {
                    for &byte in &row[..w / 8] {
                        rgba.extend_from_slice(&MONO_RGBA[byte as usize]);
                    }
                    if !w.is_multiple_of(8) {
                        rgba.extend_from_slice(&MONO_RGBA[row[w / 8] as usize][..(w % 8) * 4]);
                    }
                }
                PixelFormat::Rgba32 => rgba.extend_from_slice(&row[..row_bytes]),
            }
        }
        Some(rgba)
    }
}

fn as_i64(v: ValueRef<'_>) -> Result<i64, HostError> {
    match v {
        ValueRef::I64(n) => Ok(n),
        _ => Err(HostError::Failed),
    }
}

// Widths 2 and 4 share the same bounds and byte order rules. Charge one
// unit of host work per byte even though there is only one host call.
fn load_be<const N: usize, R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let ([ValueRef::I64(addr)], [out]) = (args, rets) else {
        return Err(HostError::SignatureMismatch);
    };
    let p = s.check_range(*addr, N)?;
    let mut bytes = [0u8; 8];
    bytes[8 - N..].copy_from_slice(&s.memory[p..p + N]);
    *out = Value::I64(i64::from_be_bytes(bytes));
    Ok(N as u64)
}

fn store_be<const N: usize, R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let ([ValueRef::I64(addr), ValueRef::I64(value)], []) = (args, rets) else {
        return Err(HostError::SignatureMismatch);
    };
    let p = s.check_range(*addr, N)?;
    s.memory[p..p + N].copy_from_slice(&value.to_be_bytes()[8 - N..]);
    Ok(N as u64)
}

fn h_load8s<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 1)?;
    rets[0] = Value::I64(i64::from(s.memory[p] as i8));
    Ok(1)
}

fn h_load8u<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 1)?;
    rets[0] = Value::I64(i64::from(s.memory[p]));
    Ok(1)
}

fn h_load16s<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 2)?;
    let v = i16::from_le_bytes(s.memory[p..p + 2].try_into().expect("2 bytes"));
    rets[0] = Value::I64(i64::from(v));
    Ok(1)
}

fn h_load16u<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 2)?;
    let v = u16::from_le_bytes(s.memory[p..p + 2].try_into().expect("2 bytes"));
    rets[0] = Value::I64(i64::from(v));
    Ok(1)
}

fn h_load32s<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 4)?;
    let v = i32::from_le_bytes(s.memory[p..p + 4].try_into().expect("4 bytes"));
    rets[0] = Value::I64(i64::from(v));
    Ok(1)
}

fn h_load32u<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 4)?;
    let v = u32::from_le_bytes(s.memory[p..p + 4].try_into().expect("4 bytes"));
    rets[0] = Value::I64(i64::from(v));
    Ok(1)
}

fn h_load64<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 8)?;
    let v = i64::from_le_bytes(s.memory[p..p + 8].try_into().expect("8 bytes"));
    rets[0] = Value::I64(v);
    Ok(1)
}

fn h_store8<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 1)?;
    s.memory[p] = as_i64(args[1])? as u8;
    Ok(1)
}

fn h_store16<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 2)?;
    let v = as_i64(args[1])? as i16;
    s.memory[p..p + 2].copy_from_slice(&v.to_le_bytes());
    Ok(1)
}

fn h_store32<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 4)?;
    let v = as_i64(args[1])? as i32;
    s.memory[p..p + 4].copy_from_slice(&v.to_le_bytes());
    Ok(1)
}

fn h_store64<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let p = s.check_range(as_i64(args[0])?, 8)?;
    let v = as_i64(args[1])?;
    s.memory[p..p + 8].copy_from_slice(&v.to_le_bytes());
    Ok(1)
}

fn h_frame_push<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let size = as_i64(args[0])?;
    if size < 0 {
        return Err(HostError::Failed);
    }
    let sz = size as usize;
    let new_sp = s.stack_ptr.checked_sub(sz).ok_or(HostError::Failed)?;
    if new_sp < s.heap_ptr {
        return Err(HostError::Failed);
    }
    s.memory[new_sp..s.stack_ptr].fill(0);
    s.stack_ptr = new_sp;
    rets[0] = Value::I64(new_sp as i64);
    Ok(1)
}

fn h_frame_pop<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let size = as_i64(args[0])?;
    if size < 0 {
        return Err(HostError::Failed);
    }
    let new_sp = s
        .stack_ptr
        .checked_add(size as usize)
        .ok_or(HostError::Failed)?;
    if new_sp > s.memory.len() {
        return Err(HostError::Failed);
    }
    s.stack_ptr = new_sp;
    Ok(1)
}

fn h_putchar<R, W: Write>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let ch = as_i64(args[0])? as u8;
    s.writer.write_all(&[ch]).map_err(|_| HostError::Failed)?;
    rets[0] = Value::I64(i64::from(ch));
    Ok(1)
}

fn h_getchar<R: Read, W>(
    s: &mut CHostState<R, W>,
    _args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    if let Some(b) = s.scripted_input.pop_front() {
        rets[0] = Value::I64(i64::from(b));
        return Ok(1);
    }
    let mut buf = [0u8; 1];
    match s.reader.read(&mut buf) {
        Ok(0) => {
            rets[0] = Value::I64(-1); // EOF
            Ok(1)
        }
        Ok(_) => {
            rets[0] = Value::I64(i64::from(buf[0]));
            Ok(1)
        }
        Err(_) => Err(HostError::Failed),
    }
}

fn h_puts<R, W: Write>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let bytes = s.read_cstr(as_i64(args[0])?)?;
    s.writer.write_all(&bytes).map_err(|_| HostError::Failed)?;
    s.writer.write_all(b"\n").map_err(|_| HostError::Failed)?;
    rets[0] = Value::I64((bytes.len() + 1) as i64);
    Ok(1)
}

fn h_printf_arg<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    s.printf_args.push(as_i64(args[0])?);
    Ok(1)
}

fn h_printf_flush<R, W: Write>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let fmt_bytes = s.read_cstr(as_i64(args[0])?)?;
    let fmt_str = String::from_utf8_lossy(&fmt_bytes).into_owned();
    let staged = std::mem::take(&mut s.printf_args);
    let mut arg_idx = 0usize;
    let mut out = String::new();
    let chars: Vec<char> = fmt_str.chars().collect();
    let mut i = 0usize;

    while i < chars.len() {
        if chars[i] != '%' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= chars.len() {
            break;
        }
        if chars[i] == '%' {
            out.push('%');
            i += 1;
            continue;
        }
        let mut left_align = false;
        let mut zero_pad = false;
        while i < chars.len() && matches!(chars[i], '-' | '0' | '+' | ' ') {
            if chars[i] == '-' {
                left_align = true;
            } else if chars[i] == '0' {
                zero_pad = true;
            }
            i += 1;
        }
        let mut width = 0usize;
        while i < chars.len() && chars[i].is_ascii_digit() {
            width = width * 10 + (chars[i] as usize - '0' as usize);
            i += 1;
        }
        while i < chars.len() && matches!(chars[i], 'l' | 'h') {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let spec = chars[i];
        i += 1;
        let val = staged.get(arg_idx).copied().unwrap_or(0);
        arg_idx += 1;

        let formatted = match spec {
            'd' | 'i' => format!("{val}"),
            'u' => format!("{}", val as u64),
            'x' => format!("{:x}", val as u64),
            'X' => format!("{:X}", val as u64),
            'o' => format!("{:o}", val as u64),
            'p' => format!("0x{:x}", val as u64),
            'c' => ((val as u8) as char).to_string(),
            's' => {
                if val == 0 {
                    "(null)".to_string()
                } else {
                    let bytes = s.read_cstr(val)?;
                    String::from_utf8_lossy(&bytes).into_owned()
                }
            }
            other => format!("%{other}"),
        };

        if width > formatted.len() {
            let pad_len = width - formatted.len();
            let pad_ch = if zero_pad && !left_align { '0' } else { ' ' };
            if left_align {
                out.push_str(&formatted);
                for _ in 0..pad_len {
                    out.push(' ');
                }
            } else {
                for _ in 0..pad_len {
                    out.push(pad_ch);
                }
                out.push_str(&formatted);
            }
        } else {
            out.push_str(&formatted);
        }
    }

    s.writer
        .write_all(out.as_bytes())
        .map_err(|_| HostError::Failed)?;
    s.last_stdout = out;
    rets[0] = Value::I64(s.last_stdout.len() as i64);
    Ok(1)
}

fn h_malloc<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let n = as_i64(args[0])?;
    let ptr = if n < 0 { 0 } else { s.alloc_heap(n as usize) };
    rets[0] = Value::I64(ptr);
    Ok(1)
}

fn h_calloc<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let count = as_i64(args[0])?;
    let size = as_i64(args[1])?;
    let ptr = if count < 0 || size < 0 {
        0
    } else if let Some(total) = (count as usize).checked_mul(size as usize) {
        let p = s.alloc_heap(total);
        if p != 0 {
            s.memory[p as usize..p as usize + total].fill(0);
        }
        p
    } else {
        0
    };
    rets[0] = Value::I64(ptr);
    Ok(1)
}

fn h_free<R, W>(
    _s: &mut CHostState<R, W>,
    _args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    Ok(1)
}

fn h_memcpy<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let dst = as_i64(args[0])?;
    let src = as_i64(args[1])?;
    let n = as_i64(args[2])?;
    if n < 0 {
        return Err(HostError::Failed);
    }
    let len = n as usize;
    if len > 0 {
        let dp = s.check_range(dst, len)?;
        let sp = s.check_range(src, len)?;
        let tmp = s.memory[sp..sp + len].to_vec();
        s.memory[dp..dp + len].copy_from_slice(&tmp);
    }
    rets[0] = Value::I64(dst);
    Ok(1)
}

fn h_memset<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let dst = as_i64(args[0])?;
    let val = as_i64(args[1])? as u8;
    let n = as_i64(args[2])?;
    if n < 0 {
        return Err(HostError::Failed);
    }
    let len = n as usize;
    if len > 0 {
        let dp = s.check_range(dst, len)?;
        s.memory[dp..dp + len].fill(val);
    }
    rets[0] = Value::I64(dst);
    Ok(1)
}

fn h_strlen<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let bytes = s.read_cstr(as_i64(args[0])?)?;
    rets[0] = Value::I64(bytes.len() as i64);
    Ok(1)
}

fn h_strcmp<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let a = s.read_cstr(as_i64(args[0])?)?;
    let b = s.read_cstr(as_i64(args[1])?)?;
    let cmp = match a.cmp(&b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    };
    rets[0] = Value::I64(cmp);
    Ok(1)
}

fn h_strcpy<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let dst = as_i64(args[0])?;
    let bytes = s.read_cstr(as_i64(args[1])?)?;
    let dp = s.check_range(dst, bytes.len() + 1)?;
    s.memory[dp..dp + bytes.len()].copy_from_slice(&bytes);
    s.memory[dp + bytes.len()] = 0;
    rets[0] = Value::I64(dst);
    Ok(1)
}

fn h_exit<R, W>(
    s: &mut CHostState<R, W>,
    args: &[ValueRef<'_>],
    _rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    s.exit_code = Some(as_i64(args[0])?);
    Ok(1)
}

pub fn build_host_functions<R: Read + 'static, W: Write + 'static>()
-> HostFunctions<CHostState<R, W>> {
    let mut f = HostFunctions::new();
    let i1_to_i1 = || HostSig {
        args: vec![ValueType::I64],
        rets: vec![ValueType::I64],
    };
    let i2_to_0 = || HostSig {
        args: vec![ValueType::I64, ValueType::I64],
        rets: vec![],
    };
    let i2_to_i1 = || HostSig {
        args: vec![ValueType::I64, ValueType::I64],
        rets: vec![ValueType::I64],
    };
    let i3_to_i1 = || HostSig {
        args: vec![ValueType::I64, ValueType::I64, ValueType::I64],
        rets: vec![ValueType::I64],
    };
    f.register(SYM_LOAD16BE, i1_to_i1(), load_be::<2, R, W>)
        .expect("big endian import");
    f.register(SYM_STORE16BE, i2_to_0(), store_be::<2, R, W>)
        .expect("big endian import");
    f.register(SYM_LOAD32BE, i1_to_i1(), load_be::<4, R, W>)
        .expect("big endian import");
    f.register(SYM_STORE32BE, i2_to_0(), store_be::<4, R, W>)
        .expect("big endian import");
    f.register(SYM_LOAD8S, i1_to_i1(), h_load8s)
        .expect("load8s");
    f.register(SYM_LOAD8U, i1_to_i1(), h_load8u)
        .expect("load8u");
    f.register(SYM_LOAD16S, i1_to_i1(), h_load16s)
        .expect("load16s");
    f.register(SYM_LOAD16U, i1_to_i1(), h_load16u)
        .expect("load16u");
    f.register(SYM_LOAD32S, i1_to_i1(), h_load32s)
        .expect("load32s");
    f.register(SYM_LOAD32U, i1_to_i1(), h_load32u)
        .expect("load32u");
    f.register(SYM_LOAD64, i1_to_i1(), h_load64)
        .expect("load64");
    f.register(SYM_STORE8, i2_to_0(), h_store8).expect("store8");
    f.register(SYM_STORE16, i2_to_0(), h_store16)
        .expect("store16");
    f.register(SYM_STORE32, i2_to_0(), h_store32)
        .expect("store32");
    f.register(SYM_STORE64, i2_to_0(), h_store64)
        .expect("store64");
    f.register(SYM_FRAME_PUSH, i1_to_i1(), h_frame_push)
        .expect("frame_push");
    f.register(
        SYM_FRAME_POP,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![],
        },
        h_frame_pop,
    )
    .expect("frame_pop");
    f.register(SYM_PUTCHAR, i1_to_i1(), h_putchar)
        .expect("putchar");
    f.register(
        SYM_GETCHAR,
        HostSig {
            args: vec![],
            rets: vec![ValueType::I64],
        },
        h_getchar,
    )
    .expect("getchar");
    f.register(SYM_PUTS, i1_to_i1(), h_puts).expect("puts");
    f.register(
        SYM_PRINTF_ARG,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![],
        },
        h_printf_arg,
    )
    .expect("printf_arg");
    f.register(SYM_PRINTF_FLUSH, i1_to_i1(), h_printf_flush)
        .expect("printf_flush");
    f.register(SYM_MALLOC, i1_to_i1(), h_malloc)
        .expect("malloc");
    f.register(SYM_CALLOC, i2_to_i1(), h_calloc)
        .expect("calloc");
    f.register(
        SYM_FREE,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![],
        },
        h_free,
    )
    .expect("free");
    f.register(SYM_MEMCPY, i3_to_i1(), h_memcpy)
        .expect("memcpy");
    f.register(SYM_MEMSET, i3_to_i1(), h_memset)
        .expect("memset");
    f.register(SYM_STRLEN, i1_to_i1(), h_strlen)
        .expect("strlen");
    f.register(SYM_STRCMP, i2_to_i1(), h_strcmp)
        .expect("strcmp");
    f.register(SYM_STRCPY, i2_to_i1(), h_strcpy)
        .expect("strcpy");
    f.register(
        SYM_EXIT,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![],
        },
        h_exit,
    )
    .expect("exit");
    f
}

/// Extract the embedded static data segment (`b"TINYC\0\0\0"` + bytes) from a
/// decoded `execution_tape::program::Program`, or return an 8-byte NULL guard
/// if the tape has no embedded static data.
pub fn extract_data_segment(program: &Program) -> DataSegment {
    for idx in 0..program.const_pool.len() {
        if let Ok(bytes) = program.const_bytes(ConstId(idx as u32))
            && let Some(rest) = bytes.strip_prefix(b"TINYC\0\0\0")
        {
            return DataSegment {
                bytes: rest.to_vec(),
            };
        }
    }
    DataSegment {
        bytes: vec![0u8; 8],
    }
}

/// Extract the embedded `TINYCSYM` global symbol table (`name -> addr`) from a
/// decoded `execution_tape::program::Program`.
pub fn extract_global_addrs(program: &Program) -> HashMap<String, i64> {
    let mut map = HashMap::new();
    for idx in 0..program.const_pool.len() {
        if let Ok(bytes) = program.const_bytes(ConstId(idx as u32))
            && let Some(rest) = bytes.strip_prefix(b"TINYCSYM")
        {
            if rest.len() < 4 {
                break;
            }
            let count = u32::from_le_bytes(rest[0..4].try_into().expect("4 bytes")) as usize;
            let mut pos = 4usize;
            for _ in 0..count {
                if pos + 2 > rest.len() {
                    break;
                }
                let nlen =
                    u16::from_le_bytes(rest[pos..pos + 2].try_into().expect("2 bytes")) as usize;
                pos += 2;
                if pos + nlen + 8 > rest.len() {
                    break;
                }
                if let Ok(name) = std::str::from_utf8(&rest[pos..pos + nlen]) {
                    let addr = i64::from_le_bytes(
                        rest[pos + nlen..pos + nlen + 8]
                            .try_into()
                            .expect("8 bytes"),
                    );
                    map.insert(name.to_string(), addr);
                }
                pos += nlen + 8;
            }
            break;
        }
    }
    map
}

/// Find the entry `FuncId` for a decoded C89 tape (`main` if named, else `FuncId(0)`).
pub fn find_entry_func(program: &Program) -> FuncId {
    for idx in 0..program.functions.len() {
        let fid = FuncId(idx as u32);
        if program.function_name(fid) == Some("main") {
            return fid;
        }
    }
    FuncId(0)
}

/// Dynamic late-binding `Host` for compiled C89 tapes.
///
/// Built-in `c.*` memory/runtime/stdlib symbols are handled directly on
/// [`CHostState`]; any external/undefined FFI symbol (e.g. `Mac_InitFonts`,
/// `Mac_TickCount`) returns `Err(HostError::UnknownSymbol)` at call time so the
/// VM executes right up to the missing external call and raises a clean
/// `Trap::HostCallFailed { symbol, sig_hash, error: HostError::UnknownSymbol }`!
/// Pluggable external FFI callback for [`DynamicCHost`].
///
/// Called whenever the VM executes a `host_call` whose symbol is not one of the
/// built-in `c.*` runtime functions. Return:
/// - `Ok(Some(ret_val))` to answer the call with `ret_val`
/// - `Ok(None)` if the bundle does not define `symbol` (VM traps with `UnknownSymbol`)
/// - `Err(err)` to raise a host error / trap directly
pub type ExternalHostFn<R, W> =
    Box<dyn FnMut(&mut CHostState<R, W>, &str, &[i64]) -> Result<Option<i64>, HostError>>;

pub struct DynamicCHost<R, W> {
    state: CHostState<R, W>,
    external: Option<ExternalHostFn<R, W>>,
}

impl<R, W> DynamicCHost<R, W> {
    pub fn new(state: CHostState<R, W>) -> Self {
        Self {
            state,
            external: None,
        }
    }

    pub fn with_external(mut self, handler: ExternalHostFn<R, W>) -> Self {
        self.external = Some(handler);
        self
    }

    pub fn state(&self) -> &CHostState<R, W> {
        &self.state
    }

    pub fn state_mut(&mut self) -> &mut CHostState<R, W> {
        &mut self.state
    }
}

impl<R: Read + 'static, W: Write + 'static> Host for DynamicCHost<R, W> {
    fn call(
        &mut self,
        symbol: &str,
        _sig_hash: SigHash,
        args: &[ValueRef<'_>],
        rets: &mut [Value],
        ctx: HostContext<'_, '_>,
    ) -> Result<u64, HostError> {
        match symbol {
            SYM_LOAD16BE => load_be::<2, R, W>(&mut self.state, args, rets, ctx),
            SYM_STORE16BE => store_be::<2, R, W>(&mut self.state, args, rets, ctx),
            SYM_LOAD32BE => load_be::<4, R, W>(&mut self.state, args, rets, ctx),
            SYM_STORE32BE => store_be::<4, R, W>(&mut self.state, args, rets, ctx),
            SYM_LOAD8S => h_load8s(&mut self.state, args, rets, ctx),
            SYM_LOAD8U => h_load8u(&mut self.state, args, rets, ctx),
            SYM_LOAD16S => h_load16s(&mut self.state, args, rets, ctx),
            SYM_LOAD16U => h_load16u(&mut self.state, args, rets, ctx),
            SYM_LOAD32S => h_load32s(&mut self.state, args, rets, ctx),
            SYM_LOAD32U => h_load32u(&mut self.state, args, rets, ctx),
            SYM_LOAD64 => h_load64(&mut self.state, args, rets, ctx),
            SYM_STORE8 => h_store8(&mut self.state, args, rets, ctx),
            SYM_STORE16 => h_store16(&mut self.state, args, rets, ctx),
            SYM_STORE32 => h_store32(&mut self.state, args, rets, ctx),
            SYM_STORE64 => h_store64(&mut self.state, args, rets, ctx),
            SYM_FRAME_PUSH => h_frame_push(&mut self.state, args, rets, ctx),
            SYM_FRAME_POP => h_frame_pop(&mut self.state, args, rets, ctx),
            SYM_PUTCHAR => h_putchar(&mut self.state, args, rets, ctx),
            SYM_GETCHAR => h_getchar(&mut self.state, args, rets, ctx),
            SYM_PUTS => h_puts(&mut self.state, args, rets, ctx),
            SYM_PRINTF_ARG => h_printf_arg(&mut self.state, args, rets, ctx),
            SYM_PRINTF_FLUSH => {
                let cost = h_printf_flush(&mut self.state, args, rets, ctx)?;
                if let Some(handler) = self.external.as_mut() {
                    let _ = handler(&mut self.state, "__stdout", &[]);
                }
                Ok(cost)
            }
            SYM_MALLOC => h_malloc(&mut self.state, args, rets, ctx),
            SYM_CALLOC => h_calloc(&mut self.state, args, rets, ctx),
            SYM_FREE => h_free(&mut self.state, args, rets, ctx),
            SYM_MEMCPY => h_memcpy(&mut self.state, args, rets, ctx),
            SYM_MEMSET => h_memset(&mut self.state, args, rets, ctx),
            SYM_STRLEN => h_strlen(&mut self.state, args, rets, ctx),
            SYM_STRCMP => h_strcmp(&mut self.state, args, rets, ctx),
            SYM_STRCPY => h_strcpy(&mut self.state, args, rets, ctx),
            SYM_EXIT => h_exit(&mut self.state, args, rets, ctx),
            _ => {
                if let Some(handler) = self.external.as_mut() {
                    let mut i64_args = Vec::with_capacity(args.len());
                    for a in args {
                        i64_args.push(as_i64(*a)?);
                    }
                    match handler(&mut self.state, symbol, &i64_args)? {
                        Some(v) => {
                            if !rets.is_empty() {
                                rets[0] = Value::I64(v);
                            }
                            Ok(1)
                        }
                        None => Err(HostError::UnknownSymbol),
                    }
                } else {
                    Err(HostError::UnknownSymbol)
                }
            }
        }
    }
}

/// Run a compiled ANSI C89 tape starting at `entry` (`main`), returning
/// `(exit_code, vm)`.
pub fn run_compiled<R: Read + 'static, W: Write + 'static>(
    compiled: &CompiledC,
    entry: FuncId,
    state: CHostState<R, W>,
    limits: Limits,
) -> Result<(i64, CVm<R, W>), TrapInfo> {
    run_compiled_traced(compiled, entry, state, limits, TraceMask::NONE, None)
}

/// Execute a compiled C89 program with an optional `execution_tape` `TraceSink`.
pub fn run_compiled_traced<R: Read + 'static, W: Write + 'static>(
    compiled: &CompiledC,
    entry: FuncId,
    state: CHostState<R, W>,
    limits: Limits,
    mask: TraceMask,
    sink: Option<&mut dyn execution_tape::trace::TraceSink>,
) -> Result<(i64, CVm<R, W>), TrapInfo> {
    let verified = Arc::new(compiled.verified.clone());
    let mut vm = Vm::new(DynamicCHost::new(state), limits);
    let unit = vm.install(verified).expect("install verified C unit");
    match vm.run(FuncRef::new(unit, entry), &[], mask, sink) {
        Ok(rets) => {
            let code = match rets.first() {
                Some(Value::I64(n)) => *n,
                _ => 0,
            };
            Ok((code, vm))
        }
        Err(trap) if matches!(trap.trap, Trap::TrapCode(TRAP_EXIT)) => {
            let code = vm.host().state().exit_code.unwrap_or(0);
            Ok((code, vm))
        }
        Err(trap) => Err(trap),
    }
}

/// Convenience helper: parse, compile, and run C89 source in memory,
/// returning `(exit_code, stdout)`.
pub fn run_source_captured(
    source: &str,
    input: impl IntoIterator<Item = u8>,
) -> Result<(i64, String), Box<dyn std::error::Error>> {
    let parsed = crate::parser::parse_program(source)?;
    let (compiled, entry) = crate::compiler::compile_program("inline.c", source, &parsed)?;
    let state =
        CHostState::new(io::empty(), Vec::<u8>::new(), &compiled.data_segment).with_input(input);
    let limits = Limits {
        fuel: 5_000_000,
        ..Limits::default()
    };
    let (code, vm) = run_compiled(&compiled, entry, state, limits)?;
    let out = String::from_utf8(vm.host().state().writer.clone())?;
    Ok((code, out))
}

#[cfg(test)]
mod framebuffer_tests {
    use super::*;
    use std::io;

    #[test]
    fn packed_rows_ignore_padding_and_tail_bits() {
        let mut state = CHostState::new(
            io::empty(),
            Vec::<u8>::new(),
            &DataSegment { bytes: vec![] },
        );
        let fb = FramebufferDesc {
            addr: 8,
            width: 9,
            height: 2,
            stride: 3,
            format: PixelFormat::Mono1,
        };
        state.memory[8..14].copy_from_slice(&[0x81, 0x7f, 0xff, 0x40, 0x80, 0]);
        state.set_framebuffer(fb);
        let data = state.blit_framebuffer_rgba().unwrap();
        assert_eq!(data.len(), 18 * 4);
        for (i, pixel) in data.as_chunks::<4>().0.iter().enumerate() {
            let value = if matches!(i, 0 | 7 | 10 | 17) { 0 } else { 255 };
            assert_eq!(*pixel, [value, value, value, 255]);
        }
        state.set_framebuffer(FramebufferDesc { stride: 1, ..fb });
        assert!(state.blit_framebuffer_rgba().is_none());
        state.set_framebuffer(FramebufferDesc {
            addr: state.memory.len() as i64 - 5,
            ..fb
        });
        assert!(state.blit_framebuffer_rgba().is_none());
    }

    #[test]
    fn rgba_rows_skip_padding_and_require_whole_pixels() {
        let mut state = CHostState::new(
            io::empty(),
            Vec::<u8>::new(),
            &DataSegment { bytes: vec![] },
        );
        let fb = FramebufferDesc {
            addr: 8,
            width: 1,
            height: 2,
            stride: 5,
            format: PixelFormat::Rgba32,
        };
        state.memory[8..18].copy_from_slice(&[1, 2, 3, 4, 0, 5, 6, 7, 8, 0]);
        state.set_framebuffer(fb);
        assert_eq!(
            state.blit_framebuffer_rgba().unwrap(),
            [1, 2, 3, 4, 5, 6, 7, 8]
        );
        state.set_framebuffer(FramebufferDesc { stride: 3, ..fb });
        assert!(state.blit_framebuffer_rgba().is_none());
    }
}
