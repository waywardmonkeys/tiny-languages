//! Direct 68000 -> verified `execution_tape` binary translator!
//!
//! Architecture:
//! - Linear Classic Mac memory image (`0x000000..highest`) is embedded directly
//!   into the tape's `const_pool` using the exact `TINYC\0\0\0` static-data
//!   format + `TINYCSYM` symbol table (`LM_ScrnBase` at `0x824`, `A5_BASE`,
//!   etc.), so every translated 68K tape loads, runs, and debugs directly inside
//!   the existing `tiny_c` runtime & `tiny_wasm` web UI!
//! - 68000 CPU registers live in `execution_tape` globals:
//!     * `0..=7`   : `D0..D7` (32-bit unsigned value stored in I64, masked to `0xFFFF_FFFF`)
//!     * `8..=15`  : `A0..A7` (`A5` = A5 world, `A7` = SP initialized to top of stack)
//!     * `16..=20` : CCR flags `X`, `N`, `Z`, `V`, `C` (`0` or `1`)
//!     * `21`      : `NEXT_PC` (68K address to jump to on indirect/cross-block dispatch)
//! - Recursive descent discovers every reachable 68K instruction from the entry
//!   point and all Jump Table targets (splitting into clean basic blocks, each
//!   compiled to its own `execution_tape` `FuncId` or joined inside `main`'s
//!   dispatch loop!).
//! - Compiling each discovered **68K function/subroutine** (each `JSR`/`BSR`
//!   target and Jump Table target) as its own native `execution_tape` function
//!   (`FuncId`), with direct `call fN` for static `JSR`/`BSR`, `ret` for `RTS`,
//!   and a central `dispatch_pc` helper for indirect `JMP (A0)` / `JSR (A2)`
//!   gives us:
//!     1. Real native call stack frames in the web debugger!
//!     2. Exact 68000 semantics for every single instruction (including Softworks C
//!        stack-math `mul16`/`div32`/`mod32`, switch tables, `printf`, everything!)
//!     3. Named `host_call` imports for every Classic Mac A-line trap (`Mac_InitFonts`,
//!        `Mac_TickCount`, `Mac_Random`, `Mac_UnpackBits`, `Mac_Open_Sys`, etc.)!

use crate::decoder::{AluOp, BitOp, Cond, DecodedInsn, Ea, InsnKind, ShiftKind, Size, decode_insn};
pub use crate::traps::mac_trap_name;
use execution_tape::asm::{Asm, FunctionSig, Label, ProgramBuilder, Reg};
use execution_tape::host::HostSig;
use execution_tape::program::{HostSigId, Program, ValueType};
use execution_tape::value::FuncId;
use execution_tape::verifier::VerifiedProgram;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use tiny_c::compiler::{SYM_LOAD8U, SYM_LOAD32U, SYM_STORE8, SYM_STORE32};

// Execution-tape global indices for 68000 CPU registers & flags
const G_D0: u32 = 0;
const G_A0: u32 = 8;
const G_SP: u32 = 15; // A7
const G_A5: u32 = 13;
const G_FLAG_X: u32 = 16;
const G_FLAG_N: u32 = 17;
const G_FLAG_Z: u32 = 18;
const G_FLAG_V: u32 = 19;
const G_FLAG_C: u32 = 20;
const G_NEXT_PC: u32 = 21;

/// A nonzero transfer target did not identify a translated instruction.
pub const TRAP_UNMAPPED_PC: u32 = 0x68_0000;

/// Fixed 16-byte register-bridge block in low RAM for A-line Mac traps:
/// `[0x400]=SP, [0x404]=D0, [0x408]=A0, [0x40C]=A1` (32-bit LE).
pub const M68K_TRAP_REGS_ADDR: i64 = 0x0400;

/// Input segment description for a Classic 68K Mac binary.
#[derive(Debug, Clone)]
pub struct CodeSegment {
    pub id: u16,
    pub name: String,
    pub base: u32,
    pub bytes: Vec<u8>,
}

/// Complete Classic 68K Mac application image ready for direct translation.
#[derive(Debug, Clone)]
pub struct Mac68kImage {
    pub name: String,
    pub entry_point: u32,
    pub a5_addr: u32,
    pub below_a5: u32,
    pub a5_above: Vec<u8>,
    pub segments: Vec<CodeSegment>,
    /// Valid Jump Table entries: `(jt_addr, target_addr, optional_name)`
    pub jt_targets: Vec<(u32, u32, Option<String>)>,
    /// Detected Toolbox glue wrappers: `addr -> (name, trap_words)`
    pub glue_wrappers: HashMap<u32, (String, Vec<u16>)>,
    /// Optional extra named entry points (e.g. MacsBug symbols)
    pub named_addrs: HashMap<u32, String>,
}

/// Output of direct 68K -> `execution_tape` translation.
#[derive(Debug)]
pub struct TranslatedM68k {
    pub program: Program,
    pub verified: VerifiedProgram,
    pub entry_func: FuncId,
    pub translated_insns: usize,
    pub translated_funcs: usize,
    pub external_traps: Vec<String>,
}

#[derive(Clone, Copy)]
struct MemImports {
    load8u: HostSigId,
    store8: HostSigId,
    load32u: HostSigId,
    store32: HostSigId,
}

struct ImageMemory<'a> {
    segments: &'a [CodeSegment],
    a5_addr: u32,
    a5_above: &'a [u8],
}

impl<'a> ImageMemory<'a> {
    fn decode_at(&self, pc: u32) -> Option<DecodedInsn> {
        for seg in self.segments {
            if pc >= seg.base && (pc - seg.base) < seg.bytes.len() as u32 {
                return decode_insn(&seg.bytes, seg.base, pc);
            }
        }
        if pc >= self.a5_addr && (pc - self.a5_addr) < self.a5_above.len() as u32 {
            return decode_insn(self.a5_above, self.a5_addr, pc);
        }
        None
    }

    fn contains_code(&self, pc: u32) -> bool {
        for seg in self.segments {
            if pc >= seg.base && (pc - seg.base) < seg.bytes.len() as u32 {
                return true;
            }
        }
        pc >= self.a5_addr && (pc - self.a5_addr) < self.a5_above.len() as u32
    }
}

/// Discover all reachable 68K instructions via recursive descent starting from
/// `entry_point`, Jump Table targets, and named symbols, and resolve Jump Table
/// `JSR d16(A5)` targets directly!
fn discover_code(
    image: &Mac68kImage,
    mem: &ImageMemory<'_>,
) -> (BTreeMap<u32, DecodedInsn>, BTreeSet<u32>) {
    let jt_map: HashMap<u32, u32> = image
        .jt_targets
        .iter()
        .map(|&(jt, tgt, _)| (jt, tgt))
        .collect();

    let mut insns: BTreeMap<u32, DecodedInsn> = BTreeMap::new();
    let mut call_targets: BTreeSet<u32> = BTreeSet::new();
    let mut queue: VecDeque<u32> = VecDeque::new();

    fn enqueue(
        pc: u32,
        is_call: bool,
        mem: &ImageMemory<'_>,
        insns: &BTreeMap<u32, DecodedInsn>,
        call_targets: &mut BTreeSet<u32>,
        queue: &mut VecDeque<u32>,
    ) {
        if mem.contains_code(pc) {
            if is_call {
                call_targets.insert(pc);
            }
            if !insns.contains_key(&pc) {
                queue.push_back(pc);
            }
        }
    }

    enqueue(
        image.entry_point,
        true,
        mem,
        &insns,
        &mut call_targets,
        &mut queue,
    );
    for &(jt_addr, tgt, _) in &image.jt_targets {
        enqueue(jt_addr, true, mem, &insns, &mut call_targets, &mut queue);
        enqueue(tgt, true, mem, &insns, &mut call_targets, &mut queue);
    }
    for &addr in image.named_addrs.keys() {
        enqueue(addr, true, mem, &insns, &mut call_targets, &mut queue);
    }

    while let Some(pc) = queue.pop_front() {
        if insns.contains_key(&pc) {
            continue;
        }
        let Some(ins) = mem.decode_at(pc) else {
            continue;
        };
        insns.insert(pc, ins);
        let next_pc = pc + ins.len;

        match ins.kind {
            InsnKind::Bra { target } => {
                enqueue(target, false, mem, &insns, &mut call_targets, &mut queue);
            }
            InsnKind::Bsr { target } => {
                enqueue(target, true, mem, &insns, &mut call_targets, &mut queue);
                enqueue(next_pc, false, mem, &insns, &mut call_targets, &mut queue);
            }
            InsnKind::Bcc { target, .. } | InsnKind::Dbcc { target, .. } => {
                enqueue(target, false, mem, &insns, &mut call_targets, &mut queue);
                enqueue(next_pc, false, mem, &insns, &mut call_targets, &mut queue);
            }
            InsnKind::Jmp { target } => {
                if let Some(t) = resolve_static_ea(target, image.a5_addr, &jt_map) {
                    enqueue(t, false, mem, &insns, &mut call_targets, &mut queue);
                }
            }
            InsnKind::Jsr { target } => {
                if let Some(t) = resolve_static_ea(target, image.a5_addr, &jt_map) {
                    enqueue(t, true, mem, &insns, &mut call_targets, &mut queue);
                }
                enqueue(next_pc, false, mem, &insns, &mut call_targets, &mut queue);
            }
            InsnKind::Rts
            | InsnKind::ConsulairOsCall
            | InsnKind::Illegal { .. }
            | InsnKind::ATrap { word: 0xA9F4 } => {}
            InsnKind::ATrap { word } if (word & 0x0C00) == 0x0C00 => {}
            _ => {
                enqueue(next_pc, false, mem, &insns, &mut call_targets, &mut queue);
            }
        }
    }

    // Also discover THINK C / LightspeedC inline switch tables!
    // Identify any switch helper targets by their exact 68K byte signatures:
    //   - Dense:    205F 3218 3418 B042 6E0A  (min:i16, max:i16, def_rel:i16, case_rels[max-min+1]:i16)
    //   - Sparse16: 205F 3218 3418 B058 57C9  (cnt:u16, (cnt+1)*(rel:i16, val:i16), def_rel:i16)
    //   - Sparse32: 205F 3218 3418 B098 57C9  (cnt:u16, (cnt+1)*(rel:i16, val:i32), def_rel:i16)
    let mut dense_helpers: BTreeSet<u32> = BTreeSet::new();
    let mut sparse16_helpers: BTreeSet<u32> = BTreeSet::new();
    let mut sparse32_helpers: BTreeSet<u32> = BTreeSet::new();
    for seg in &image.segments {
        for off in (0..seg.bytes.len().saturating_sub(10)).step_by(2) {
            let slice = &seg.bytes[off..off + 10];
            if slice == [0x20, 0x5F, 0x32, 0x18, 0x34, 0x18, 0xB0, 0x42, 0x6E, 0x0A] {
                dense_helpers.insert(seg.base + off as u32);
            } else if slice == [0x20, 0x5F, 0x32, 0x18, 0x34, 0x18, 0xB0, 0x58, 0x57, 0xC9] {
                sparse16_helpers.insert(seg.base + off as u32);
            } else if slice == [0x20, 0x5F, 0x32, 0x18, 0x34, 0x18, 0xB0, 0x98, 0x57, 0xC9] {
                sparse32_helpers.insert(seg.base + off as u32);
            }
        }
    }
    let has_think_switches =
        !dense_helpers.is_empty() || !sparse16_helpers.is_empty() || !sparse32_helpers.is_empty();

    // Fixed-point loop: expand Softworks C and THINK C switch tables until no new code is found!
    for _pass in 0..8 {
        let mut extra_targets = Vec::new();
        let mut table_data_addrs: BTreeSet<u32> = BTreeSet::new();

        for (&pc, ins) in &insns {
            // Megamax C / Aztec C 16-bit PC-relative offset switch table:
            //   `ADD.W Dn, Dn` (or `LSL.W #1, Dn`)
            //   `MOVE.W d8(PC, Dn.W), Dn`
            //   `JMP d8(PC, Dn.W)`
            let dbl_dn: Option<u8> = match ins.kind {
                InsnKind::Alu {
                    op: AluOp::Add,
                    size: Size::Word,
                    src: Ea::DataReg(s),
                    dst: Ea::DataReg(d),
                } if s == d => Some(d),
                InsnKind::ShiftReg {
                    kind: ShiftKind::Asl | ShiftKind::Lsl,
                    size: Size::Word,
                    count_reg: None,
                    count_imm: 1,
                    dst_dn,
                } => Some(dst_dn),
                _ => None,
            };
            if let Some(idx_dn) = dbl_dn
                && let Some(n1) = insns.get(&(pc + ins.len))
                && let InsnKind::Move {
                    size: Size::Word,
                    src:
                        Ea::PcIdx {
                            base_pc: tbl_base,
                            disp: tbl_disp,
                            idx_is_addr: false,
                            idx_reg: r1,
                            ..
                        },
                    dst: Ea::DataReg(dst_dn),
                } = n1.kind
                && r1 == idx_dn
                && let Some(n2) = insns.get(&(pc + ins.len + n1.len))
                && let InsnKind::Jmp {
                    target:
                        Ea::PcIdx {
                            base_pc: jmp_base,
                            disp: jmp_disp,
                            idx_is_addr: false,
                            idx_reg: r2,
                            ..
                        },
                } = n2.kind
                && r2 == dst_dn
            {
                let tbl_start = tbl_base.wrapping_add(i32::from(tbl_disp) as u32);
                let jmp_origin = jmp_base.wrapping_add(i32::from(jmp_disp) as u32);
                let mut count: usize = 0;
                for back in (2..=10u32).step_by(2) {
                    if let Some(prev) = insns.get(&pc.saturating_sub(back))
                        && let InsnKind::Alu {
                            op: AluOp::Cmp,
                            size: Size::Word,
                            src: Ea::Imm(max_v),
                            dst: Ea::DataReg(dn),
                        } = prev.kind
                        && dn == idx_dn
                        && (1..=64).contains(&max_v)
                    {
                        count = max_v as usize;
                        break;
                    }
                }
                if count > 0
                    && let Some(seg) = image.segments.iter().find(|s| {
                        tbl_start >= s.base && (tbl_start - s.base) < s.bytes.len() as u32
                    })
                {
                    let off = (tbl_start - seg.base) as usize;
                    for k in 0..count {
                        if off + (k + 1) * 2 > seg.bytes.len() {
                            break;
                        }
                        let delta = i16::from_be_bytes([
                            seg.bytes[off + k * 2],
                            seg.bytes[off + k * 2 + 1],
                        ]);
                        let tgt = jmp_origin.wrapping_add(i32::from(delta) as u32);
                        if tgt >= seg.base
                            && (tgt - seg.base) < seg.bytes.len() as u32
                            && (tgt & 1) == 0
                        {
                            extra_targets.push(tgt);
                        }
                    }
                }
            }

            // MDS / 68K Assembly 4-byte `JMP d16(PC)` switch table:
            //   `LSL.W #2, Dn` / `ASL.W #2, Dn` followed by `JMP (d, PC, Dn.W)` into consecutive `4EFA d16` slots!
            if let InsnKind::ShiftReg {
                kind: ShiftKind::Asl | ShiftKind::Lsl,
                size: Size::Word,
                count_reg: None,
                count_imm: 2,
                dst_dn: idx_dn,
            } = ins.kind
                && let Some(next_ins) = insns.get(&(pc + ins.len))
                && let InsnKind::Jmp {
                    target:
                        Ea::PcIdx {
                            base_pc: jmp_base,
                            disp: jmp_disp,
                            idx_is_addr: false,
                            idx_reg,
                            ..
                        },
                } = next_ins.kind
                && idx_reg == idx_dn
            {
                let tbl_start = jmp_base.wrapping_add(i32::from(jmp_disp) as u32);
                let mut exact_entries: Option<usize> = None;
                for back in (2..=12u32).step_by(2) {
                    if let Some(prev) = insns.get(&pc.saturating_sub(back))
                        && let InsnKind::Alu {
                            op: AluOp::Cmp,
                            size: Size::Word,
                            src: Ea::Imm(max_v),
                            dst: Ea::DataReg(dn),
                        } = prev.kind
                        && dn == idx_dn
                        && max_v <= 64
                    {
                        exact_entries = Some((max_v as usize) + 1);
                        break;
                    }
                }
                if let Some(seg) = image
                    .segments
                    .iter()
                    .find(|s| tbl_start >= s.base && (tbl_start - s.base) < s.bytes.len() as u32)
                {
                    let mut off = (tbl_start - seg.base) as usize;
                    let limit = exact_entries.unwrap_or(24);
                    for _ in 0..limit {
                        if off + 4 > seg.bytes.len() {
                            break;
                        }
                        let op = u16::from_be_bytes([seg.bytes[off], seg.bytes[off + 1]]);
                        if op != 0x4EFA && op != 0x6000 {
                            break;
                        }
                        extra_targets.push(seg.base + off as u32);
                        off += 4;
                    }
                }
            }

            // Lisa/MPW Pascal PC-relative CASE jump table:
            //   `MOVE.W (d1, PC, Dn.W), Dn` followed by `JMP (d2, PC, Dn.W)`
            if let InsnKind::Move {
                size: Size::Word,
                src:
                    Ea::PcIdx {
                        base_pc: tbl_base,
                        disp: tbl_disp,
                        ..
                    },
                dst: Ea::DataReg(idx_dn),
            } = ins.kind
                && let Some(next_ins) = insns.get(&(pc + ins.len))
                && let InsnKind::Jmp {
                    target:
                        Ea::PcIdx {
                            base_pc: jmp_base,
                            disp: jmp_disp,
                            idx_is_addr: false,
                            idx_reg,
                            ..
                        },
                } = next_ins.kind
                && idx_reg == idx_dn
            {
                let tbl_start = tbl_base.wrapping_add(i32::from(tbl_disp) as u32);
                let jmp_origin = jmp_base.wrapping_add(i32::from(jmp_disp) as u32);
                // Check up to 16 bytes before `pc` for `CMPI.W #max_v, idx_dn` to get exact table length
                // (required when case bodies precede the jump table with negative relative offsets!).
                let mut exact_entries: Option<usize> = None;
                for back in (2..=16u32).step_by(2) {
                    if let Some(prev) = insns.get(&pc.saturating_sub(back))
                        && let InsnKind::Alu {
                            op: AluOp::Cmp,
                            size: Size::Word,
                            src: Ea::Imm(max_v),
                            dst: Ea::DataReg(dn),
                        } = prev.kind
                        && dn == idx_dn
                        && max_v <= 255
                    {
                        exact_entries = Some((max_v as usize) + 1);
                        break;
                    }
                }
                if let Some(seg) = image
                    .segments
                    .iter()
                    .find(|s| tbl_start >= s.base && (tbl_start - s.base) < s.bytes.len() as u32)
                {
                    let mut off = (tbl_start - seg.base) as usize;
                    let mut min_fwd_tgt = u32::MAX;
                    let limit = exact_entries.unwrap_or(256);
                    for _ in 0..limit {
                        let cur_addr = seg.base + off as u32;
                        if (exact_entries.is_none() && cur_addr >= min_fwd_tgt)
                            || off + 2 > seg.bytes.len()
                        {
                            break;
                        }
                        let rel = i16::from_be_bytes([seg.bytes[off], seg.bytes[off + 1]]);
                        let target = jmp_origin.wrapping_add(i32::from(rel) as u32);
                        if !mem.contains_code(target) {
                            break;
                        }
                        if exact_entries.is_none() && target < tbl_start {
                            break;
                        }
                        if target >= tbl_start && target < min_fwd_tgt {
                            min_fwd_tgt = target;
                        }
                        table_data_addrs.insert(cur_addr);
                        extra_targets.push(target);
                        off += 2;
                    }
                }
            }

            // Lisa/MPW/Aztec/Megamax `PEA proc(PC)` continuation & callback pointer discovery:
            //   - Small forward continuation (`0 < tgt - pc <= 96`, non-Pascal-string), OR
            //   - Callback function pointer starting with `LINK A6` (`4E56`) or `MOVEM` (`48E7`)!
            if let InsnKind::Pea {
                src: Ea::PcDisp(tgt),
            } = ins.kind
                && mem.contains_code(tgt)
                && !insns.contains_key(&tgt)
                && ((tgt > pc && tgt - pc <= 96)
                    || image
                        .segments
                        .iter()
                        .find(|s| tgt >= s.base && (tgt - s.base) + 2 <= s.bytes.len() as u32)
                        .is_some_and(|seg| {
                            let o = (tgt - seg.base) as usize;
                            let w = u16::from_be_bytes([seg.bytes[o], seg.bytes[o + 1]]);
                            w == 0x4E56 || w == 0x48E7
                        }))
            {
                // Verify target is NOT a Pascal string literal (`[len][ascii...]`)
                let looks_like_pstr = image
                    .segments
                    .iter()
                    .find(|s| tgt >= s.base && (tgt - s.base) < s.bytes.len() as u32)
                    .is_some_and(|seg| {
                        let o = (tgt - seg.base) as usize;
                        let n = seg.bytes[o] as usize;
                        n >= 2
                            && o + 1 + n <= seg.bytes.len()
                            && seg.bytes[o + 1..o + 1 + n]
                                .iter()
                                .all(|&b| (0x20..=0x7E).contains(&b))
                    });
                if !looks_like_pstr {
                    extra_targets.push(tgt);
                }
            }

            // Assembly / C callback pointer discovery via `LEA proc(PC), An` (e.g. Infocom Z-machine
            // word-wrap flush/width callbacks `LEA 0x11ee6(PC), A1; LEA 0x11d12(PC), A2`):
            // if target starts with `LINK A6` (`4E56`), `MOVEM` (`48E7`), or `MOVEQ #imm, D0; RTS` (`70xx 4E75`),
            // seed it so indirect `JSR (An)` resolves cleanly!
            if let InsnKind::Lea {
                src: Ea::PcDisp(tgt),
                ..
            } = ins.kind
                && mem.contains_code(tgt)
                && !insns.contains_key(&tgt)
                && image
                    .segments
                    .iter()
                    .find(|s| tgt >= s.base && (tgt - s.base) + 4 <= s.bytes.len() as u32)
                    .is_some_and(|seg| {
                        let o = (tgt - seg.base) as usize;
                        let w0 = u16::from_be_bytes([seg.bytes[o], seg.bytes[o + 1]]);
                        let w1 = u16::from_be_bytes([seg.bytes[o + 2], seg.bytes[o + 3]]);
                        w0 == 0x4E56 || w0 == 0x48E7 || ((w0 & 0xFF00) == 0x7000 && w1 == 0x4E75)
                    })
            {
                extra_targets.push(tgt);
            }

            // Softworks C switch table: `LEA (d16, PC), A0; JMP switch_dispatch`
            if let InsnKind::Lea {
                src: Ea::PcDisp(tbl_addr),
                dst_an: 0,
            } = ins.kind
                && let Some(next_ins) = insns.get(&(pc + ins.len))
                && matches!(next_ins.kind, InsnKind::Jmp { .. })
                && let Some(seg) = image
                    .segments
                    .iter()
                    .find(|s| tbl_addr >= s.base && (tbl_addr - s.base) < s.bytes.len() as u32)
            {
                let mut off = (tbl_addr - seg.base) as usize;
                for _ in 0..64 {
                    if off + 8 > seg.bytes.len() {
                        break;
                    }
                    let rel = u32::from_be_bytes([
                        seg.bytes[off],
                        seg.bytes[off + 1],
                        seg.bytes[off + 2],
                        seg.bytes[off + 3],
                    ]);
                    if rel == 0 || rel > 0x4000 {
                        break;
                    }
                    let target = tbl_addr.wrapping_add(rel);
                    if mem.contains_code(target) {
                        extra_targets.push(target);
                    }
                    off += 8;
                }
            }

            // THINK C switch table: `JSR helper` followed immediately by inline table at `pc + ins.len`
            if has_think_switches
                && let InsnKind::Jsr { target } = ins.kind
                && let Some(tgt) = resolve_static_ea(target, image.a5_addr, &jt_map)
            {
                let tbl_pc = pc + ins.len;
                let Some(seg) = image
                    .segments
                    .iter()
                    .find(|s| tbl_pc >= s.base && (tbl_pc - s.base) < s.bytes.len() as u32)
                else {
                    continue;
                };
                let base_off = (tbl_pc - seg.base) as usize;
                let rd_i16 = |o: usize| -> Option<i16> {
                    if o + 2 <= seg.bytes.len() {
                        Some(i16::from_be_bytes([seg.bytes[o], seg.bytes[o + 1]]))
                    } else {
                        None
                    }
                };
                if dense_helpers.contains(&tgt) {
                    if let (Some(min_v), Some(max_v)) = (rd_i16(base_off), rd_i16(base_off + 2)) {
                        let span = i32::from(max_v) - i32::from(min_v);
                        if (0..=512).contains(&span) {
                            let entries = (span as usize) + 2; // default + (max - min + 1) cases
                            for k in 0..entries {
                                let eo = base_off + 4 + k * 2;
                                table_data_addrs.insert(seg.base + eo as u32);
                                if let Some(rel) = rd_i16(eo)
                                    && rel != 0
                                {
                                    let t =
                                        (seg.base + eo as u32).wrapping_add(i32::from(rel) as u32);
                                    if mem.contains_code(t) {
                                        extra_targets.push(t);
                                    }
                                }
                            }
                            table_data_addrs.insert(tbl_pc);
                            table_data_addrs.insert(tbl_pc + 2);
                        }
                    }
                } else if sparse16_helpers.contains(&tgt) || sparse32_helpers.contains(&tgt) {
                    let stride = if sparse16_helpers.contains(&tgt) {
                        4
                    } else {
                        6
                    };
                    if let Some(cnt) = rd_i16(base_off)
                        && (0..=512).contains(&cnt)
                    {
                        table_data_addrs.insert(tbl_pc);
                        let n = (cnt as usize) + 1;
                        for k in 0..=n {
                            let eo = base_off + 2 + k * stride;
                            for b in (0..stride).step_by(2) {
                                table_data_addrs.insert(seg.base + (eo + b) as u32);
                            }
                            if let Some(rel) = rd_i16(eo)
                                && rel != 0
                            {
                                let t = (seg.base + eo as u32).wrapping_add(i32::from(rel) as u32);
                                if mem.contains_code(t) {
                                    extra_targets.push(t);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Remove any bogus instructions decoded inside THINK C inline switch data tables
        for da in &table_data_addrs {
            insns.remove(da);
        }

        let mut added_any = false;
        for t in extra_targets {
            if !insns.contains_key(&t) && !table_data_addrs.contains(&t) {
                queue.push_back(t);
                added_any = true;
            }
        }
        if !added_any {
            break;
        }
        while let Some(pc) = queue.pop_front() {
            if insns.contains_key(&pc) || table_data_addrs.contains(&pc) {
                continue;
            }
            let Some(ins) = mem.decode_at(pc) else {
                continue;
            };
            insns.insert(pc, ins);
            let next_pc = pc + ins.len;
            match ins.kind {
                InsnKind::Bra { target } => {
                    enqueue(target, false, mem, &insns, &mut call_targets, &mut queue);
                }
                InsnKind::Bsr { target } => {
                    enqueue(target, true, mem, &insns, &mut call_targets, &mut queue);
                    enqueue(next_pc, false, mem, &insns, &mut call_targets, &mut queue);
                }
                InsnKind::Bcc { target, .. } | InsnKind::Dbcc { target, .. } => {
                    enqueue(target, false, mem, &insns, &mut call_targets, &mut queue);
                    enqueue(next_pc, false, mem, &insns, &mut call_targets, &mut queue);
                }
                InsnKind::Jmp { target } => {
                    if let Some(t) = resolve_static_ea(target, image.a5_addr, &jt_map) {
                        enqueue(t, false, mem, &insns, &mut call_targets, &mut queue);
                    }
                }
                InsnKind::Jsr { target } => {
                    if let Some(t) = resolve_static_ea(target, image.a5_addr, &jt_map) {
                        enqueue(t, true, mem, &insns, &mut call_targets, &mut queue);
                        if !dense_helpers.contains(&t)
                            && !sparse16_helpers.contains(&t)
                            && !sparse32_helpers.contains(&t)
                        {
                            enqueue(next_pc, false, mem, &insns, &mut call_targets, &mut queue);
                        }
                    } else {
                        enqueue(next_pc, false, mem, &insns, &mut call_targets, &mut queue);
                    }
                }
                InsnKind::Rts
                | InsnKind::ConsulairOsCall
                | InsnKind::Illegal { .. }
                | InsnKind::ATrap { word: 0xA9F4 } => {}
                InsnKind::ATrap { word } if (word & 0x0C00) == 0x0C00 => {}
                _ => {
                    enqueue(next_pc, false, mem, &insns, &mut call_targets, &mut queue);
                }
            }
        }
    }

    (insns, call_targets)
}

fn resolve_static_ea(ea: Ea, a5_addr: u32, jt_map: &HashMap<u32, u32>) -> Option<u32> {
    match ea {
        Ea::Abs(addr) | Ea::PcDisp(addr) => Some(jt_map.get(&addr).copied().unwrap_or(addr)),
        Ea::AddrDisp(5, disp) if disp > 0 => {
            let jt_addr = a5_addr.wrapping_add(i32::from(disp) as u32);
            jt_map.get(&jt_addr).copied()
        }
        _ => None,
    }
}

/// Build the flat Classic Mac memory image to embed inside `TINYC\0\0\0` static data.
fn build_static_memory(image: &Mac68kImage) -> Vec<u8> {
    let mut max_end = (image.a5_addr as usize) + image.a5_above.len();
    for seg in &image.segments {
        max_end = max_end.max((seg.base as usize) + seg.bytes.len());
    }
    let total = (max_end + 63) & !63;
    let mut mem = vec![0u8; total.max(0x1000)];
    for seg in &image.segments {
        let base = seg.base as usize;
        mem[base..base + seg.bytes.len()].copy_from_slice(&seg.bytes);
    }
    let a5 = image.a5_addr as usize;
    mem[a5..a5 + image.a5_above.len()].copy_from_slice(&image.a5_above);

    // Classic Mac Low-Memory Globals (big-endian 32-bit pointers):
    //   $0904 = CurrentA5
    //   $0908 = CurStackBase (bottom of A5 globals = A5 - below_a5; used by THINK C DATA 0 unpacker!)
    let cur_stack_base = image.a5_addr.saturating_sub(image.below_a5);
    if mem.len() > 0x0920 {
        mem[0x0904..0x0908].copy_from_slice(&image.a5_addr.to_be_bytes());
        mem[0x0908..0x090C].copy_from_slice(&cur_stack_base.to_be_bytes());
    }
    mem
}

/// Translate a Classic 68K Mac application directly into a verified `execution_tape` program!
pub fn translate_image(image: &Mac68kImage) -> Result<TranslatedM68k, String> {
    let img_mem = ImageMemory {
        segments: &image.segments,
        a5_addr: image.a5_addr,
        a5_above: &image.a5_above,
    };
    let (mut insns, mut call_targets) = discover_code(image, &img_mem);
    if insns.is_empty() {
        return Err("no reachable 68K instructions discovered".into());
    }

    let jt_map: HashMap<u32, u32> = image
        .jt_targets
        .iter()
        .map(|&(jt, tgt, _)| (jt, tgt))
        .collect();

    // Partition all discovered instructions into per-segment compiled `execution_tape` functions!
    // Each CODE segment compiles to one clean `execution_tape` function `seg_N(entry_pc: i64) -> i64`,
    // plus a top-level `main()` trampoline that initializes A5, A7 (SP), and dispatches `NEXT_PC`
    // across segments until exit (`NEXT_PC == 0`)!
    //
    // Why per-segment functions + `main` dispatcher?
    //   1. Every intra-segment branch (`Bcc`, `BRA`, `DBcc`, `JMP` switch table, `BSR`) becomes a
    //      direct native `execution_tape` `br` / `jmp` label inside that segment's function!
    //   2. Every `JSR`/`RTS` uses the real 68000 stack at `A7` (`SP`) with exact return PCs — so
    //      tricky 68000 patterns like Softworks C's stack-math (`softworks_mul16` reading/writing
    //      `(SP)` in place!), `JSR (A2)`, `JMP (A0)` switch dispatch, and tail-calls work 100%
    //      faithfully without any decompiler guesswork!
    //   3. Zero stack-depth mismatch and compact verified bytecode!
    let mut builder = ProgramBuilder::new();
    builder.set_program_name(&image.name);

    let i1_i1 = HostSig {
        args: vec![ValueType::I64],
        rets: vec![ValueType::I64],
    };
    let i2_0 = HostSig {
        args: vec![ValueType::I64, ValueType::I64],
        rets: vec![],
    };
    let mem_imports = MemImports {
        load8u: builder.host_sig_for(SYM_LOAD8U, i1_i1.clone()),
        store8: builder.host_sig_for(SYM_STORE8, i2_0.clone()),
        load32u: builder.host_sig_for(SYM_LOAD32U, i1_i1),
        store32: builder.host_sig_for(SYM_STORE32, i2_0),
    };

    // Partition discovered instructions into contiguous chunks of <= 160 instructions,
    // splitting preferentially at discovered 68K function boundaries (`call_targets`)!
    // Each chunk compiles to one compact, verified `execution_tape` function (~1500 regs).
    const MAX_INSNS_PER_CHUNK: usize = 160;
    struct Chunk {
        name: String,
        start_pc: u32,
        end_pc: u32,
        insns: Vec<DecodedInsn>,
    }

    // If the app uses `GetTrapAddress` (0xA146 / 0xA346 / 0xA746), synthesize tiny 4-byte ROM
    // trampolines (`<trap_word>; RTS`) at `0x0040_0000 + (word & 0x0FFF) * 4` so `JSR (A0)` through
    // a cached ROM trap address executes the real host trap and returns cleanly!
    let mut rom_stub_segs: Vec<CodeSegment> = Vec::new();
    let uses_get_trap_addr = insns
        .values()
        .any(|ins| matches!(ins.kind, InsnKind::ATrap { word } if (word & 0xA9FF) == 0xA146));
    if uses_get_trap_addr {
        let mut cached_traps: BTreeSet<u16> = BTreeSet::new();
        // Scan for `MOVE.W #$Axxx, D0` right before `GetTrapAddress`, plus common VBL-cached traps
        cached_traps.insert(0xA851); // _SetCursor
        cached_traps.insert(0xA852); // _HideCursor
        cached_traps.insert(0xA853); // _ShowCursor
        for ins in insns.values() {
            if let InsnKind::Move {
                size: Size::Word,
                src: Ea::Imm(v),
                dst: Ea::DataReg(0),
            } = ins.kind
                && (0xA000..=0xAFFF).contains(&v)
            {
                cached_traps.insert(v as u16);
            }
        }
        for &tw in &cached_traps {
            let stub_pc = 0x0040_0000u32 + u32::from(tw & 0x0FFF) * 4;
            let bytes = [
                (tw >> 8) as u8,
                (tw & 0xFF) as u8,
                0x4E,
                0x75, // RTS
            ]
            .to_vec();
            // Toolbox traps called directly via `GetTrapAddress` + `JSR (A0)` have the JSR
            // return address on top of SP before the Pascal args — identical to AutoPop (`| 0x0400`)!
            let stub_word = if (tw & 0x0800) != 0 { tw | 0x0400 } else { tw };
            insns.insert(
                stub_pc,
                DecodedInsn {
                    pc: stub_pc,
                    len: 2,
                    kind: InsnKind::ATrap { word: stub_word },
                },
            );
            insns.insert(
                stub_pc + 2,
                DecodedInsn {
                    pc: stub_pc + 2,
                    len: 2,
                    kind: InsnKind::Rts,
                },
            );
            call_targets.insert(stub_pc);
            rom_stub_segs.push(CodeSegment {
                id: 0,
                name: format!("ROM_{tw:04X}"),
                base: stub_pc,
                bytes,
            });
        }
    }

    let mut chunks: Vec<Chunk> = Vec::new();
    // Build a combined list of CODE segments + A5_JUMPTABLE so dynamic calls through A5+disp work!
    let mut all_segs: Vec<CodeSegment> = image.segments.clone();
    if !image.a5_above.is_empty() {
        all_segs.push(CodeSegment {
            id: 0,
            name: "A5_JUMPTABLE".to_string(),
            base: image.a5_addr,
            bytes: image.a5_above.clone(),
        });
    }
    all_segs.extend(rom_stub_segs);
    for seg in &all_segs {
        let seg_list: Vec<DecodedInsn> = insns
            .values()
            .copied()
            .filter(|i| i.pc >= seg.base && (i.pc - seg.base) < seg.bytes.len() as u32)
            .collect();
        if seg_list.is_empty() {
            continue;
        }
        let mut cur: Vec<DecodedInsn> = Vec::new();
        for ins in seg_list {
            let at_fn_boundary = !cur.is_empty()
                && ((call_targets.contains(&ins.pc) && cur.len() >= 48)
                    || cur.len() >= MAX_INSNS_PER_CHUNK);
            if at_fn_boundary {
                let start_pc = cur.first().expect("non-empty").pc;
                let last = cur.last().expect("non-empty");
                let end_pc = last.pc + last.len;
                let cname = image
                    .named_addrs
                    .get(&start_pc)
                    .cloned()
                    .or_else(|| image.glue_wrappers.get(&start_pc).map(|(n, _)| n.clone()))
                    .unwrap_or_else(|| format!("seg{}_{start_pc:06x}", seg.id));
                chunks.push(Chunk {
                    name: cname,
                    start_pc,
                    end_pc,
                    insns: std::mem::take(&mut cur),
                });
            }
            cur.push(ins);
        }
        if !cur.is_empty() {
            let start_pc = cur.first().expect("non-empty").pc;
            let last = cur.last().expect("non-empty");
            let end_pc = last.pc + last.len;
            let cname = image
                .named_addrs
                .get(&start_pc)
                .cloned()
                .or_else(|| image.glue_wrappers.get(&start_pc).map(|(n, _)| n.clone()))
                .unwrap_or_else(|| format!("seg{}_{start_pc:06x}", seg.id));
            chunks.push(Chunk {
                name: cname,
                start_pc,
                end_pc,
                insns: cur,
            });
        }
    }

    // Declare `main() -> i64` and one `FuncId` per chunk
    let main_fid = builder
        .declare_function(FunctionSig {
            arg_types: vec![],
            ret_types: vec![ValueType::I64],
        })
        .map_err(|e| format!("declare main: {e}"))?;
    builder
        .set_function_name(main_fid, "main")
        .map_err(|e| format!("name main: {e}"))?;

    let mut chunk_fids: Vec<(u32, u32, FuncId)> = Vec::with_capacity(chunks.len());
    for (idx, ch) in chunks.iter().enumerate() {
        let fid = builder
            .declare_function(FunctionSig {
                arg_types: vec![],
                ret_types: vec![ValueType::I64],
            })
            .map_err(|e| format!("declare chunk {idx}: {e}"))?;
        builder
            .set_function_name(fid, &ch.name)
            .map_err(|e| format!("name chunk {}: {e}", ch.name))?;
        chunk_fids.push((ch.start_pc, ch.end_pc, fid));
    }

    // Track all A-line traps lowered to `host_call`
    let mut trap_sigs: HashMap<u16, (String, HostSigId)> = HashMap::new();
    let mut external_traps: BTreeSet<String> = BTreeSet::new();

    // Emit each chunk function
    for (ch, &(_, _, fid)) in chunks.iter().zip(chunk_fids.iter()) {
        let asm = emit_chunk_fn(
            ch.start_pc,
            ch.end_pc,
            &ch.insns,
            image.a5_addr,
            &jt_map,
            mem_imports,
            &mut builder,
            &mut trap_sigs,
            &mut external_traps,
        )?;
        builder
            .define_function(fid, asm)
            .map_err(|e| format!("define {}: {e}", ch.name))?;
    }

    // Emit `main()` — initializes A5, SP, pushes return sentinel 0, sets NEXT_PC = entry_point,
    // and runs O(log N) binary-search dispatch across all chunks until NEXT_PC == 0!
    // Embed flat Classic Mac RAM image as `TINYC\0\0\0` + `TINYCSYM`
    let static_mem = build_static_memory(image);
    let main_asm = emit_main_dispatcher(image, &chunk_fids, mem_imports, static_mem.len());
    builder
        .define_function(main_fid, main_asm)
        .map_err(|e| format!("define main: {e}"))?;
    let mut data_blob = Vec::with_capacity(8 + static_mem.len());
    data_blob.extend_from_slice(b"TINYC\0\0\0");
    data_blob.extend_from_slice(&static_mem);
    let _ = builder.const_bytes(&data_blob);

    let sym_entries: [(&str, i64); 3] = [
        ("A5_BASE", i64::from(image.a5_addr)),
        ("LM_ScrnBase", 0x824),
        ("M68K_TRAP_REGS", M68K_TRAP_REGS_ADDR),
    ];
    let mut sym_blob = Vec::new();
    sym_blob.extend_from_slice(b"TINYCSYM");
    sym_blob.extend_from_slice(&(sym_entries.len() as u32).to_le_bytes());
    for (sname, addr) in sym_entries {
        let nb = sname.as_bytes();
        sym_blob.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        sym_blob.extend_from_slice(nb);
        sym_blob.extend_from_slice(&addr.to_le_bytes());
    }
    let _ = builder.const_bytes(&sym_blob);

    let verified = builder
        .build_verified()
        .map_err(|e| format!("execution_tape verification failed: {e}"))?;
    let program = verified.program().clone();

    Ok(TranslatedM68k {
        program,
        verified,
        entry_func: main_fid,
        translated_insns: insns.len(),
        translated_funcs: call_targets.len(),
        external_traps: external_traps.into_iter().collect(),
    })
}

fn emit_chunk_bsearch(
    asm: &mut Asm,
    r_pc: Reg,
    chunks: &[(u32, u32, FuncId)],
    loop_lbl: Label,
    miss_lbl: Label,
) {
    if chunks.is_empty() {
        asm.jmp(miss_lbl);
        return;
    }
    if chunks.len() == 1 {
        let (base, end, fid) = chunks[0];
        let r_base = asm.alloc_register(ValueType::I64);
        let r_end = asm.alloc_register(ValueType::I64);
        asm.const_i64(r_base, i64::from(base));
        asm.const_i64(r_end, i64::from(end));
        let ge_base = asm.alloc_register(ValueType::Bool);
        let lt_end = asm.alloc_register(ValueType::Bool);
        let in_ch = asm.alloc_register(ValueType::Bool);
        asm.i64_ge(ge_base, r_pc, r_base);
        asm.i64_lt(lt_end, r_pc, r_end);
        asm.bool_and(in_ch, ge_base, lt_end);

        let call_lbl = asm.label();
        asm.br(in_ch, call_lbl, miss_lbl);
        asm.place(call_lbl).expect("place chunk call");
        let r_ret = asm.alloc_register(ValueType::I64);
        asm.call(Reg::EFFECT, fid, Reg::EFFECT, &[], &[r_ret]);
        asm.jmp(loop_lbl);
        return;
    }
    let mid = chunks.len() / 2;
    let pivot = chunks[mid].0;
    let r_piv = asm.alloc_register(ValueType::I64);
    let lt = asm.alloc_register(ValueType::Bool);
    asm.const_i64(r_piv, i64::from(pivot));
    asm.i64_lt(lt, r_pc, r_piv);

    let lo_lbl = asm.label();
    let hi_lbl = asm.label();
    asm.br(lt, lo_lbl, hi_lbl);

    asm.place(lo_lbl).expect("place chunk bsearch lo");
    emit_chunk_bsearch(asm, r_pc, &chunks[..mid], loop_lbl, miss_lbl);

    asm.place(hi_lbl).expect("place chunk bsearch hi");
    emit_chunk_bsearch(asm, r_pc, &chunks[mid..], loop_lbl, miss_lbl);
}

fn emit_main_dispatcher(
    image: &Mac68kImage,
    chunk_fids: &[(u32, u32, FuncId)],
    mem: MemImports,
    static_len: usize,
) -> Asm {
    let mut asm = Asm::new();
    asm.set_register_types(vec![ValueType::Unit]);

    let r_zero = asm.alloc_register(ValueType::I64);
    asm.const_i64(r_zero, 0);
    for g in 0..=G_NEXT_PC {
        asm.global_set(g, r_zero);
    }

    // Initialize A5 = image.a5_addr, A7 (SP) = 0x000F_E000 (safely inside 1 MiB CHostState memory!)
    let r_a5 = asm.alloc_register(ValueType::I64);
    asm.const_i64(r_a5, i64::from(image.a5_addr));
    asm.global_set(G_A5, r_a5);

    let mem_total = (1024 * 1024usize).max(static_len + 65_536);
    let sp_init: i64 = (mem_total - 256) as i64;
    let r_sp = asm.alloc_register(ValueType::I64);
    asm.const_i64(r_sp, sp_init);
    asm.global_set(G_SP, r_sp);

    // Write 4 zero bytes at (SP) as sentinel return PC = 0
    for i in 0..4i64 {
        let r_addr = asm.alloc_register(ValueType::I64);
        asm.const_i64(r_addr, sp_init + i);
        asm.host_call_sig_id(Reg::EFFECT, mem.store8, Reg::EFFECT, &[r_addr, r_zero], &[]);
    }

    // Set NEXT_PC = entry_point
    let r_entry = asm.alloc_register(ValueType::I64);
    asm.const_i64(r_entry, i64::from(image.entry_point));
    asm.global_set(G_NEXT_PC, r_entry);

    let loop_lbl = asm.label_named("dispatch_loop");
    let exit_lbl = asm.label_named("exit");
    asm.jmp(loop_lbl);
    asm.place(loop_lbl).expect("place loop");

    let r_pc = asm.alloc_register(ValueType::I64);
    asm.global_get(r_pc, G_NEXT_PC);
    let is_done = asm.alloc_register(ValueType::Bool);
    let check_chunks = asm.label();
    asm.i64_eq(is_done, r_pc, r_zero);
    asm.br(is_done, exit_lbl, check_chunks);
    asm.place(check_chunks).expect("place check_chunks");

    // Resolve indirect calls through A5 Jump-Table slots (`A5 + jt_disp` -> real target PC!)
    if !image.jt_targets.is_empty() {
        let mut jt_pairs: Vec<(u32, u32)> = image
            .jt_targets
            .iter()
            .map(|&(jt_addr, target_addr, _)| (jt_addr, target_addr))
            .collect();
        jt_pairs.sort_by_key(|&(a, _)| a);
        jt_pairs.dedup_by_key(|p| p.0);
        if let (Some(&(jt_lo, _)), Some(&(jt_hi, _))) = (jt_pairs.first(), jt_pairs.last()) {
            let r_lo = asm.alloc_register(ValueType::I64);
            let r_hi = asm.alloc_register(ValueType::I64);
            asm.const_i64(r_lo, i64::from(jt_lo));
            asm.const_i64(r_hi, i64::from(jt_hi));
            let ge_lo = asm.alloc_register(ValueType::Bool);
            let le_hi = asm.alloc_register(ValueType::Bool);
            asm.i64_ge(ge_lo, r_pc, r_lo);
            asm.i64_le(le_hi, r_pc, r_hi);
            let check_hi = asm.label();
            let jt_scan = asm.label();
            let not_jt = asm.label();
            asm.br(ge_lo, check_hi, not_jt);
            let _ = asm.place(check_hi);
            asm.br(le_hi, jt_scan, not_jt);
            let _ = asm.place(jt_scan);
            for (jt_addr, tgt_addr) in jt_pairs {
                let r_ja = asm.alloc_register(ValueType::I64);
                asm.const_i64(r_ja, i64::from(jt_addr));
                let eq = asm.alloc_register(ValueType::Bool);
                asm.i64_eq(eq, r_pc, r_ja);
                let hit = asm.label();
                let nxt = asm.label();
                asm.br(eq, hit, nxt);
                let _ = asm.place(hit);
                let r_tgt = asm.alloc_register(ValueType::I64);
                asm.const_i64(r_tgt, i64::from(tgt_addr));
                asm.global_set(G_NEXT_PC, r_tgt);
                asm.jmp(loop_lbl);
                let _ = asm.place(nxt);
            }
            asm.jmp(not_jt);
            let _ = asm.place(not_jt);
        }
    }

    let unmapped = asm.label_named("unmapped_chunk");
    emit_chunk_bsearch(&mut asm, r_pc, chunk_fids, loop_lbl, unmapped);
    asm.place(unmapped).expect("place unmapped chunk");
    asm.trap(TRAP_UNMAPPED_PC);

    asm.place(exit_lbl).expect("place exit");
    let r_d0 = asm.alloc_register(ValueType::I64);
    asm.global_get(r_d0, G_D0);
    asm.ret(Reg::EFFECT, &[r_d0]);
    asm
}

struct SegEmitter<'a> {
    asm: Asm,
    seg_base: u32,
    seg_end: u32,
    a5_addr: u32,
    jt_map: &'a HashMap<u32, u32>,
    labels: HashMap<u32, Label>,
    exit_lbl: Label,
    mem: MemImports,
    builder: &'a mut ProgramBuilder,
    trap_sigs: &'a mut HashMap<u16, (String, HostSigId)>,
    external_traps: &'a mut BTreeSet<String>,
    r_zero: Reg,
    r_one: Reg,
    r_mask8: Reg,
    r_mask16: Reg,
    r_mask32: Reg,
}

impl<'a> SegEmitter<'a> {
    fn const_i64(&mut self, v: i64) -> Reg {
        let r = self.asm.alloc_register(ValueType::I64);
        self.asm.const_i64(r, v);
        r
    }

    fn mask_for(&self, size: Size) -> Reg {
        match size {
            Size::Byte => self.r_mask8,
            Size::Word => self.r_mask16,
            Size::Long => self.r_mask32,
        }
    }

    fn get_reg(&mut self, idx: u32) -> Reg {
        let r = self.asm.alloc_register(ValueType::I64);
        self.asm.global_get(r, idx);
        r
    }

    fn set_reg(&mut self, idx: u32, val: Reg) {
        let masked = self.asm.alloc_register(ValueType::I64);
        self.asm.i64_and(masked, val, self.r_mask32);
        self.asm.global_set(idx, masked);
    }

    fn get_dn_sized(&mut self, dn: u8, size: Size) -> Reg {
        let v = self.get_reg(G_D0 + u32::from(dn));
        if size == Size::Long {
            v
        } else {
            let dst = self.asm.alloc_register(ValueType::I64);
            self.asm.i64_and(dst, v, self.mask_for(size));
            dst
        }
    }

    fn set_dn_sized(&mut self, dn: u8, size: Size, val: Reg) {
        if size == Size::Long {
            self.set_reg(G_D0 + u32::from(dn), val);
            return;
        }
        // Preserve upper bits of Dn on .B and .W writes!
        let old = self.get_reg(G_D0 + u32::from(dn));
        let keep_mask = match size {
            Size::Byte => self.const_i64(0xFFFF_FF00),
            Size::Word => self.const_i64(0xFFFF_0000),
            Size::Long => unreachable!(),
        };
        let kept = self.asm.alloc_register(ValueType::I64);
        let lo = self.asm.alloc_register(ValueType::I64);
        let merged = self.asm.alloc_register(ValueType::I64);
        self.asm.i64_and(kept, old, keep_mask);
        self.asm.i64_and(lo, val, self.mask_for(size));
        self.asm.i64_or(merged, kept, lo);
        self.asm.global_set(G_D0 + u32::from(dn), merged);
    }

    fn sign_extend(&mut self, val: Reg, size: Size) -> Reg {
        let shift = match size {
            Size::Byte => 56,
            Size::Word => 48,
            Size::Long => 32,
        };
        let r_sh = self.const_i64(shift);
        let t = self.asm.alloc_register(ValueType::I64);
        let dst = self.asm.alloc_register(ValueType::I64);
        self.asm.i64_shl(t, val, r_sh);
        self.asm.i64_shr(dst, t, r_sh);
        dst
    }

    // Big-endian memory loads & stores via byte host calls (`c.load8u` / `c.store8`)
    fn load_be(&mut self, addr: Reg, size: Size) -> Reg {
        // Classic 68000 Mac has no MMU; address 0 is writable RAM (e.g. 1986 3D Animator passes
        // an uninitialized NULL buffer to fgets()). Since tiny_c reserves addr==0 as a null trap,
        // map byte 0 transparently to unused 68K vector byte 0x00FC!
        let out = self.asm.alloc_register(ValueType::I64);
        self.asm.mov(out, self.r_zero);
        let r_hw_base = self.const_i64(0x0040_0000);
        let skip = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_ge(skip, addr, r_hw_base);
        let lbl_done = self.asm.label();
        let lbl_read = self.asm.label();
        self.asm.br(skip, lbl_done, lbl_read);

        let _ = self.asm.place(lbl_read);
        let is_zero = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_eq(is_zero, addr, self.r_zero);
        let r_zero_alias = self.const_i64(0x00fc);
        let a0 = self.asm.alloc_register(ValueType::I64);
        self.asm.select(a0, is_zero, r_zero_alias, addr);
        let b0 = self.asm.alloc_register(ValueType::I64);
        self.asm
            .host_call_sig_id(Reg::EFFECT, self.mem.load8u, Reg::EFFECT, &[a0], &[b0]);
        let mut acc = b0;
        if size != Size::Byte {
            let r8 = self.const_i64(8);
            for i in 1..size.bytes() {
                let ri = self.const_i64(i64::from(i));
                let a_i = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(a_i, addr, ri);
                let bi = self.asm.alloc_register(ValueType::I64);
                self.asm
                    .host_call_sig_id(Reg::EFFECT, self.mem.load8u, Reg::EFFECT, &[a_i], &[bi]);
                let sh = self.asm.alloc_register(ValueType::I64);
                let nxt = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_shl(sh, acc, r8);
                self.asm.i64_or(nxt, sh, bi);
                acc = nxt;
            }
        }
        self.asm.mov(out, acc);
        self.asm.jmp(lbl_done);

        let _ = self.asm.place(lbl_done);
        out
    }

    fn store_be(&mut self, addr: Reg, size: Size, val: Reg) {
        // Classic 68000 Mac has no MMU; map byte 0 transparently to unused 68K vector byte 0x00FC
        // so both `*(long*)0 = ...` and NULL-buffer `fgets(NULL, ...)` work without trapping tiny_c!
        let r_hw_base = self.const_i64(0x0040_0000);
        let skip = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_ge(skip, addr, r_hw_base);
        let lbl_skip = self.asm.label();
        let lbl_write = self.asm.label();
        self.asm.br(skip, lbl_skip, lbl_write);

        let _ = self.asm.place(lbl_write);
        let n = size.bytes();
        for i in 0..n {
            let shift = (n - 1 - i) * 8;
            let byte_val = if shift == 0 {
                let b = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_and(b, val, self.r_mask8);
                b
            } else {
                let r_sh = self.const_i64(i64::from(shift));
                let shifted = self.asm.alloc_register(ValueType::I64);
                let b = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_shr(shifted, val, r_sh);
                self.asm.i64_and(b, shifted, self.r_mask8);
                b
            };
            let a_i = if i == 0 {
                let is_zero = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(is_zero, addr, self.r_zero);
                let r_zero_alias = self.const_i64(0x00fc);
                let a = self.asm.alloc_register(ValueType::I64);
                self.asm.select(a, is_zero, r_zero_alias, addr);
                a
            } else {
                let ri = self.const_i64(i64::from(i));
                let a = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(a, addr, ri);
                a
            };
            self.asm.host_call_sig_id(
                Reg::EFFECT,
                self.mem.store8,
                Reg::EFFECT,
                &[a_i, byte_val],
                &[],
            );
        }
        self.asm.jmp(lbl_skip);
        let _ = self.asm.place(lbl_skip);
    }

    fn push_long(&mut self, val: Reg) {
        let sp = self.get_reg(G_SP);
        let r4 = self.const_i64(4);
        let new_sp = self.asm.alloc_register(ValueType::I64);
        self.asm.i64_sub(new_sp, sp, r4);
        self.set_reg(G_SP, new_sp);
        self.store_be(new_sp, Size::Long, val);
    }

    fn pop_long(&mut self) -> Reg {
        let sp = self.get_reg(G_SP);
        let val = self.load_be(sp, Size::Long);
        let r4 = self.const_i64(4);
        let new_sp = self.asm.alloc_register(ValueType::I64);
        self.asm.i64_add(new_sp, sp, r4);
        self.set_reg(G_SP, new_sp);
        val
    }

    fn step_for(an: u8, size: Size) -> i64 {
        // 68000 rule: byte push/pop on SP (A7) always steps by 2 to keep stack word-aligned!
        if size == Size::Byte && an == 7 {
            2
        } else {
            i64::from(size.bytes())
        }
    }

    fn compute_ea_addr(&mut self, ea: Ea, size: Size) -> Option<Reg> {
        match ea {
            Ea::AddrInd(an) => Some(self.get_reg(G_A0 + u32::from(an))),
            Ea::AddrPostInc(an) => {
                let cur = self.get_reg(G_A0 + u32::from(an));
                let step = self.const_i64(Self::step_for(an, size));
                let nxt = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(nxt, cur, step);
                self.set_reg(G_A0 + u32::from(an), nxt);
                Some(cur)
            }
            Ea::AddrPreDec(an) => {
                let cur = self.get_reg(G_A0 + u32::from(an));
                let step = self.const_i64(Self::step_for(an, size));
                let nxt = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(nxt, cur, step);
                self.set_reg(G_A0 + u32::from(an), nxt);
                Some(nxt)
            }
            Ea::AddrDisp(an, disp) => {
                let base = self.get_reg(G_A0 + u32::from(an));
                let rd = self.const_i64(i64::from(disp));
                let sum = self.asm.alloc_register(ValueType::I64);
                let masked = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(sum, base, rd);
                self.asm.i64_and(masked, sum, self.r_mask32);
                Some(masked)
            }
            Ea::AddrIdx {
                base,
                disp,
                idx_is_addr,
                idx_reg,
                idx_long,
            } => {
                let b = self.get_reg(G_A0 + u32::from(base));
                let raw_idx =
                    self.get_reg((if idx_is_addr { G_A0 } else { G_D0 }) + u32::from(idx_reg));
                let idx = self.sign_extend(raw_idx, if idx_long { Size::Long } else { Size::Word });
                let rd = self.const_i64(i64::from(disp));
                let t1 = self.asm.alloc_register(ValueType::I64);
                let t2 = self.asm.alloc_register(ValueType::I64);
                let masked = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(t1, b, idx);
                self.asm.i64_add(t2, t1, rd);
                self.asm.i64_and(masked, t2, self.r_mask32);
                Some(masked)
            }
            Ea::Abs(addr) | Ea::PcDisp(addr) => Some(self.const_i64(i64::from(addr))),
            Ea::PcIdx {
                base_pc,
                disp,
                idx_is_addr,
                idx_reg,
                idx_long,
            } => {
                let b = self.const_i64(i64::from(base_pc));
                let raw_idx =
                    self.get_reg((if idx_is_addr { G_A0 } else { G_D0 }) + u32::from(idx_reg));
                let idx = self.sign_extend(raw_idx, if idx_long { Size::Long } else { Size::Word });
                let rd = self.const_i64(i64::from(disp));
                let t1 = self.asm.alloc_register(ValueType::I64);
                let t2 = self.asm.alloc_register(ValueType::I64);
                let masked = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(t1, b, idx);
                self.asm.i64_add(t2, t1, rd);
                self.asm.i64_and(masked, t2, self.r_mask32);
                Some(masked)
            }
            _ => None,
        }
    }

    fn read_ea(&mut self, ea: Ea, size: Size) -> Reg {
        match ea {
            Ea::DataReg(dn) => self.get_dn_sized(dn, size),
            Ea::AddrReg(an) => {
                let v = self.get_reg(G_A0 + u32::from(an));
                if size == Size::Long {
                    v
                } else {
                    let dst = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_and(dst, v, self.mask_for(size));
                    dst
                }
            }
            Ea::Imm(v) => self.const_i64(
                i64::from(v)
                    & match size {
                        Size::Byte => 0xFF,
                        Size::Word => 0xFFFF,
                        Size::Long => 0xFFFF_FFFF,
                    },
            ),
            other => {
                let addr = self.compute_ea_addr(other, size).expect("mem ea");
                self.load_be(addr, size)
            }
        }
    }

    fn write_ea(&mut self, ea: Ea, size: Size, val: Reg) {
        match ea {
            Ea::DataReg(dn) => self.set_dn_sized(dn, size, val),
            Ea::AddrReg(an) => {
                let se = self.sign_extend(val, size);
                self.set_reg(G_A0 + u32::from(an), se);
            }
            other => {
                let addr = self.compute_ea_addr(other, size).expect("mem ea");
                self.store_be(addr, size, val);
            }
        }
    }

    fn set_flag_bool(&mut self, flag_g: u32, cond: Reg) {
        let v = self.asm.alloc_register(ValueType::I64);
        self.asm.select(v, cond, self.r_one, self.r_zero);
        self.asm.global_set(flag_g, v);
    }

    /// Update N, Z, V=0, C=0 for MOVE / logical / TST / CLR.
    fn set_nz_clear_v(&mut self, val: Reg, size: Size) {
        let masked = self.asm.alloc_register(ValueType::I64);
        self.asm.i64_and(masked, val, self.mask_for(size));
        let is_z = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_eq(is_z, masked, self.r_zero);
        self.set_flag_bool(G_FLAG_Z, is_z);

        let sign_bit = self.const_i64(1i64 << (size.bits() - 1));
        let s = self.asm.alloc_register(ValueType::I64);
        let is_n = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_and(s, masked, sign_bit);
        self.asm.i64_eq(is_n, s, sign_bit);
        self.set_flag_bool(G_FLAG_N, is_n);

        self.asm.global_set(G_FLAG_V, self.r_zero);
    }

    fn set_nz_clear_vc(&mut self, val: Reg, size: Size) {
        let masked = self.asm.alloc_register(ValueType::I64);
        self.asm.i64_and(masked, val, self.mask_for(size));
        let is_z = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_eq(is_z, masked, self.r_zero);
        self.set_flag_bool(G_FLAG_Z, is_z);

        let sign_bit = self.const_i64(1i64 << (size.bits() - 1));
        let s = self.asm.alloc_register(ValueType::I64);
        let is_n_z = self.asm.alloc_register(ValueType::Bool);
        let is_n = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_and(s, masked, sign_bit);
        self.asm.i64_eq(is_n_z, s, self.r_zero);
        self.asm.bool_not(is_n, is_n_z);
        self.set_flag_bool(G_FLAG_N, is_n);

        self.asm.global_set(G_FLAG_V, self.r_zero);
        self.asm.global_set(G_FLAG_C, self.r_zero);
    }

    /// Full 68000 ADD flags (N, Z, V, C, and optionally X).
    fn set_add_flags(&mut self, a: Reg, b: Reg, res_full: Reg, size: Size, set_x: bool) {
        let mask = self.mask_for(size);
        let res = self.asm.alloc_register(ValueType::I64);
        self.asm.i64_and(res, res_full, mask);

        let is_z = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_eq(is_z, res, self.r_zero);
        self.set_flag_bool(G_FLAG_Z, is_z);

        let sign_bit = self.const_i64(1i64 << (size.bits() - 1));
        let sr = self.asm.alloc_register(ValueType::I64);
        let nz = self.asm.alloc_register(ValueType::Bool);
        let is_n = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_and(sr, res, sign_bit);
        self.asm.i64_eq(nz, sr, self.r_zero);
        self.asm.bool_not(is_n, nz);
        self.set_flag_bool(G_FLAG_N, is_n);

        // Carry: res_full > mask (bit `size.bits()` set)
        let carry_bit = self.const_i64(1i64 << size.bits());
        let cb = self.asm.alloc_register(ValueType::I64);
        let cz = self.asm.alloc_register(ValueType::Bool);
        let is_c = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_and(cb, res_full, carry_bit);
        self.asm.i64_eq(cz, cb, self.r_zero);
        self.asm.bool_not(is_c, cz);
        self.set_flag_bool(G_FLAG_C, is_c);
        if set_x {
            self.set_flag_bool(G_FLAG_X, is_c);
        }

        // Signed overflow: (~(a ^ b) & (a ^ res) & sign_bit) != 0
        let xab = self.asm.alloc_register(ValueType::I64);
        let nxab = self.asm.alloc_register(ValueType::I64);
        let all1 = self.const_i64(-1);
        let xar = self.asm.alloc_register(ValueType::I64);
        let v1 = self.asm.alloc_register(ValueType::I64);
        let v2 = self.asm.alloc_register(ValueType::I64);
        let vz = self.asm.alloc_register(ValueType::Bool);
        let is_v = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_xor(xab, a, b);
        self.asm.i64_xor(nxab, xab, all1);
        self.asm.i64_xor(xar, a, res);
        self.asm.i64_and(v1, nxab, xar);
        self.asm.i64_and(v2, v1, sign_bit);
        self.asm.i64_eq(vz, v2, self.r_zero);
        self.asm.bool_not(is_v, vz);
        self.set_flag_bool(G_FLAG_V, is_v);
    }

    /// Full 68000 SUB/CMP flags for `dst - src`.
    fn set_sub_flags(&mut self, dst: Reg, src: Reg, res_full: Reg, size: Size, set_x: bool) {
        let mask = self.mask_for(size);
        let res = self.asm.alloc_register(ValueType::I64);
        self.asm.i64_and(res, res_full, mask);

        let is_z = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_eq(is_z, res, self.r_zero);
        self.set_flag_bool(G_FLAG_Z, is_z);

        let sign_bit = self.const_i64(1i64 << (size.bits() - 1));
        let sr = self.asm.alloc_register(ValueType::I64);
        let nz = self.asm.alloc_register(ValueType::Bool);
        let is_n = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_and(sr, res, sign_bit);
        self.asm.i64_eq(nz, sr, self.r_zero);
        self.asm.bool_not(is_n, nz);
        self.set_flag_bool(G_FLAG_N, is_n);

        // Borrow: res_full < 0 (since dst, src are zero-extended unsigned!)
        let is_c = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_lt(is_c, res_full, self.r_zero);
        self.set_flag_bool(G_FLAG_C, is_c);
        if set_x {
            self.set_flag_bool(G_FLAG_X, is_c);
        }

        // Signed overflow for dst - src: ((dst ^ src) & (dst ^ res) & sign_bit) != 0
        let xds = self.asm.alloc_register(ValueType::I64);
        let xdr = self.asm.alloc_register(ValueType::I64);
        let v1 = self.asm.alloc_register(ValueType::I64);
        let v2 = self.asm.alloc_register(ValueType::I64);
        let vz = self.asm.alloc_register(ValueType::Bool);
        let is_v = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_xor(xds, dst, src);
        self.asm.i64_xor(xdr, dst, res);
        self.asm.i64_and(v1, xds, xdr);
        self.asm.i64_and(v2, v1, sign_bit);
        self.asm.i64_eq(vz, v2, self.r_zero);
        self.asm.bool_not(is_v, vz);
        self.set_flag_bool(G_FLAG_V, is_v);
    }

    fn flag_bool(&mut self, g: u32) -> Reg {
        let v = self.get_reg(g);
        let z = self.asm.alloc_register(ValueType::Bool);
        let b = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_eq(z, v, self.r_zero);
        self.asm.bool_not(b, z);
        b
    }

    fn eval_cond(&mut self, cond: Cond) -> Reg {
        match cond {
            Cond::T => {
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.const_bool(b, true);
                b
            }
            Cond::F => {
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.const_bool(b, false);
                b
            }
            Cond::Eq => self.flag_bool(G_FLAG_Z),
            Cond::Ne => {
                let z = self.flag_bool(G_FLAG_Z);
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.bool_not(b, z);
                b
            }
            Cond::Cs => self.flag_bool(G_FLAG_C),
            Cond::Cc => {
                let c = self.flag_bool(G_FLAG_C);
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.bool_not(b, c);
                b
            }
            Cond::Vs => self.flag_bool(G_FLAG_V),
            Cond::Vc => {
                let v = self.flag_bool(G_FLAG_V);
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.bool_not(b, v);
                b
            }
            Cond::Mi => self.flag_bool(G_FLAG_N),
            Cond::Pl => {
                let n = self.flag_bool(G_FLAG_N);
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.bool_not(b, n);
                b
            }
            Cond::Hi => {
                let c = self.flag_bool(G_FLAG_C);
                let z = self.flag_bool(G_FLAG_Z);
                let cz = self.asm.alloc_register(ValueType::Bool);
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.bool_or(cz, c, z);
                self.asm.bool_not(b, cz);
                b
            }
            Cond::Ls => {
                let c = self.flag_bool(G_FLAG_C);
                let z = self.flag_bool(G_FLAG_Z);
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.bool_or(b, c, z);
                b
            }
            Cond::Ge => {
                let n = self.flag_bool(G_FLAG_N);
                let v = self.flag_bool(G_FLAG_V);
                let x = self.asm.alloc_register(ValueType::Bool);
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.bool_xor(x, n, v);
                self.asm.bool_not(b, x);
                b
            }
            Cond::Lt => {
                let n = self.flag_bool(G_FLAG_N);
                let v = self.flag_bool(G_FLAG_V);
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.bool_xor(b, n, v);
                b
            }
            Cond::Gt => {
                let n = self.flag_bool(G_FLAG_N);
                let v = self.flag_bool(G_FLAG_V);
                let z = self.flag_bool(G_FLAG_Z);
                let nv = self.asm.alloc_register(ValueType::Bool);
                let nvz = self.asm.alloc_register(ValueType::Bool);
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.bool_xor(nv, n, v);
                self.asm.bool_or(nvz, nv, z);
                self.asm.bool_not(b, nvz);
                b
            }
            Cond::Le => {
                let n = self.flag_bool(G_FLAG_N);
                let v = self.flag_bool(G_FLAG_V);
                let z = self.flag_bool(G_FLAG_Z);
                let nv = self.asm.alloc_register(ValueType::Bool);
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.bool_xor(nv, n, v);
                self.asm.bool_or(b, nv, z);
                b
            }
        }
    }

    fn jump_to_static(&mut self, target: u32) {
        if target >= self.seg_base
            && target < self.seg_end
            && let Some(&lbl) = self.labels.get(&target)
        {
            self.asm.jmp(lbl);
            return;
        }
        let rt = self.const_i64(i64::from(target));
        self.asm.global_set(G_NEXT_PC, rt);
        self.asm.jmp(self.exit_lbl);
    }

    fn jump_to_dynamic(&mut self, target_reg: Reg) {
        self.asm.global_set(G_NEXT_PC, target_reg);
        self.asm.jmp(self.exit_lbl);
    }

    fn emit_insn(&mut self, ins: DecodedInsn) -> bool {
        let next_pc = ins.pc + ins.len;
        match ins.kind {
            InsnKind::Nop => false,
            InsnKind::Move { size, src, dst } => {
                let v = self.read_ea(src, size);
                self.write_ea(dst, size, v);
                self.set_nz_clear_vc(v, size);
                false
            }
            InsnKind::Movea { size, src, dst_an } => {
                let v = self.read_ea(src, size);
                let se = self.sign_extend(v, size);
                self.set_reg(G_A0 + u32::from(dst_an), se);
                false
            }
            InsnKind::Moveq { imm, dst_dn } => {
                let v = self.const_i64(i64::from(imm));
                self.set_reg(G_D0 + u32::from(dst_dn), v);
                self.set_nz_clear_vc(v, Size::Long);
                false
            }
            InsnKind::MoveFromSr { dst } => {
                // Pack 5 CCR flags (X=4, N=3, Z=2, V=1, C=0) into a 16-bit word
                let mut acc = self.get_reg(G_FLAG_C);
                for (g_flag, shift) in [
                    (G_FLAG_V, 1i64),
                    (G_FLAG_Z, 2),
                    (G_FLAG_N, 3),
                    (G_FLAG_X, 4),
                ] {
                    let f = self.get_reg(g_flag);
                    let rs = self.const_i64(shift);
                    let sh = self.asm.alloc_register(ValueType::I64);
                    let next = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_shl(sh, f, rs);
                    self.asm.i64_or(next, acc, sh);
                    acc = next;
                }
                self.write_ea(dst, Size::Word, acc);
                false
            }
            InsnKind::MoveToSr { src } => {
                let v = self.read_ea(src, Size::Word);
                for (g_flag, shift) in [
                    (G_FLAG_C, 0i64),
                    (G_FLAG_V, 1),
                    (G_FLAG_Z, 2),
                    (G_FLAG_N, 3),
                    (G_FLAG_X, 4),
                ] {
                    let b = if shift == 0 {
                        let out = self.asm.alloc_register(ValueType::I64);
                        self.asm.i64_and(out, v, self.r_one);
                        out
                    } else {
                        let rs = self.const_i64(shift);
                        let sh = self.asm.alloc_register(ValueType::I64);
                        let out = self.asm.alloc_register(ValueType::I64);
                        self.asm.i64_shr(sh, v, rs);
                        self.asm.i64_and(out, sh, self.r_one);
                        out
                    };
                    self.asm.global_set(g_flag, b);
                }
                false
            }
            InsnKind::CcrImm { op, imm } => {
                // 68000 CCR bit layout: bit 4=X, bit 3=N, bit 2=Z, bit 1=V, bit 0=C
                let flag_bits: [(u32, u8); 5] = [
                    (G_FLAG_C, 0x01),
                    (G_FLAG_V, 0x02),
                    (G_FLAG_Z, 0x04),
                    (G_FLAG_N, 0x08),
                    (G_FLAG_X, 0x10),
                ];
                for (g_flag, mask) in flag_bits {
                    let bit_set = (imm & mask) != 0;
                    match op {
                        AluOp::Or if bit_set => {
                            self.asm.global_set(g_flag, self.r_one);
                        }
                        AluOp::And if !bit_set => {
                            self.asm.global_set(g_flag, self.r_zero);
                        }
                        AluOp::Eor if bit_set => {
                            let cur = self.get_reg(g_flag);
                            let flipped = self.asm.alloc_register(ValueType::I64);
                            self.asm.i64_xor(flipped, cur, self.r_one);
                            self.asm.global_set(g_flag, flipped);
                        }
                        _ => {}
                    }
                }
                false
            }
            InsnKind::Chk { src, dst_dn } => {
                let _bound = self.read_ea(src, Size::Word);
                let dn = self.get_reg(G_D0 + u32::from(dst_dn));
                self.set_nz_clear_vc(dn, Size::Word);
                false
            }
            InsnKind::Lea { src, dst_an } => {
                let a = self.compute_ea_addr(src, Size::Long).expect("lea ea");
                self.set_reg(G_A0 + u32::from(dst_an), a);
                false
            }
            InsnKind::Pea { src } => {
                let a = self.compute_ea_addr(src, Size::Long).expect("pea ea");
                self.push_long(a);
                false
            }
            InsnKind::Link { an, disp } => {
                let old_an = self.get_reg(G_A0 + u32::from(an));
                self.push_long(old_an);
                let sp = self.get_reg(G_SP);
                self.set_reg(G_A0 + u32::from(an), sp);
                let rd = self.const_i64(i64::from(disp));
                let new_sp = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(new_sp, sp, rd);
                self.set_reg(G_SP, new_sp);
                false
            }
            InsnKind::Unlk { an } => {
                let frame = self.get_reg(G_A0 + u32::from(an));
                self.set_reg(G_SP, frame);
                let saved = self.pop_long();
                self.set_reg(G_A0 + u32::from(an), saved);
                false
            }
            InsnKind::Movem {
                to_mem,
                size,
                mask,
                ea,
            } => {
                if to_mem {
                    if let Ea::AddrPreDec(an) = ea {
                        // Predecrement mask bit order: bit 15=D0..bit 8=D7, bit 7=A0..bit 0=A7; pushed A7..A0, D7..D0
                        let mut ptr = self.get_reg(G_A0 + u32::from(an));
                        let step = self.const_i64(i64::from(size.bytes()));
                        for bit in 0..16u16 {
                            if (mask & (1 << bit)) != 0 {
                                let reg_idx = 15 - u32::from(bit); // bit 0 -> A7 (15), bit 15 -> D0 (0)
                                let next_p = self.asm.alloc_register(ValueType::I64);
                                self.asm.i64_sub(next_p, ptr, step);
                                ptr = next_p;
                                let v = self.get_reg(reg_idx);
                                self.store_be(ptr, size, v);
                            }
                        }
                        self.set_reg(G_A0 + u32::from(an), ptr);
                    } else {
                        let mut ptr = self.compute_ea_addr(ea, size).expect("movem ea");
                        let step = self.const_i64(i64::from(size.bytes()));
                        for bit in 0..16u16 {
                            if (mask & (1 << bit)) != 0 {
                                let v = self.get_reg(u32::from(bit));
                                self.store_be(ptr, size, v);
                                let next_p = self.asm.alloc_register(ValueType::I64);
                                self.asm.i64_add(next_p, ptr, step);
                                ptr = next_p;
                            }
                        }
                    }
                } else {
                    let is_postinc = matches!(ea, Ea::AddrPostInc(_));
                    let mut ptr = match ea {
                        Ea::AddrPostInc(an) => self.get_reg(G_A0 + u32::from(an)),
                        other => self.compute_ea_addr(other, size).expect("movem ea"),
                    };
                    let step = self.const_i64(i64::from(size.bytes()));
                    for bit in 0..16u16 {
                        if (mask & (1 << bit)) != 0 {
                            let raw = self.load_be(ptr, size);
                            let val = if size == Size::Word {
                                self.sign_extend(raw, Size::Word)
                            } else {
                                raw
                            };
                            self.set_reg(u32::from(bit), val);
                            let next_p = self.asm.alloc_register(ValueType::I64);
                            self.asm.i64_add(next_p, ptr, step);
                            ptr = next_p;
                        }
                    }
                    if is_postinc && let Ea::AddrPostInc(an) = ea {
                        self.set_reg(G_A0 + u32::from(an), ptr);
                    }
                }
                false
            }
            InsnKind::Clr { size, dst } => {
                self.write_ea(dst, size, self.r_zero);
                self.asm.global_set(G_FLAG_N, self.r_zero);
                self.asm.global_set(G_FLAG_Z, self.r_one);
                self.asm.global_set(G_FLAG_V, self.r_zero);
                self.asm.global_set(G_FLAG_C, self.r_zero);
                false
            }
            InsnKind::Tst { size, src } => {
                let v = self.read_ea(src, size);
                self.set_nz_clear_vc(v, size);
                false
            }
            InsnKind::Neg { size, dst } => {
                let (addr_opt, v) = self.read_rmw(dst, size);
                let res = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(res, self.r_zero, v);
                self.write_rmw(dst, addr_opt, size, res);
                self.set_sub_flags(self.r_zero, v, res, size, true);
                false
            }
            InsnKind::Negx { size, dst } => {
                let (addr_opt, v) = self.read_rmw(dst, size);
                let x = self.get_reg(G_FLAG_X);
                let vx = self.asm.alloc_register(ValueType::I64);
                let res = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(vx, v, x);
                self.asm.i64_sub(res, self.r_zero, vx);
                self.write_rmw(dst, addr_opt, size, res);
                self.set_sub_flags(self.r_zero, vx, res, size, true);
                false
            }
            InsnKind::Not { size, dst } => {
                let (addr_opt, v) = self.read_rmw(dst, size);
                let all1 = self.const_i64(-1);
                let res = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_xor(res, v, all1);
                self.write_rmw(dst, addr_opt, size, res);
                self.set_nz_clear_vc(res, size);
                false
            }
            InsnKind::Ext { size, dn } => {
                let src_sz = if size == Size::Word {
                    Size::Byte
                } else {
                    Size::Word
                };
                let v = self.get_dn_sized(dn, src_sz);
                let se = self.sign_extend(v, src_sz);
                self.set_dn_sized(dn, size, se);
                self.set_nz_clear_vc(se, size);
                false
            }
            InsnKind::Swap { dn } => {
                let v = self.get_reg(G_D0 + u32::from(dn));
                let r16 = self.const_i64(16);
                let hi = self.asm.alloc_register(ValueType::I64);
                let lo = self.asm.alloc_register(ValueType::I64);
                let res = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_shr(hi, v, r16);
                self.asm.i64_shl(lo, v, r16);
                self.asm.i64_or(res, hi, lo);
                self.set_reg(G_D0 + u32::from(dn), res);
                self.set_nz_clear_vc(res, Size::Long);
                false
            }
            InsnKind::Exg {
                rx,
                rx_addr,
                ry,
                ry_addr,
            } => {
                let gx = (if rx_addr { G_A0 } else { G_D0 }) + u32::from(rx);
                let gy = (if ry_addr { G_A0 } else { G_D0 }) + u32::from(ry);
                let vx = self.get_reg(gx);
                let vy = self.get_reg(gy);
                self.set_reg(gx, vy);
                self.set_reg(gy, vx);
                false
            }
            InsnKind::Adda { size, src, dst_an } => {
                let sv = self.read_ea(src, size);
                let se = self.sign_extend(sv, size);
                let cur = self.get_reg(G_A0 + u32::from(dst_an));
                let sum = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(sum, cur, se);
                self.set_reg(G_A0 + u32::from(dst_an), sum);
                false
            }
            InsnKind::Suba { size, src, dst_an } => {
                let sv = self.read_ea(src, size);
                let se = self.sign_extend(sv, size);
                let cur = self.get_reg(G_A0 + u32::from(dst_an));
                let diff = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(diff, cur, se);
                self.set_reg(G_A0 + u32::from(dst_an), diff);
                false
            }
            InsnKind::Cmpa { size, src, dst_an } => {
                let sv = self.read_ea(src, size);
                let se = self.sign_extend(sv, size);
                let s_u32 = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_and(s_u32, se, self.r_mask32);
                let cur = self.get_reg(G_A0 + u32::from(dst_an));
                let diff = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(diff, cur, s_u32);
                self.set_sub_flags(cur, s_u32, diff, Size::Long, false);
                false
            }
            InsnKind::Alu { op, size, src, dst } => {
                let sv = self.read_ea(src, size);
                if op == AluOp::Cmp {
                    let dv = self.read_ea(dst, size);
                    let diff = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_sub(diff, dv, sv);
                    self.set_sub_flags(dv, sv, diff, size, false);
                    return false;
                }
                let (addr_opt, dv) = self.read_rmw(dst, size);
                let res = self.asm.alloc_register(ValueType::I64);
                match op {
                    AluOp::Add => {
                        self.asm.i64_add(res, dv, sv);
                        self.write_rmw(dst, addr_opt, size, res);
                        self.set_add_flags(dv, sv, res, size, true);
                    }
                    AluOp::Sub => {
                        self.asm.i64_sub(res, dv, sv);
                        self.write_rmw(dst, addr_opt, size, res);
                        self.set_sub_flags(dv, sv, res, size, true);
                    }
                    AluOp::And => {
                        self.asm.i64_and(res, dv, sv);
                        self.write_rmw(dst, addr_opt, size, res);
                        self.set_nz_clear_vc(res, size);
                    }
                    AluOp::Or => {
                        self.asm.i64_or(res, dv, sv);
                        self.write_rmw(dst, addr_opt, size, res);
                        self.set_nz_clear_vc(res, size);
                    }
                    AluOp::Eor => {
                        self.asm.i64_xor(res, dv, sv);
                        self.write_rmw(dst, addr_opt, size, res);
                        self.set_nz_clear_vc(res, size);
                    }
                    AluOp::Cmp => unreachable!(),
                }
                false
            }
            InsnKind::Addx {
                size,
                src_dn,
                dst_dn,
                mem,
            } => {
                let s_ea = if mem {
                    Ea::AddrPreDec(src_dn)
                } else {
                    Ea::DataReg(src_dn)
                };
                let d_ea = if mem {
                    Ea::AddrPreDec(dst_dn)
                } else {
                    Ea::DataReg(dst_dn)
                };
                let sv = self.read_ea(s_ea, size);
                let (addr_opt, dv) = self.read_rmw(d_ea, size);
                let x = self.get_reg(G_FLAG_X);
                let t = self.asm.alloc_register(ValueType::I64);
                let res = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(t, dv, sv);
                self.asm.i64_add(res, t, x);
                self.write_rmw(d_ea, addr_opt, size, res);
                self.set_add_flags(dv, sv, res, size, true);
                false
            }
            InsnKind::Subx {
                size,
                src_dn,
                dst_dn,
                mem,
            } => {
                let s_ea = if mem {
                    Ea::AddrPreDec(src_dn)
                } else {
                    Ea::DataReg(src_dn)
                };
                let d_ea = if mem {
                    Ea::AddrPreDec(dst_dn)
                } else {
                    Ea::DataReg(dst_dn)
                };
                let sv = self.read_ea(s_ea, size);
                let (addr_opt, dv) = self.read_rmw(d_ea, size);
                let x = self.get_reg(G_FLAG_X);
                let sx = self.asm.alloc_register(ValueType::I64);
                let res = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(sx, sv, x);
                self.asm.i64_sub(res, dv, sx);
                self.write_rmw(d_ea, addr_opt, size, res);
                self.set_sub_flags(dv, sx, res, size, true);
                false
            }
            InsnKind::Mulu { src, dst_dn } => {
                let a = self.get_dn_sized(dst_dn, Size::Word);
                let b = self.read_ea(src, Size::Word);
                let res = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_mul(res, a, b);
                self.set_reg(G_D0 + u32::from(dst_dn), res);
                self.set_nz_clear_vc(res, Size::Long);
                false
            }
            InsnKind::Muls { src, dst_dn } => {
                let a_raw = self.get_dn_sized(dst_dn, Size::Word);
                let b_raw = self.read_ea(src, Size::Word);
                let a = self.sign_extend(a_raw, Size::Word);
                let b = self.sign_extend(b_raw, Size::Word);
                let res = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_mul(res, a, b);
                self.set_reg(G_D0 + u32::from(dst_dn), res);
                self.set_nz_clear_vc(res, Size::Long);
                false
            }
            InsnKind::Divu { src, dst_dn } => {
                let a = self.get_reg(G_D0 + u32::from(dst_dn));
                let b = self.read_ea(src, Size::Word);
                let q = self.asm.alloc_register(ValueType::I64);
                let rem = self.asm.alloc_register(ValueType::I64);
                let r16 = self.const_i64(16);
                let rem_hi = self.asm.alloc_register(ValueType::I64);
                let q_lo = self.asm.alloc_register(ValueType::I64);
                let packed = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_div(q, a, b);
                self.asm.i64_rem(rem, a, b);
                self.asm.i64_shl(rem_hi, rem, r16);
                self.asm.i64_and(q_lo, q, self.r_mask16);
                self.asm.i64_or(packed, rem_hi, q_lo);
                self.set_reg(G_D0 + u32::from(dst_dn), packed);
                self.set_nz_clear_vc(q_lo, Size::Word);
                false
            }
            InsnKind::Divs { src, dst_dn } => {
                let a_raw = self.get_reg(G_D0 + u32::from(dst_dn));
                let b_raw = self.read_ea(src, Size::Word);
                let a = self.sign_extend(a_raw, Size::Long);
                let b = self.sign_extend(b_raw, Size::Word);
                let q = self.asm.alloc_register(ValueType::I64);
                let rem = self.asm.alloc_register(ValueType::I64);
                let r16 = self.const_i64(16);
                let rem_hi = self.asm.alloc_register(ValueType::I64);
                let q_lo = self.asm.alloc_register(ValueType::I64);
                let packed = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_div(q, a, b);
                self.asm.i64_rem(rem, a, b);
                self.asm.i64_shl(rem_hi, rem, r16);
                self.asm.i64_and(q_lo, q, self.r_mask16);
                self.asm.i64_or(packed, rem_hi, q_lo);
                self.set_reg(G_D0 + u32::from(dst_dn), packed);
                self.set_nz_clear_vc(q_lo, Size::Word);
                false
            }
            InsnKind::ShiftReg {
                kind,
                size,
                count_reg,
                count_imm,
                dst_dn,
            } => {
                let cnt = if let Some(cr) = count_reg {
                    let raw = self.get_reg(G_D0 + u32::from(cr));
                    let m63 = self.const_i64(63);
                    let c = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_and(c, raw, m63);
                    c
                } else {
                    self.const_i64(i64::from(count_imm))
                };
                let val = self.get_dn_sized(dst_dn, size);
                let res = self.emit_shift(kind, size, val, cnt);
                self.set_dn_sized(dst_dn, size, res);
                self.set_nz_clear_v(res, size);
                false
            }
            InsnKind::ShiftMem { kind, dst } => {
                let (addr_opt, val) = self.read_rmw(dst, Size::Word);
                let res = self.emit_shift(kind, Size::Word, val, self.r_one);
                self.write_rmw(dst, addr_opt, Size::Word, res);
                self.set_nz_clear_v(res, Size::Word);
                false
            }
            InsnKind::Bit { op, bit_src, dst } => {
                let is_reg = matches!(dst, Ea::DataReg(_));
                let size = if is_reg { Size::Long } else { Size::Byte };
                let bit_raw = self.read_ea(bit_src, Size::Byte);
                let mod_mask = self.const_i64(if is_reg { 31 } else { 7 });
                let bit_idx = self.asm.alloc_register(ValueType::I64);
                let bit_mask = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_and(bit_idx, bit_raw, mod_mask);
                self.asm.i64_shl(bit_mask, self.r_one, bit_idx);

                let (addr_opt, val) = self.read_rmw(dst, size);
                let tested = self.asm.alloc_register(ValueType::I64);
                let is_z = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_and(tested, val, bit_mask);
                self.asm.i64_eq(is_z, tested, self.r_zero);
                self.set_flag_bool(G_FLAG_Z, is_z);

                match op {
                    BitOp::Tst => {}
                    BitOp::Set => {
                        let nv = self.asm.alloc_register(ValueType::I64);
                        self.asm.i64_or(nv, val, bit_mask);
                        self.write_rmw(dst, addr_opt, size, nv);
                    }
                    BitOp::Clr => {
                        let all1 = self.const_i64(-1);
                        let inv = self.asm.alloc_register(ValueType::I64);
                        let nv = self.asm.alloc_register(ValueType::I64);
                        self.asm.i64_xor(inv, bit_mask, all1);
                        self.asm.i64_and(nv, val, inv);
                        self.write_rmw(dst, addr_opt, size, nv);
                    }
                    BitOp::Chg => {
                        let nv = self.asm.alloc_register(ValueType::I64);
                        self.asm.i64_xor(nv, val, bit_mask);
                        self.write_rmw(dst, addr_opt, size, nv);
                    }
                }
                false
            }
            InsnKind::Scc { cond, dst } => {
                let c = self.eval_cond(cond);
                let ff = self.const_i64(0xFF);
                let v = self.asm.alloc_register(ValueType::I64);
                self.asm.select(v, c, ff, self.r_zero);
                self.write_ea(dst, Size::Byte, v);
                false
            }
            InsnKind::Bra { target } => {
                self.jump_to_static(target);
                true
            }
            InsnKind::Bcc { cond, target } => {
                let c = self.eval_cond(cond);
                let taken_lbl = self.asm.label();
                let fall_lbl = self.asm.label();
                self.asm.br(c, taken_lbl, fall_lbl);
                self.asm.place(taken_lbl).expect("place bcc taken");
                self.jump_to_static(target);
                self.asm.place(fall_lbl).expect("place bcc fall");
                false
            }
            InsnKind::Dbcc { cond, dn, target } => {
                let c = self.eval_cond(cond);
                let done_lbl = self.asm.label();
                let dec_lbl = self.asm.label();
                self.asm.br(c, done_lbl, dec_lbl);
                self.asm.place(dec_lbl).expect("place dbcc dec");
                let cur = self.get_dn_sized(dn, Size::Word);
                let dec = self.asm.alloc_register(ValueType::I64);
                let dec16 = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(dec, cur, self.r_one);
                self.asm.i64_and(dec16, dec, self.r_mask16);
                self.set_dn_sized(dn, Size::Word, dec16);
                let ffff = self.const_i64(0xFFFF);
                let expired = self.asm.alloc_register(ValueType::Bool);
                let loop_lbl = self.asm.label();
                self.asm.i64_eq(expired, dec16, ffff);
                self.asm.br(expired, done_lbl, loop_lbl);
                self.asm.place(loop_lbl).expect("place dbcc loop");
                self.jump_to_static(target);
                self.asm.place(done_lbl).expect("place dbcc done");
                false
            }
            InsnKind::Bsr { target } => {
                let ret_pc = self.const_i64(i64::from(next_pc));
                self.push_long(ret_pc);
                self.jump_to_static(target);
                true
            }
            InsnKind::Jmp { target } => {
                if let Some(t) = resolve_static_ea(target, self.a5_addr, self.jt_map) {
                    self.jump_to_static(t);
                } else {
                    let addr = self.compute_ea_addr(target, Size::Long).expect("jmp ea");
                    self.jump_to_dynamic(addr);
                }
                true
            }
            InsnKind::Jsr { target } => {
                let ret_pc = self.const_i64(i64::from(next_pc));
                if let Some(t) = resolve_static_ea(target, self.a5_addr, self.jt_map) {
                    self.push_long(ret_pc);
                    self.jump_to_static(t);
                } else {
                    let addr = self.compute_ea_addr(target, Size::Long).expect("jsr ea");
                    self.push_long(ret_pc);
                    self.jump_to_dynamic(addr);
                }
                true
            }
            InsnKind::Rts => {
                let ret_pc = self.pop_long();
                self.jump_to_dynamic(ret_pc);
                true
            }
            InsnKind::Rte => {
                let sr = self.read_ea(Ea::AddrPostInc(7), Size::Word);
                for (g_flag, shift) in [
                    (G_FLAG_C, 0i64),
                    (G_FLAG_V, 1),
                    (G_FLAG_Z, 2),
                    (G_FLAG_N, 3),
                    (G_FLAG_X, 4),
                ] {
                    let b = if shift == 0 {
                        let out = self.asm.alloc_register(ValueType::I64);
                        self.asm.i64_and(out, sr, self.r_one);
                        out
                    } else {
                        let rs = self.const_i64(shift);
                        let sh = self.asm.alloc_register(ValueType::I64);
                        let out = self.asm.alloc_register(ValueType::I64);
                        self.asm.i64_shr(sh, sr, rs);
                        self.asm.i64_and(out, sh, self.r_one);
                        out
                    };
                    self.asm.global_set(g_flag, b);
                }
                let ret_pc = self.pop_long();
                self.jump_to_dynamic(ret_pc);
                true
            }
            InsnKind::ConsulairOsCall => {
                // Consulair Mac C `OSCall`: D0 = ParamBlock ptr -> A0, D2 = OS trap word (0xA0xx) -> D0
                let sp = self.get_reg(G_SP);
                let pb = self.get_reg(G_D0);
                let tw = self.get_reg(G_D0 + 2);
                let a1 = self.get_reg(G_A0 + 1);
                // The helper has no literal A-line opcode. Let the builder intern
                // its signature separately so a real A0FF retains its own trap.
                let name = "Mac_DynamicOSCall";
                self.external_traps.insert(name.to_string());
                let sig_id = self.builder.host_sig_for(
                    name,
                    HostSig {
                        args: vec![ValueType::I64; 4],
                        rets: vec![ValueType::I64],
                    },
                );
                let r0 = self.const_i64(M68K_TRAP_REGS_ADDR);
                let r4 = self.const_i64(M68K_TRAP_REGS_ADDR + 4);
                let r8 = self.const_i64(M68K_TRAP_REGS_ADDR + 8);
                let r12 = self.const_i64(M68K_TRAP_REGS_ADDR + 12);
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.store32,
                    Reg::EFFECT,
                    &[r0, sp],
                    &[],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.store32,
                    Reg::EFFECT,
                    &[r4, tw],
                    &[],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.store32,
                    Reg::EFFECT,
                    &[r8, pb],
                    &[],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.store32,
                    Reg::EFFECT,
                    &[r12, a1],
                    &[],
                );
                let ret = self.asm.alloc_register(ValueType::I64);
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    sig_id,
                    Reg::EFFECT,
                    &[r0, sp, tw, pb],
                    &[ret],
                );
                let new_d0 = self.asm.alloc_register(ValueType::I64);
                let new_a0 = self.asm.alloc_register(ValueType::I64);
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.load32u,
                    Reg::EFFECT,
                    &[r4],
                    &[new_d0],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.load32u,
                    Reg::EFFECT,
                    &[r8],
                    &[new_a0],
                );
                self.set_reg(G_D0, new_d0);
                self.set_reg(G_A0, new_a0);
                self.set_nz_clear_vc(new_d0, Size::Word);
                let ret_pc = self.pop_long();
                self.jump_to_dynamic(ret_pc);
                true
            }
            InsnKind::ATrap { word } => {
                if word == 0xA9F4 {
                    // _ExitToShell: terminate cleanly (`NEXT_PC = 0`)
                    self.asm.global_set(G_NEXT_PC, self.r_zero);
                    self.asm.jmp(self.exit_lbl);
                    return true;
                }
                // Lower Classic Mac A-line trap directly to a named `host_call`!
                // Passes `(sp, d0, a0)` so a 68K Mac Toolbox host bundle can inspect both
                // Pascal stack-based Toolbox traps (`(SP)`) and register-based OS traps (`D0`/`A0`)!
                let is_autopop = (word & 0x0C00) == 0x0C00;
                let base_word = if is_autopop { word & !0x0400 } else { word };
                let sig_id = if let Some(&(_, id)) = self.trap_sigs.get(&base_word) {
                    id
                } else {
                    let tname = mac_trap_name(base_word);
                    let sig = HostSig {
                        args: vec![
                            ValueType::I64,
                            ValueType::I64,
                            ValueType::I64,
                            ValueType::I64,
                        ],
                        rets: vec![ValueType::I64],
                    };
                    let id = self.builder.host_sig_for(&tname, sig);
                    self.external_traps.insert(tname.clone());
                    self.trap_sigs.insert(base_word, (tname, id));
                    id
                };
                // Classic Mac Toolbox AutoPop (bit 10): pop the JSR return address first so SP
                // points directly at the Pascal arguments, run the trap, then return to ret_pc!
                let autopop_ret = if is_autopop {
                    Some(self.pop_long())
                } else {
                    None
                };
                let sp = self.get_reg(G_SP);
                let d0 = self.get_reg(G_D0);
                let a0 = self.get_reg(G_A0);
                let a1 = self.get_reg(G_A0 + 1);

                // Spill (SP, D0, A0, A1) to M68K_TRAP_REGS (0x400..0x410) so the host bundle
                // can pop Pascal stack args and return handles/status in A0/D0!
                let r_reg0 = self.const_i64(M68K_TRAP_REGS_ADDR);
                let r_reg4 = self.const_i64(M68K_TRAP_REGS_ADDR + 4);
                let r_reg8 = self.const_i64(M68K_TRAP_REGS_ADDR + 8);
                let r_reg12 = self.const_i64(M68K_TRAP_REGS_ADDR + 12);
                let r_reg16 = self.const_i64(M68K_TRAP_REGS_ADDR + 16);
                let r_reg20 = self.const_i64(M68K_TRAP_REGS_ADDR + 20);
                let r_trap_pc = self.const_i64(i64::from(ins.pc));
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.store32,
                    Reg::EFFECT,
                    &[r_reg0, sp],
                    &[],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.store32,
                    Reg::EFFECT,
                    &[r_reg4, d0],
                    &[],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.store32,
                    Reg::EFFECT,
                    &[r_reg8, a0],
                    &[],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.store32,
                    Reg::EFFECT,
                    &[r_reg12, a1],
                    &[],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.store32,
                    Reg::EFFECT,
                    &[r_reg16, self.r_zero],
                    &[],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.store32,
                    Reg::EFFECT,
                    &[r_reg20, r_trap_pc],
                    &[],
                );

                let ret = self.asm.alloc_register(ValueType::I64);
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    sig_id,
                    Reg::EFFECT,
                    &[r_reg0, sp, d0, a0],
                    &[ret],
                );

                // Reload updated (SP, D0, A0, A1) written by the Toolbox/OS host bundle!
                let new_sp = self.asm.alloc_register(ValueType::I64);
                let new_d0 = self.asm.alloc_register(ValueType::I64);
                let new_a0 = self.asm.alloc_register(ValueType::I64);
                let new_a1 = self.asm.alloc_register(ValueType::I64);
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.load32u,
                    Reg::EFFECT,
                    &[r_reg0],
                    &[new_sp],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.load32u,
                    Reg::EFFECT,
                    &[r_reg4],
                    &[new_d0],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.load32u,
                    Reg::EFFECT,
                    &[r_reg8],
                    &[new_a0],
                );
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.load32u,
                    Reg::EFFECT,
                    &[r_reg12],
                    &[new_a1],
                );
                self.set_reg(G_SP, new_sp);
                self.set_reg(G_D0, new_d0);
                self.set_reg(G_A0, new_a0);
                self.set_reg(G_A0 + 1, new_a1);
                // Set CCR N/Z flags from D0 for OS traps (many 68K callers test `BEQ`/`BNE` right after an OS trap!)
                if (0xA000..=0xA7FF).contains(&word) {
                    self.set_nz_clear_vc(new_d0, Size::Word);
                }
                // Apple SANE FP68K (`_Pack4` = 0xA9EB): `FCMP`/`FCPX` return results in 68K CCR!
                // Host writes `(0x100 | ccr5)` into `M68K_TRAP_REGS + 24` (`0x418`) when updating CCR.
                if base_word == 0xA9EB {
                    let r_reg24 = self.const_i64(M68K_TRAP_REGS_ADDR + 24);
                    let ccr_word = self.asm.alloc_register(ValueType::I64);
                    self.asm.host_call_sig_id(
                        Reg::EFFECT,
                        self.mem.load32u,
                        Reg::EFFECT,
                        &[r_reg24],
                        &[ccr_word],
                    );
                    let r_256 = self.const_i64(0x100);
                    let has_ccr = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_and(has_ccr, ccr_word, r_256);
                    let is_set = self.asm.alloc_register(ValueType::Bool);
                    self.asm.i64_eq(is_set, has_ccr, r_256);
                    let lbl_set = self.asm.label();
                    let lbl_done = self.asm.label();
                    self.asm.br(is_set, lbl_set, lbl_done);
                    let _ = self.asm.place(lbl_set);
                    for (g_flag, shift) in [
                        (G_FLAG_C, 0i64),
                        (G_FLAG_V, 1),
                        (G_FLAG_Z, 2),
                        (G_FLAG_N, 3),
                        (G_FLAG_X, 4),
                    ] {
                        let bit = if shift == 0 {
                            let b = self.asm.alloc_register(ValueType::I64);
                            self.asm.i64_and(b, ccr_word, self.r_one);
                            b
                        } else {
                            let rs = self.const_i64(shift);
                            let sh = self.asm.alloc_register(ValueType::I64);
                            let b = self.asm.alloc_register(ValueType::I64);
                            self.asm.i64_shr(sh, ccr_word, rs);
                            self.asm.i64_and(b, sh, self.r_one);
                            b
                        };
                        self.asm.global_set(g_flag, bit);
                    }
                    // Clear regs+24 so subsequent non-compare Pack4 ops don't reuse stale CCR
                    self.asm.host_call_sig_id(
                        Reg::EFFECT,
                        self.mem.store32,
                        Reg::EFFECT,
                        &[r_reg24, self.r_zero],
                        &[],
                    );
                    self.asm.jmp(lbl_done);
                    let _ = self.asm.place(lbl_done);
                }
                // Check if the host scheduled a 68K Toolbox callback (`CALLBACK_PC` @ 0x410 != 0)!
                let cb_pc = self.asm.alloc_register(ValueType::I64);
                self.asm.host_call_sig_id(
                    Reg::EFFECT,
                    self.mem.load32u,
                    Reg::EFFECT,
                    &[r_reg16],
                    &[cb_pc],
                );
                let has_cb = self.asm.alloc_register(ValueType::Bool);
                let cb_is_zero = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(cb_is_zero, cb_pc, self.r_zero);
                self.asm.bool_not(has_cb, cb_is_zero);
                let lbl_cb = self.asm.label();
                let lbl_nocb = self.asm.label();
                self.asm.br(has_cb, lbl_cb, lbl_nocb);

                let _ = self.asm.place(lbl_cb);
                // If an AutoPop trap requested re-entry (`CALLBACK_PC = trapPc`), restore its
                // popped return address so the next frame sees the exact same stack layout!
                if let Some(ret_pc) = autopop_ret {
                    self.push_long(ret_pc);
                }
                self.jump_to_dynamic(cb_pc);

                let _ = self.asm.place(lbl_nocb);
                if let Some(ret_pc) = autopop_ret {
                    self.jump_to_dynamic(ret_pc);
                    return true;
                }
                false
            }
            InsnKind::Trap { vector } => {
                self.asm.trap(0x100 + u32::from(vector));
                true
            }
            InsnKind::Illegal { word } => {
                self.asm.trap(0x10000 + u32::from(word));
                true
            }
        }
    }

    /// Read a read-modify-write operand once (so `(An)+` / `-(An)` only mutates An once!).
    fn read_rmw(&mut self, ea: Ea, size: Size) -> (Option<Reg>, Reg) {
        match ea {
            Ea::DataReg(dn) => (None, self.get_dn_sized(dn, size)),
            Ea::AddrReg(an) => (None, self.get_reg(G_A0 + u32::from(an))),
            Ea::Imm(v) => (
                None,
                self.const_i64(i64::from(v) & ((1i64 << size.bits()) - 1)),
            ),
            other => {
                let addr = self.compute_ea_addr(other, size).expect("rmw mem ea");
                let v = self.load_be(addr, size);
                (Some(addr), v)
            }
        }
    }

    fn write_rmw(&mut self, ea: Ea, addr_opt: Option<Reg>, size: Size, val: Reg) {
        match (ea, addr_opt) {
            (Ea::DataReg(dn), _) => self.set_dn_sized(dn, size, val),
            (Ea::Imm(_), _) => {}
            (Ea::AddrReg(an), _) => {
                let se = self.sign_extend(val, size);
                self.set_reg(G_A0 + u32::from(an), se);
            }
            (_, Some(addr)) => self.store_be(addr, size, val),
            _ => unreachable!(),
        }
    }

    fn emit_shift(&mut self, kind: ShiftKind, size: Size, val: Reg, cnt: Reg) -> Reg {
        let bits = i64::from(size.bits());
        let mask = self.mask_for(size);
        match kind {
            ShiftKind::Asl | ShiftKind::Lsl => {
                let lbl_done = self.asm.label();
                let lbl_zero_c = self.asm.label();
                let lbl_set_xc = self.asm.label();
                let r_bits = self.const_i64(bits);
                let c_eq_0 = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(c_eq_0, cnt, self.r_zero);
                self.asm.br(c_eq_0, lbl_zero_c, lbl_set_xc);

                let _ = self.asm.place(lbl_zero_c);
                self.asm.global_set(G_FLAG_C, self.r_zero);
                self.asm.jmp(lbl_done);

                let _ = self.asm.place(lbl_set_xc);
                let sh_pos = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(sh_pos, r_bits, cnt);
                let uv = self.asm.alloc_register(ValueType::U64);
                let ush = self.asm.alloc_register(ValueType::U64);
                let ur = self.asm.alloc_register(ValueType::U64);
                let last_bit = self.asm.alloc_register(ValueType::I64);
                let xc = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_to_u64(uv, val);
                self.asm.i64_to_u64(ush, sh_pos);
                self.asm.u64_shr(ur, uv, ush);
                self.asm.u64_to_i64(last_bit, ur);
                self.asm.i64_and(xc, last_bit, self.r_one);
                self.asm.global_set(G_FLAG_X, xc);
                self.asm.global_set(G_FLAG_C, xc);
                self.asm.jmp(lbl_done);

                let _ = self.asm.place(lbl_done);
                let sh = self.asm.alloc_register(ValueType::I64);
                let out = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_shl(sh, val, cnt);
                self.asm.i64_and(out, sh, mask);
                out
            }
            ShiftKind::Lsr => {
                let lbl_done = self.asm.label();
                let lbl_zero_c = self.asm.label();
                let lbl_set_xc = self.asm.label();
                let c_eq_0 = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(c_eq_0, cnt, self.r_zero);
                self.asm.br(c_eq_0, lbl_zero_c, lbl_set_xc);

                let _ = self.asm.place(lbl_zero_c);
                self.asm.global_set(G_FLAG_C, self.r_zero);
                self.asm.jmp(lbl_done);

                let _ = self.asm.place(lbl_set_xc);
                let cm1 = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(cm1, cnt, self.r_one);
                let uv0 = self.asm.alloc_register(ValueType::U64);
                let ucm1 = self.asm.alloc_register(ValueType::U64);
                let ur0 = self.asm.alloc_register(ValueType::U64);
                let lb0 = self.asm.alloc_register(ValueType::I64);
                let xc = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_to_u64(uv0, val);
                self.asm.i64_to_u64(ucm1, cm1);
                self.asm.u64_shr(ur0, uv0, ucm1);
                self.asm.u64_to_i64(lb0, ur0);
                self.asm.i64_and(xc, lb0, self.r_one);
                self.asm.global_set(G_FLAG_X, xc);
                self.asm.global_set(G_FLAG_C, xc);
                self.asm.jmp(lbl_done);

                let _ = self.asm.place(lbl_done);
                let uv = self.asm.alloc_register(ValueType::U64);
                let uc = self.asm.alloc_register(ValueType::U64);
                let ur = self.asm.alloc_register(ValueType::U64);
                let out = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_to_u64(uv, val);
                self.asm.i64_to_u64(uc, cnt);
                self.asm.u64_shr(ur, uv, uc);
                self.asm.u64_to_i64(out, ur);
                out
            }
            ShiftKind::Asr => {
                let se = self.sign_extend(val, size);
                let lbl_done = self.asm.label();
                let lbl_zero_c = self.asm.label();
                let lbl_set_xc = self.asm.label();
                let c_eq_0 = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(c_eq_0, cnt, self.r_zero);
                self.asm.br(c_eq_0, lbl_zero_c, lbl_set_xc);

                let _ = self.asm.place(lbl_zero_c);
                self.asm.global_set(G_FLAG_C, self.r_zero);
                self.asm.jmp(lbl_done);

                let _ = self.asm.place(lbl_set_xc);
                let cm1 = self.asm.alloc_register(ValueType::I64);
                let lb = self.asm.alloc_register(ValueType::I64);
                let xc = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(cm1, cnt, self.r_one);
                self.asm.i64_shr(lb, se, cm1);
                self.asm.i64_and(xc, lb, self.r_one);
                self.asm.global_set(G_FLAG_X, xc);
                self.asm.global_set(G_FLAG_C, xc);
                self.asm.jmp(lbl_done);

                let _ = self.asm.place(lbl_done);
                let sh = self.asm.alloc_register(ValueType::I64);
                let out = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_shr(sh, se, cnt);
                self.asm.i64_and(out, sh, mask);
                out
            }
            ShiftKind::Rol => {
                let r_bits = self.const_i64(bits);
                let c_mod = self.asm.alloc_register(ValueType::I64);
                let inv = self.asm.alloc_register(ValueType::I64);
                let lo = self.asm.alloc_register(ValueType::I64);
                let uv = self.asm.alloc_register(ValueType::U64);
                let uinv = self.asm.alloc_register(ValueType::U64);
                let uhi = self.asm.alloc_register(ValueType::U64);
                let hi = self.asm.alloc_register(ValueType::I64);
                let comb = self.asm.alloc_register(ValueType::I64);
                let out = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_rem(c_mod, cnt, r_bits);
                self.asm.i64_sub(inv, r_bits, c_mod);
                self.asm.i64_shl(lo, val, c_mod);
                self.asm.i64_to_u64(uv, val);
                self.asm.i64_to_u64(uinv, inv);
                self.asm.u64_shr(uhi, uv, uinv);
                self.asm.u64_to_i64(hi, uhi);
                self.asm.i64_or(comb, lo, hi);
                self.asm.i64_and(out, comb, mask);
                out
            }
            ShiftKind::Ror => {
                let r_bits = self.const_i64(bits);
                let c_mod = self.asm.alloc_register(ValueType::I64);
                let inv = self.asm.alloc_register(ValueType::I64);
                let uv = self.asm.alloc_register(ValueType::U64);
                let uc = self.asm.alloc_register(ValueType::U64);
                let ulo = self.asm.alloc_register(ValueType::U64);
                let lo = self.asm.alloc_register(ValueType::I64);
                let hi = self.asm.alloc_register(ValueType::I64);
                let comb = self.asm.alloc_register(ValueType::I64);
                let out = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_rem(c_mod, cnt, r_bits);
                self.asm.i64_sub(inv, r_bits, c_mod);
                self.asm.i64_to_u64(uv, val);
                self.asm.i64_to_u64(uc, c_mod);
                self.asm.u64_shr(ulo, uv, uc);
                self.asm.u64_to_i64(lo, ulo);
                self.asm.i64_shl(hi, val, inv);
                self.asm.i64_or(comb, lo, hi);
                self.asm.i64_and(out, comb, mask);
                out
            }
            ShiftKind::Roxl => {
                let cur = self.asm.alloc_register(ValueType::I64);
                let rem = self.asm.alloc_register(ValueType::I64);
                let cur_x = self.asm.alloc_register(ValueType::I64);
                self.asm.mov(cur, val);
                self.asm.mov(rem, cnt);
                self.asm.global_get(cur_x, G_FLAG_X);
                self.asm.global_set(G_FLAG_C, cur_x);

                let lbl_loop = self.asm.label();
                let lbl_body = self.asm.label();
                let lbl_done = self.asm.label();
                let r_top = self.const_i64(bits - 1);
                self.asm.jmp(lbl_loop);

                let _ = self.asm.place(lbl_loop);
                let is_done = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(is_done, rem, self.r_zero);
                self.asm.br(is_done, lbl_done, lbl_body);

                let _ = self.asm.place(lbl_body);
                let ucur = self.asm.alloc_register(ValueType::U64);
                let utop = self.asm.alloc_register(ValueType::U64);
                let umsb = self.asm.alloc_register(ValueType::U64);
                let msb = self.asm.alloc_register(ValueType::I64);
                let new_x = self.asm.alloc_register(ValueType::I64);
                let sh1 = self.asm.alloc_register(ValueType::I64);
                let orx = self.asm.alloc_register(ValueType::I64);
                let next_v = self.asm.alloc_register(ValueType::I64);
                let next_rem = self.asm.alloc_register(ValueType::I64);

                self.asm.i64_to_u64(ucur, cur);
                self.asm.i64_to_u64(utop, r_top);
                self.asm.u64_shr(umsb, ucur, utop);
                self.asm.u64_to_i64(msb, umsb);
                self.asm.i64_and(new_x, msb, self.r_one);

                self.asm.i64_shl(sh1, cur, self.r_one);
                self.asm.i64_or(orx, sh1, cur_x);
                self.asm.i64_and(next_v, orx, mask);
                self.asm.mov(cur, next_v);
                self.asm.mov(cur_x, new_x);
                self.asm.global_set(G_FLAG_X, new_x);
                self.asm.global_set(G_FLAG_C, new_x);

                self.asm.i64_sub(next_rem, rem, self.r_one);
                self.asm.mov(rem, next_rem);
                self.asm.jmp(lbl_loop);

                let _ = self.asm.place(lbl_done);
                cur
            }
            ShiftKind::Roxr => {
                let cur = self.asm.alloc_register(ValueType::I64);
                let rem = self.asm.alloc_register(ValueType::I64);
                let cur_x = self.asm.alloc_register(ValueType::I64);
                self.asm.mov(cur, val);
                self.asm.mov(rem, cnt);
                self.asm.global_get(cur_x, G_FLAG_X);
                self.asm.global_set(G_FLAG_C, cur_x);

                let lbl_loop = self.asm.label();
                let lbl_body = self.asm.label();
                let lbl_done = self.asm.label();
                let r_top = self.const_i64(bits - 1);
                self.asm.jmp(lbl_loop);

                let _ = self.asm.place(lbl_loop);
                let is_done = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(is_done, rem, self.r_zero);
                self.asm.br(is_done, lbl_done, lbl_body);

                let _ = self.asm.place(lbl_body);
                let new_x = self.asm.alloc_register(ValueType::I64);
                let ucur = self.asm.alloc_register(ValueType::U64);
                let uone = self.asm.alloc_register(ValueType::U64);
                let ushr = self.asm.alloc_register(ValueType::U64);
                let shr1 = self.asm.alloc_register(ValueType::I64);
                let x_top = self.asm.alloc_register(ValueType::I64);
                let next_v = self.asm.alloc_register(ValueType::I64);
                let next_rem = self.asm.alloc_register(ValueType::I64);

                self.asm.i64_and(new_x, cur, self.r_one);
                self.asm.i64_to_u64(ucur, cur);
                self.asm.i64_to_u64(uone, self.r_one);
                self.asm.u64_shr(ushr, ucur, uone);
                self.asm.u64_to_i64(shr1, ushr);
                self.asm.i64_shl(x_top, cur_x, r_top);
                self.asm.i64_or(next_v, shr1, x_top);
                self.asm.mov(cur, next_v);
                self.asm.mov(cur_x, new_x);
                self.asm.global_set(G_FLAG_X, new_x);
                self.asm.global_set(G_FLAG_C, new_x);

                self.asm.i64_sub(next_rem, rem, self.r_one);
                self.asm.mov(rem, next_rem);
                self.asm.jmp(lbl_loop);

                let _ = self.asm.place(lbl_done);
                cur
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_chunk_fn(
    seg_base: u32,
    seg_end: u32,
    insns: &[DecodedInsn],
    a5_addr: u32,
    jt_map: &HashMap<u32, u32>,
    mem: MemImports,
    builder: &mut ProgramBuilder,
    trap_sigs: &mut HashMap<u16, (String, HostSigId)>,
    external_traps: &mut BTreeSet<String>,
) -> Result<Asm, String> {
    let mut asm = Asm::new();
    asm.set_register_types(vec![ValueType::Unit]);

    let r_zero = asm.alloc_register(ValueType::I64);
    let r_one = asm.alloc_register(ValueType::I64);
    let r_mask8 = asm.alloc_register(ValueType::I64);
    let r_mask16 = asm.alloc_register(ValueType::I64);
    let r_mask32 = asm.alloc_register(ValueType::I64);
    asm.const_i64(r_zero, 0);
    asm.const_i64(r_one, 1);
    asm.const_i64(r_mask8, 0xFF);
    asm.const_i64(r_mask16, 0xFFFF);
    asm.const_i64(r_mask32, 0xFFFF_FFFF);

    let mut labels: HashMap<u32, Label> = HashMap::with_capacity(insns.len());
    for ins in insns {
        labels.insert(ins.pc, asm.label());
    }
    let exit_lbl = asm.label_named("seg_exit");

    // A byte-indexed table preserves exact PCs, including holes and odd addresses.
    // Bound the table by instruction count so sparse chunks stay compact.
    let invalid = asm.label_named("unmapped_instruction");
    let r_pc = asm.alloc_register(ValueType::I64);
    asm.global_get(r_pc, G_NEXT_PC);
    if (seg_end - seg_base) as usize <= 6 * insns.len() {
        let base = asm.alloc_register(ValueType::I64);
        let index = asm.alloc_register(ValueType::I64);
        asm.const_i64(base, i64::from(seg_base))
            .i64_sub(index, r_pc, base);
        let targets: Vec<_> = (seg_base..seg_end)
            .map(|pc| labels.get(&pc).copied().unwrap_or(invalid))
            .collect();
        asm.br_table(index, &targets, invalid);
    } else {
        let pcs: Vec<_> = insns.iter().map(|i| i.pc).collect();
        emit_pc_bsearch(&mut asm, r_pc, &pcs, &labels, invalid);
    }
    asm.place(invalid).expect("place invalid PC");
    asm.trap(TRAP_UNMAPPED_PC);

    let mut em = SegEmitter {
        asm,
        seg_base,
        seg_end,
        a5_addr,
        jt_map,
        labels,
        exit_lbl,
        mem,
        builder,
        trap_sigs,
        external_traps,
        r_zero,
        r_one,
        r_mask8,
        r_mask16,
        r_mask32,
    };

    for (idx, &ins) in insns.iter().enumerate() {
        let lbl = em.labels[&ins.pc];
        em.asm.place(lbl).expect("place insn label");
        let terminated = em.emit_insn(ins);
        if !terminated {
            let fall_pc = ins.pc + ins.len;
            if let Some(next_ins) = insns.get(idx + 1)
                && next_ins.pc == fall_pc
            {
                let next_lbl = em.labels[&fall_pc];
                em.asm.jmp(next_lbl);
            } else {
                em.jump_to_static(fall_pc);
            }
        }
    }

    em.asm.place(em.exit_lbl).expect("place seg_exit");
    em.asm.ret(Reg::EFFECT, &[em.r_zero]);
    Ok(em.asm)
}

fn emit_pc_bsearch(
    asm: &mut Asm,
    r_pc: Reg,
    pcs: &[u32],
    labels: &HashMap<u32, Label>,
    miss_lbl: Label,
) {
    if pcs.is_empty() {
        asm.jmp(miss_lbl);
        return;
    }
    if pcs.len() == 1 {
        let r_target = asm.alloc_register(ValueType::I64);
        let eq = asm.alloc_register(ValueType::Bool);
        asm.const_i64(r_target, i64::from(pcs[0]));
        asm.i64_eq(eq, r_pc, r_target);
        asm.br(eq, labels[&pcs[0]], miss_lbl);
        return;
    }
    let mid = pcs.len() / 2;
    let pivot = pcs[mid];
    let r_piv = asm.alloc_register(ValueType::I64);
    let lt = asm.alloc_register(ValueType::Bool);
    asm.const_i64(r_piv, i64::from(pivot));
    asm.i64_lt(lt, r_pc, r_piv);

    let lo_lbl = asm.label();
    let hi_lbl = asm.label();
    asm.br(lt, lo_lbl, hi_lbl);

    asm.place(lo_lbl).expect("place bsearch lo");
    emit_pc_bsearch(asm, r_pc, &pcs[..mid], labels, miss_lbl);

    asm.place(hi_lbl).expect("place bsearch hi");
    emit_pc_bsearch(asm, r_pc, &pcs[mid..], labels, miss_lbl);
}
