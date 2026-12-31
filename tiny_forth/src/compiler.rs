//! Compiles a Forth-2012 Core subset directly to verified `execution_tape` bytecode
//! with exact `SourceMap` spans.
//!
//! Architecture:
//! - Every Forth cell is a 64-bit signed integer (`ValueType::I64`), matching
//!   modern 64-bit Forth-2012 (`TRUE = -1`, `FALSE = 0`, 8-byte `CELLS`).
//! - Every colon definition (`: NAME ... ;`) compiles to its own `execution_tape`
//!   function (`FuncId`), and the top-level script compiles to `FuncId(0)` (`main`)!
//!   Calling a user word or `RECURSE` emits a native `execution_tape` `call`!
//! - Data stack (`f.push` / `f.pop` / stack ops), return stack (`>R`, `R>`, `R@`),
//!   DO/LOOP frame stack (`I`, `J`, `UNLOOP`, `LEAVE`), and linear byte/cell memory
//!   (`@`, `!`, `C@`, `C!`, `HERE`, `ALLOT`, `,`, `VARIABLE`, `S"`, `TYPE`) live on
//!   the host behind narrow typed ABI calls, while all arithmetic, bitwise logic,
//!   comparisons, and control-flow branches execute natively as verified `execution_tape`
//!   SSA instructions!

use crate::ast::{ForthProgram, Node, NodeKind, TopItem};
use execution_tape::asm::{Asm, FunctionSig, Label, ModuleBuilder, Reg};
use execution_tape::host::HostSig;
use execution_tape::module::{HostSigId, Module, Pc, ValueType};
use execution_tape::source::{SourceDocument, SourceId, SourceLimits, SourceMap, SourceMapping};
use execution_tape::trace::CodeLocation;
use execution_tape::value::FuncId;
use execution_tape::verifier::VerifiedModule;
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

/// Host ABI symbols used by compiled Forth tapes.
pub const SYM_PUSH: &str = "f.push";
pub const SYM_POP: &str = "f.pop";
pub const SYM_DUP: &str = "f.dup";
pub const SYM_QDUP: &str = "f.qdup";
pub const SYM_DROP: &str = "f.drop";
pub const SYM_SWAP: &str = "f.swap";
pub const SYM_OVER: &str = "f.over";
pub const SYM_ROT: &str = "f.rot";
pub const SYM_NIP: &str = "f.nip";
pub const SYM_TUCK: &str = "f.tuck";
pub const SYM_PICK: &str = "f.pick";
pub const SYM_2DUP: &str = "f.2dup";
pub const SYM_2DROP: &str = "f.2drop";
pub const SYM_2SWAP: &str = "f.2swap";
pub const SYM_2OVER: &str = "f.2over";
pub const SYM_DEPTH: &str = "f.depth";

pub const SYM_TO_R: &str = "f.to_r";
pub const SYM_FROM_R: &str = "f.from_r";
pub const SYM_R_FETCH: &str = "f.r_fetch";

pub const SYM_DO_PUSH: &str = "f.do_push";
pub const SYM_DO_STEP: &str = "f.do_step";
pub const SYM_DO_I: &str = "f.do_i";
pub const SYM_DO_J: &str = "f.do_j";
pub const SYM_DO_UNLOOP: &str = "f.do_unloop";

pub const SYM_FETCH: &str = "f.fetch";
pub const SYM_STORE: &str = "f.store";
pub const SYM_CFETCH: &str = "f.cfetch";
pub const SYM_CSTORE: &str = "f.cstore";
pub const SYM_HERE: &str = "f.here";
pub const SYM_ALLOT: &str = "f.allot";
pub const SYM_COMMA: &str = "f.comma";
pub const SYM_ALLOC_VAR: &str = "f.alloc_var";
pub const SYM_ALLOC_STR: &str = "f.alloc_str";
pub const SYM_C_COMMA: &str = "f.c_comma";
pub const SYM_ALIGN: &str = "f.align";
pub const SYM_FILL: &str = "f.fill";
pub const SYM_MOVE: &str = "f.move";
pub const SYM_M_STAR: &str = "f.m_star";
pub const SYM_UM_STAR: &str = "f.um_star";
pub const SYM_FM_DIV_MOD: &str = "f.fm_div_mod";
pub const SYM_SM_DIV_REM: &str = "f.sm_div_rem";
pub const SYM_UM_DIV_MOD: &str = "f.um_div_mod";
pub const SYM_STAR_SLASH: &str = "f.star_slash";
pub const SYM_STAR_SLASH_MOD: &str = "f.star_slash_mod";

pub const SYM_DOT: &str = "f.dot";
pub const SYM_UDOT: &str = "f.udot";
pub const SYM_DOT_S: &str = "f.dot_s";
pub const SYM_EMIT: &str = "f.emit";
pub const SYM_CR: &str = "f.cr";
pub const SYM_PRINT_STR: &str = "f.print_str";
pub const SYM_TYPE: &str = "f.type";
pub const SYM_KEY: &str = "f.key";
pub const SYM_SET_BASE: &str = "f.set_base";
pub const SYM_ABORT: &str = "f.abort";
pub const SYM_BASE_ADDR: &str = "f.base_addr";
pub const SYM_PIC_START: &str = "f.pic_start";
pub const SYM_PIC_HOLD: &str = "f.pic_hold";
pub const SYM_PIC_SIGN: &str = "f.pic_sign";
pub const SYM_PIC_DIG: &str = "f.pic_dig";
pub const SYM_PIC_DIGS: &str = "f.pic_digs";
pub const SYM_PIC_END: &str = "f.pic_end";
pub const SYM_TO_NUMBER: &str = "f.to_number";
pub const SYM_ACCEPT: &str = "f.accept";
pub const SYM_STATE_ADDR: &str = "f.state_addr";
pub const SYM_SET_STATE: &str = "f.set_state";
pub const SYM_REG_WORD: &str = "f.reg_word";
pub const SYM_FIND: &str = "f.find";

/// Trap code raised by `ABORT`.
pub const TRAP_ABORT: u32 = 1;

/// Size of a Forth cell in bytes (64-bit).
pub const CELL_BYTES: i64 = 8;

type SpanMappings = Vec<(Pc, Range<usize>)>;

#[derive(Debug)]
pub struct CompileError {
    pub message: String,
    pub range: Option<Range<usize>>,
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(r) = &self.range {
            write!(
                f,
                "compile error at bytes {}..{}: {}",
                r.start, r.end, self.message
            )
        } else {
            unreachable!("every CompileError carries a source span")
        }
    }
}

impl std::error::Error for CompileError {}

/// A compiled and statically verified Forth tape + its exact source map.
pub struct CompiledForth {
    pub program: Module,
    pub verified: VerifiedModule,
    pub source_map: SourceMap,
}

#[derive(Clone, Copy)]
struct HostImports {
    push: HostSigId,
    pop: HostSigId,
    dup: HostSigId,
    qdup: HostSigId,
    drop: HostSigId,
    swap: HostSigId,
    over: HostSigId,
    rot: HostSigId,
    nip: HostSigId,
    tuck: HostSigId,
    pick: HostSigId,
    two_dup: HostSigId,
    two_drop: HostSigId,
    two_swap: HostSigId,
    two_over: HostSigId,
    depth: HostSigId,
    to_r: HostSigId,
    from_r: HostSigId,
    r_fetch: HostSigId,
    do_push: HostSigId,
    do_step: HostSigId,
    do_i: HostSigId,
    do_j: HostSigId,
    do_unloop: HostSigId,
    fetch: HostSigId,
    store: HostSigId,
    cfetch: HostSigId,
    cstore: HostSigId,
    here: HostSigId,
    allot: HostSigId,
    comma: HostSigId,
    alloc_var: HostSigId,
    alloc_str: HostSigId,
    c_comma: HostSigId,
    align: HostSigId,
    fill: HostSigId,
    mem_move: HostSigId,
    m_star: HostSigId,
    um_star: HostSigId,
    fm_div_mod: HostSigId,
    sm_div_rem: HostSigId,
    um_div_mod: HostSigId,
    star_slash: HostSigId,
    star_slash_mod: HostSigId,
    dot: HostSigId,
    udot: HostSigId,
    dot_s: HostSigId,
    emit: HostSigId,
    cr: HostSigId,
    print_str: HostSigId,
    type_str: HostSigId,
    key: HostSigId,
    set_base: HostSigId,
    abort: HostSigId,
    base_addr: HostSigId,
    pic_start: HostSigId,
    pic_hold: HostSigId,
    pic_sign: HostSigId,
    pic_dig: HostSigId,
    pic_digs: HostSigId,
    pic_end: HostSigId,
    to_number: HostSigId,
    accept: HostSigId,
    state_addr: HostSigId,
    set_state: HostSigId,
    reg_word: HostSigId,
    find: HostSigId,
}

/// Dictionary entry visible during compilation.
#[derive(Clone, Debug)]
enum WordEntry {
    /// Compiled colon definition -> `execution_tape` `FuncId` + immediate metadata.
    Colon {
        fid: FuncId,
        immediate: bool,
        body: Vec<Node>,
        def_dict: Arc<HashMap<String, WordEntry>>,
    },
    /// `VARIABLE` / `CREATE` -> VM global index storing its memory address (`I64`).
    Variable(u32),
    /// `CONSTANT` -> VM global index storing its immutable value (`I64`).
    Constant(u32),
}

struct FunctionEmitter<'a> {
    builder: &'a mut ModuleBuilder,
    imports: HostImports,
    asm: Asm,
    current_func: Option<FuncId>,
    entry_label: Option<Label>,
    execute_fid: FuncId,
    /// Stack of active `DO ... LOOP` exit labels for `LEAVE`.
    do_exit_labels: Vec<Label>,
    /// Active compile-time numeric radix (10 for DECIMAL, 16 for HEX).
    base: u32,
    /// Recorded `(pc, byte_range)` pairs within this function.
    ranges: SpanMappings,
    r_zero: Reg,
    r_one: Reg,
    r_neg_one: Reg,
}

impl<'a> FunctionEmitter<'a> {
    fn new(
        builder: &'a mut ModuleBuilder,
        imports: HostImports,
        current_func: Option<FuncId>,
        execute_fid: FuncId,
        base: u32,
    ) -> Self {
        let mut asm = Asm::new();
        asm.set_register_types(vec![ValueType::Unit]);
        let r_zero = asm.alloc_register(ValueType::I64);
        let r_one = asm.alloc_register(ValueType::I64);
        let r_neg_one = asm.alloc_register(ValueType::I64);
        asm.const_i64(r_zero, 0);
        asm.const_i64(r_one, 1);
        asm.const_i64(r_neg_one, -1);
        let entry_label = current_func.map(|_| {
            let lbl = asm.label();
            asm.jmp(lbl);
            asm.place(lbl)
                .expect("colon entry label placement succeeds");
            lbl
        });
        Self {
            builder,
            imports,
            asm,
            current_func,
            entry_label,
            execute_fid,
            do_exit_labels: Vec::new(),
            base,
            ranges: Vec::new(),
            r_zero,
            r_one,
            r_neg_one,
        }
    }

    fn note_span(&mut self, range: &Range<usize>) {
        let pc = self.asm.pc();
        if let Some(last) = self.ranges.last_mut()
            && last.0 == pc
        {
            last.1 = range.clone();
            return;
        }
        self.ranges.push((pc, range.clone()));
    }

    fn call_void(&mut self, sym: HostSigId, args: &[Reg]) {
        self.asm.host_call(Reg::EFFECT, sym, Reg::EFFECT, args, &[]);
    }

    fn push_reg(&mut self, r: Reg) {
        self.call_void(self.imports.push, &[r]);
    }

    fn push_const(&mut self, val: i64) {
        let r = self.asm.alloc_register(ValueType::I64);
        self.asm.const_i64(r, val);
        self.push_reg(r);
    }

    fn pop_reg(&mut self) -> Reg {
        let r = self.asm.alloc_register(ValueType::I64);
        self.asm
            .host_call(Reg::EFFECT, self.imports.pop, Reg::EFFECT, &[], &[r]);
        r
    }

    /// Convert a `Bool` register to a Forth-2012 flag (`-1` for true, `0` for false) and push it.
    fn push_flag(&mut self, cond: Reg) {
        let out = self.asm.alloc_register(ValueType::I64);
        self.asm.select(out, cond, self.r_neg_one, self.r_zero);
        self.push_reg(out);
    }

    fn emit_nodes(
        &mut self,
        nodes: &[Node],
        dict: &HashMap<String, WordEntry>,
        in_tail: bool,
    ) -> Result<(), CompileError> {
        let len = nodes.len();
        for (i, node) in nodes.iter().enumerate() {
            let next_is_exit =
                i + 1 < len && matches!(&nodes[i + 1].kind, NodeKind::Word(w) if w == "EXIT");
            let node_tail = (in_tail && i + 1 == len) || next_is_exit;
            self.emit_node(node, dict, node_tail)?;
        }
        Ok(())
    }

    fn emit_node(
        &mut self,
        node: &Node,
        dict: &HashMap<String, WordEntry>,
        in_tail: bool,
    ) -> Result<(), CompileError> {
        self.note_span(&node.range);
        match &node.kind {
            NodeKind::Number(n) => {
                self.push_const(*n);
                Ok(())
            }
            NodeKind::DotQuote(s) => {
                let cid = self.builder.const_str(s);
                let r = self.asm.alloc_register(ValueType::Str);
                self.asm.const_pool(r, cid);
                self.call_void(self.imports.print_str, &[r]);
                Ok(())
            }
            NodeKind::SQuote(s) => {
                let cid = self.builder.const_str(s);
                let r = self.asm.alloc_register(ValueType::Str);
                let addr = self.asm.alloc_register(ValueType::I64);
                let len = self.asm.alloc_register(ValueType::I64);
                self.asm.const_pool(r, cid);
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.alloc_str,
                    Reg::EFFECT,
                    &[r],
                    &[addr, len],
                );
                self.push_reg(addr);
                self.push_reg(len);
                Ok(())
            }
            NodeKind::If {
                then_body,
                else_body,
            } => {
                let flag = self.pop_reg();
                let is_zero = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(is_zero, flag, self.r_zero);

                let then_lbl = self.asm.label();
                let else_lbl = self.asm.label();
                let end_lbl = self.asm.label();

                if else_body.is_empty() {
                    self.asm.br(is_zero, end_lbl, then_lbl);
                    self.place(then_lbl, &node.range)?;
                    self.emit_nodes(then_body, dict, in_tail)?;
                    self.asm.jmp(end_lbl);
                    self.place(end_lbl, &node.range)?;
                } else {
                    self.asm.br(is_zero, else_lbl, then_lbl);
                    self.place(then_lbl, &node.range)?;
                    self.emit_nodes(then_body, dict, in_tail)?;
                    self.asm.jmp(end_lbl);
                    self.place(else_lbl, &node.range)?;
                    self.emit_nodes(else_body, dict, in_tail)?;
                    self.asm.jmp(end_lbl);
                    self.place(end_lbl, &node.range)?;
                }
                Ok(())
            }
            NodeKind::BeginUntil { body } => {
                let top_lbl = self.asm.label();
                let end_lbl = self.asm.label();
                self.asm.jmp(top_lbl);
                self.place(top_lbl, &node.range)?;
                self.emit_nodes(body, dict, false)?;
                let flag = self.pop_reg();
                let is_zero = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(is_zero, flag, self.r_zero);
                // UNTIL exits when flag != 0, repeats when flag == 0
                self.asm.br(is_zero, top_lbl, end_lbl);
                self.place(end_lbl, &node.range)?;
                Ok(())
            }
            NodeKind::BeginAgain { body } => {
                let top_lbl = self.asm.label();
                let dead_lbl = self.asm.label();
                self.asm.jmp(top_lbl);
                self.place(top_lbl, &node.range)?;
                self.emit_nodes(body, dict, false)?;
                self.asm.jmp(top_lbl);
                // Place an unreachable continuation label so subsequent nodes (if any) stay valid
                self.place(dead_lbl, &node.range)?;
                Ok(())
            }
            NodeKind::BeginWhileRepeat { cond, body } => {
                let top_lbl = self.asm.label();
                let body_lbl = self.asm.label();
                let end_lbl = self.asm.label();
                self.asm.jmp(top_lbl);
                self.place(top_lbl, &node.range)?;
                self.emit_nodes(cond, dict, false)?;
                let flag = self.pop_reg();
                let is_zero = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(is_zero, flag, self.r_zero);
                // WHILE continues into body when flag != 0, exits when flag == 0
                self.asm.br(is_zero, end_lbl, body_lbl);
                self.place(body_lbl, &node.range)?;
                self.emit_nodes(body, dict, false)?;
                self.asm.jmp(top_lbl);
                self.place(end_lbl, &node.range)?;
                Ok(())
            }
            NodeKind::BeginMultiWhile {
                cond1,
                cond2,
                body,
                after,
                else_body,
            } => {
                let top_lbl = self.asm.label();
                let cond2_lbl = self.asm.label();
                let body_lbl = self.asm.label();
                let after_lbl = self.asm.label();
                let else_lbl = self.asm.label();
                let end_lbl = self.asm.label();

                self.asm.jmp(top_lbl);
                self.place(top_lbl, &node.range)?;
                self.emit_nodes(cond1, dict, false)?;
                let f1 = self.pop_reg();
                let z1 = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(z1, f1, self.r_zero);
                self.asm.br(z1, else_lbl, cond2_lbl);

                self.place(cond2_lbl, &node.range)?;
                self.emit_nodes(cond2, dict, false)?;
                let f2 = self.pop_reg();
                let z2 = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(z2, f2, self.r_zero);
                self.asm.br(z2, after_lbl, body_lbl);

                self.place(body_lbl, &node.range)?;
                self.emit_nodes(body, dict, false)?;
                self.asm.jmp(top_lbl);

                self.place(after_lbl, &node.range)?;
                self.emit_nodes(after, dict, in_tail)?;
                self.asm.jmp(end_lbl);

                self.place(else_lbl, &node.range)?;
                self.emit_nodes(else_body, dict, in_tail)?;
                self.asm.jmp(end_lbl);

                self.place(end_lbl, &node.range)?;
                Ok(())
            }
            NodeKind::DoLoop { body, plus } => {
                // DO consumes ( limit start -- )
                let start = self.pop_reg();
                let limit = self.pop_reg();
                self.call_void(self.imports.do_push, &[limit, start]);

                let top_lbl = self.asm.label();
                let end_lbl = self.asm.label();
                self.asm.jmp(top_lbl);
                self.place(top_lbl, &node.range)?;

                self.do_exit_labels.push(end_lbl);
                let res = self.emit_nodes(body, dict, false);
                self.do_exit_labels.pop();
                res?;

                let step = if *plus { self.pop_reg() } else { self.r_one };
                let keep_going = self.asm.alloc_register(ValueType::Bool);
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.do_step,
                    Reg::EFFECT,
                    &[step],
                    &[keep_going],
                );
                self.asm.br(keep_going, top_lbl, end_lbl);
                self.place(end_lbl, &node.range)?;
                Ok(())
            }
            NodeKind::Tick(target) => {
                let Some(entry) = dict.get(target) else {
                    return Err(CompileError {
                        message: format!("undefined Forth word '{target}' in tick"),
                        range: Some(node.range.clone()),
                    });
                };
                match entry {
                    WordEntry::Colon { fid, .. } => {
                        self.push_const(i64::from(fid.0));
                        Ok(())
                    }
                    WordEntry::Variable(g) => {
                        self.push_const(-(i64::from(*g) + 1));
                        Ok(())
                    }
                    WordEntry::Constant(g) => {
                        self.push_const(-(i64::from(*g) + 100_001));
                        Ok(())
                    }
                }
            }
            NodeKind::Postpone(target) => {
                let Some(entry) = dict.get(target) else {
                    return Err(CompileError {
                        message: format!("undefined Forth word '{target}' in POSTPONE"),
                        range: Some(node.range.clone()),
                    });
                };
                match entry {
                    WordEntry::Colon { fid, .. } => {
                        self.asm.call(Reg::EFFECT, *fid, Reg::EFFECT, &[], &[]);
                        Ok(())
                    }
                    WordEntry::Variable(g) | WordEntry::Constant(g) => {
                        let v = self.asm.alloc_register(ValueType::I64);
                        self.asm.global_get(v, *g);
                        self.push_reg(v);
                        Ok(())
                    }
                }
            }
            NodeKind::BracketEval(body) => self.emit_nodes(body, dict, false),
            NodeKind::Word(word) => self.emit_word(word, &node.range, dict, in_tail),
        }
    }

    fn emit_word(
        &mut self,
        word: &str,
        range: &Range<usize>,
        dict: &HashMap<String, WordEntry>,
        in_tail: bool,
    ) -> Result<(), CompileError> {
        // User-defined dictionary entries shadow primitives (standard Forth rule!)
        if let Some(entry) = dict.get(word) {
            match entry {
                WordEntry::Colon {
                    fid,
                    immediate,
                    body,
                    def_dict,
                } => {
                    if *immediate && self.current_func.is_some() {
                        self.call_void(self.imports.set_state, &[self.r_neg_one]);
                        self.emit_nodes(body, def_dict, false)?;
                        self.call_void(self.imports.set_state, &[self.r_zero]);
                    } else {
                        self.asm.call(Reg::EFFECT, *fid, Reg::EFFECT, &[], &[]);
                    }
                }
                WordEntry::Variable(gidx) | WordEntry::Constant(gidx) => {
                    let r = self.asm.alloc_register(ValueType::I64);
                    self.asm.global_get(r, *gidx);
                    self.push_reg(r);
                }
            }
            return Ok(());
        }

        // Control words valid inside colon definitions / loops
        match word {
            "RECURSE" => {
                let Some(fid) = self.current_func else {
                    return Err(CompileError {
                        message: "RECURSE is only valid inside a colon definition".into(),
                        range: Some(range.clone()),
                    });
                };
                if in_tail
                    && self.do_exit_labels.is_empty()
                    && let Some(entry_lbl) = self.entry_label
                {
                    // Proper Forth self-tail-call optimization: jump straight to
                    // the word's entry label in O(1) VM call stack!
                    self.asm.jmp(entry_lbl);
                    let dead = self.asm.label();
                    self.place(dead, range)?;
                } else {
                    self.asm.call(Reg::EFFECT, fid, Reg::EFFECT, &[], &[]);
                }
                return Ok(());
            }
            "EXIT" => {
                self.asm.ret(Reg::EFFECT, &[]);
                let after = self.asm.label();
                self.place(after, range)?;
                return Ok(());
            }
            "LEAVE" => {
                let Some(&exit_lbl) = self.do_exit_labels.last() else {
                    return Err(CompileError {
                        message: "LEAVE is only valid inside a DO ... LOOP".into(),
                        range: Some(range.clone()),
                    });
                };
                self.call_void(self.imports.do_unloop, &[]);
                self.asm.jmp(exit_lbl);
                let after = self.asm.label();
                self.place(after, range)?;
                return Ok(());
            }
            _ => {}
        }

        // Built-in Forth-2012 Core + Core Ext primitives
        match word {
            // --- Stack manipulation ---
            "DUP" => self.call_void(self.imports.dup, &[]),
            "?DUP" => self.call_void(self.imports.qdup, &[]),
            "DROP" => self.call_void(self.imports.drop, &[]),
            "SWAP" => self.call_void(self.imports.swap, &[]),
            "OVER" => self.call_void(self.imports.over, &[]),
            "ROT" => self.call_void(self.imports.rot, &[]),
            "NIP" => self.call_void(self.imports.nip, &[]),
            "TUCK" => self.call_void(self.imports.tuck, &[]),
            "PICK" => self.call_void(self.imports.pick, &[]),
            "2DUP" => self.call_void(self.imports.two_dup, &[]),
            "2DROP" => self.call_void(self.imports.two_drop, &[]),
            "2SWAP" => self.call_void(self.imports.two_swap, &[]),
            "2OVER" => self.call_void(self.imports.two_over, &[]),
            "DEPTH" => self.call_void(self.imports.depth, &[]),

            // --- Return stack & loop indices ---
            ">R" => self.call_void(self.imports.to_r, &[]),
            "R>" => self.call_void(self.imports.from_r, &[]),
            "R@" => self.call_void(self.imports.r_fetch, &[]),
            "I" => self.call_void(self.imports.do_i, &[]),
            "J" => self.call_void(self.imports.do_j, &[]),
            "UNLOOP" => self.call_void(self.imports.do_unloop, &[]),

            // --- Arithmetic (native execution_tape i64 SSA ops!) ---
            "+" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(dst, a, b);
                self.push_reg(dst);
            }
            "-" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(dst, a, b);
                self.push_reg(dst);
            }
            "*" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_mul(dst, a, b);
                self.push_reg(dst);
            }
            "/" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_div(dst, a, b);
                self.push_reg(dst);
            }
            "MOD" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_rem(dst, a, b);
                self.push_reg(dst);
            }
            "/MOD" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let rem = self.asm.alloc_register(ValueType::I64);
                let quot = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_rem(rem, a, b);
                self.asm.i64_div(quot, a, b);
                self.push_reg(rem);
                self.push_reg(quot);
            }
            "*/" => self.call_void(self.imports.star_slash, &[]),
            "*/MOD" => self.call_void(self.imports.star_slash_mod, &[]),
            "S>D" => {
                let a = self.pop_reg();
                let is_neg = self.asm.alloc_register(ValueType::Bool);
                let hi = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_lt(is_neg, a, self.r_zero);
                self.asm.select(hi, is_neg, self.r_neg_one, self.r_zero);
                self.push_reg(a);
                self.push_reg(hi);
            }
            "M*" => self.call_void(self.imports.m_star, &[]),
            "UM*" => self.call_void(self.imports.um_star, &[]),
            "FM/MOD" => self.call_void(self.imports.fm_div_mod, &[]),
            "SM/REM" => self.call_void(self.imports.sm_div_rem, &[]),
            "UM/MOD" => self.call_void(self.imports.um_div_mod, &[]),
            "NEGATE" => {
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(dst, self.r_zero, a);
                self.push_reg(dst);
            }
            "ABS" => {
                let a = self.pop_reg();
                let is_neg = self.asm.alloc_register(ValueType::Bool);
                let neg_a = self.asm.alloc_register(ValueType::I64);
                let out = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_lt(is_neg, a, self.r_zero);
                self.asm.i64_sub(neg_a, self.r_zero, a);
                self.asm.select(out, is_neg, neg_a, a);
                self.push_reg(out);
            }
            "MIN" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let lt = self.asm.alloc_register(ValueType::Bool);
                let out = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_lt(lt, a, b);
                self.asm.select(out, lt, a, b);
                self.push_reg(out);
            }
            "MAX" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let gt = self.asm.alloc_register(ValueType::Bool);
                let out = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_gt(gt, a, b);
                self.asm.select(out, gt, a, b);
                self.push_reg(out);
            }
            "1+" => {
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(dst, a, self.r_one);
                self.push_reg(dst);
            }
            "1-" => {
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(dst, a, self.r_one);
                self.push_reg(dst);
            }
            "2*" => {
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_shl(dst, a, self.r_one);
                self.push_reg(dst);
            }
            "2/" => {
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_shr(dst, a, self.r_one);
                self.push_reg(dst);
            }

            // --- Bitwise logic & shifts ---
            "AND" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_and(dst, a, b);
                self.push_reg(dst);
            }
            "OR" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_or(dst, a, b);
                self.push_reg(dst);
            }
            "XOR" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_xor(dst, a, b);
                self.push_reg(dst);
            }
            "INVERT" => {
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_xor(dst, a, self.r_neg_one);
                self.push_reg(dst);
            }
            "LSHIFT" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_shl(dst, a, b);
                self.push_reg(dst);
            }
            "RSHIFT" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let ua = self.asm.alloc_register(ValueType::U64);
                let ub = self.asm.alloc_register(ValueType::U64);
                let ures = self.asm.alloc_register(ValueType::U64);
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_to_u64_wrap(ua, a);
                self.asm.i64_to_u64_wrap(ub, b);
                self.asm.u64_shr(ures, ua, ub);
                self.asm.u64_to_i64_wrap(dst, ures);
                self.push_reg(dst);
            }

            // --- Comparisons (Forth-2012: TRUE = -1, FALSE = 0) ---
            "=" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let cond = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(cond, a, b);
                self.push_flag(cond);
            }
            "<>" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let eq = self.asm.alloc_register(ValueType::Bool);
                let ne = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(eq, a, b);
                self.asm.bool_not(ne, eq);
                self.push_flag(ne);
            }
            "<" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let cond = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_lt(cond, a, b);
                self.push_flag(cond);
            }
            ">" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let cond = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_gt(cond, a, b);
                self.push_flag(cond);
            }
            "<=" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let cond = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_le(cond, a, b);
                self.push_flag(cond);
            }
            ">=" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let cond = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_ge(cond, a, b);
                self.push_flag(cond);
            }
            "0=" => {
                let a = self.pop_reg();
                let cond = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(cond, a, self.r_zero);
                self.push_flag(cond);
            }
            "0<>" => {
                let a = self.pop_reg();
                let eq = self.asm.alloc_register(ValueType::Bool);
                let ne = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_eq(eq, a, self.r_zero);
                self.asm.bool_not(ne, eq);
                self.push_flag(ne);
            }
            "0<" => {
                let a = self.pop_reg();
                let cond = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_lt(cond, a, self.r_zero);
                self.push_flag(cond);
            }
            "0>" => {
                let a = self.pop_reg();
                let cond = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_gt(cond, a, self.r_zero);
                self.push_flag(cond);
            }
            "U<" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let ua = self.asm.alloc_register(ValueType::U64);
                let ub = self.asm.alloc_register(ValueType::U64);
                let cond = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_to_u64_wrap(ua, a);
                self.asm.i64_to_u64_wrap(ub, b);
                self.asm.u64_lt(cond, ua, ub);
                self.push_flag(cond);
            }
            "U>" => {
                let b = self.pop_reg();
                let a = self.pop_reg();
                let ua = self.asm.alloc_register(ValueType::U64);
                let ub = self.asm.alloc_register(ValueType::U64);
                let cond = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_to_u64_wrap(ua, a);
                self.asm.i64_to_u64_wrap(ub, b);
                self.asm.u64_gt(cond, ua, ub);
                self.push_flag(cond);
            }
            "TRUE" => self.push_reg(self.r_neg_one),
            "FALSE" => self.push_reg(self.r_zero),

            // --- Memory & cells ---
            "@" => self.call_void(self.imports.fetch, &[]),
            "!" => self.call_void(self.imports.store, &[]),
            "+!" => {
                // ( n addr -- )  add n to cell at addr
                let addr = self.pop_reg();
                let delta = self.pop_reg();
                self.push_reg(addr);
                self.call_void(self.imports.fetch, &[]);
                let cur = self.pop_reg();
                let next = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(next, cur, delta);
                self.push_reg(next);
                self.push_reg(addr);
                self.call_void(self.imports.store, &[]);
            }
            "C@" => self.call_void(self.imports.cfetch, &[]),
            "C!" => self.call_void(self.imports.cstore, &[]),
            "2@" => {
                // ( a-addr -- x2 x1 ) where x1 is at a-addr and x2 is at a-addr+cell
                let addr = self.pop_reg();
                let c = self.asm.alloc_register(ValueType::I64);
                let addr2 = self.asm.alloc_register(ValueType::I64);
                self.asm.const_i64(c, CELL_BYTES);
                self.asm.i64_add(addr2, addr, c);
                self.push_reg(addr2);
                self.call_void(self.imports.fetch, &[]);
                self.push_reg(addr);
                self.call_void(self.imports.fetch, &[]);
            }
            "2!" => {
                // ( x1 x2 a-addr -- ) stores x2 at a-addr and x1 at a-addr+cell
                let addr = self.pop_reg();
                let x2 = self.pop_reg();
                let x1 = self.pop_reg();
                let c = self.asm.alloc_register(ValueType::I64);
                let addr2 = self.asm.alloc_register(ValueType::I64);
                self.asm.const_i64(c, CELL_BYTES);
                self.asm.i64_add(addr2, addr, c);
                self.push_reg(x2);
                self.push_reg(addr);
                self.call_void(self.imports.store, &[]);
                self.push_reg(x1);
                self.push_reg(addr2);
                self.call_void(self.imports.store, &[]);
            }
            "HERE" => self.call_void(self.imports.here, &[]),
            "ALLOT" => self.call_void(self.imports.allot, &[]),
            "," => self.call_void(self.imports.comma, &[]),
            "C," => self.call_void(self.imports.c_comma, &[]),
            "ALIGN" => self.call_void(self.imports.align, &[]),
            "ALIGNED" => {
                // ( addr -- a-addr ) round up to multiple of CELL_BYTES (8)
                let a = self.pop_reg();
                let c7 = self.asm.alloc_register(ValueType::I64);
                let cmask = self.asm.alloc_register(ValueType::I64);
                let sum = self.asm.alloc_register(ValueType::I64);
                let out = self.asm.alloc_register(ValueType::I64);
                self.asm.const_i64(c7, CELL_BYTES - 1);
                self.asm.const_i64(cmask, !(CELL_BYTES - 1));
                self.asm.i64_add(sum, a, c7);
                self.asm.i64_and(out, sum, cmask);
                self.push_reg(out);
            }
            "FILL" => self.call_void(self.imports.fill, &[]),
            "MOVE" => self.call_void(self.imports.mem_move, &[]),
            "CELLS" => {
                let n = self.pop_reg();
                let c = self.asm.alloc_register(ValueType::I64);
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.const_i64(c, CELL_BYTES);
                self.asm.i64_mul(dst, n, c);
                self.push_reg(dst);
            }
            "CELL+" => {
                let a = self.pop_reg();
                let c = self.asm.alloc_register(ValueType::I64);
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.const_i64(c, CELL_BYTES);
                self.asm.i64_add(dst, a, c);
                self.push_reg(dst);
            }
            "CHARS" => { /* 1 byte per char: no-op */ }
            "CHAR+" => {
                let a = self.pop_reg();
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(dst, a, self.r_one);
                self.push_reg(dst);
            }
            "BL" => self.push_const(32),

            // --- I/O & base ---
            "." => self.call_void(self.imports.dot, &[]),
            "U." => self.call_void(self.imports.udot, &[]),
            ".S" => self.call_void(self.imports.dot_s, &[]),
            "EMIT" => self.call_void(self.imports.emit, &[]),
            "CR" => self.call_void(self.imports.cr, &[]),
            "SPACE" => {
                self.push_const(32);
                self.call_void(self.imports.emit, &[]);
            }
            "SPACES" => {
                let n = self.pop_reg();
                let loop_lbl = self.asm.label();
                let body_lbl = self.asm.label();
                let done_lbl = self.asm.label();
                // Simple loop using data stack counter so SSA registers stay clean
                self.push_reg(n);
                self.asm.jmp(loop_lbl);
                self.place(loop_lbl, range)?;
                let cur = self.pop_reg();
                let gt0 = self.asm.alloc_register(ValueType::Bool);
                self.asm.i64_gt(gt0, cur, self.r_zero);
                self.asm.br(gt0, body_lbl, done_lbl);
                self.place(body_lbl, range)?;
                self.push_const(32);
                self.call_void(self.imports.emit, &[]);
                let dec = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(dec, cur, self.r_one);
                self.push_reg(dec);
                self.asm.jmp(loop_lbl);
                self.place(done_lbl, range)?;
            }
            "TYPE" => self.call_void(self.imports.type_str, &[]),
            "KEY" => self.call_void(self.imports.key, &[]),
            "ACCEPT" => self.call_void(self.imports.accept, &[]),
            "STATE" => self.call_void(self.imports.state_addr, &[]),
            "FIND" => self.call_void(self.imports.find, &[]),
            "LITERAL" => {}
            "EXECUTE" | ">BODY" => {
                self.asm
                    .call(Reg::EFFECT, self.execute_fid, Reg::EFFECT, &[], &[]);
            }
            "BASE" => self.call_void(self.imports.base_addr, &[]),
            "<#" => self.call_void(self.imports.pic_start, &[]),
            "HOLD" => self.call_void(self.imports.pic_hold, &[]),
            "SIGN" => self.call_void(self.imports.pic_sign, &[]),
            "#" => self.call_void(self.imports.pic_dig, &[]),
            "#S" => self.call_void(self.imports.pic_digs, &[]),
            "#>" => self.call_void(self.imports.pic_end, &[]),
            ">NUMBER" => self.call_void(self.imports.to_number, &[]),
            "COUNT" => {
                // ( c-addr1 -- c-addr2 u ): counted string -> ( c-addr1+1, byte@c-addr1 )
                self.call_void(self.imports.dup, &[]);
                let a = self.pop_reg();
                let a1 = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(a1, a, self.r_one);
                self.push_reg(a1);
                self.call_void(self.imports.swap, &[]);
                self.call_void(self.imports.cfetch, &[]);
            }
            "DECIMAL" => {
                let b = self.asm.alloc_register(ValueType::I64);
                self.asm.const_i64(b, 10);
                self.call_void(self.imports.set_base, &[b]);
            }
            "HEX" => {
                let b = self.asm.alloc_register(ValueType::I64);
                self.asm.const_i64(b, 16);
                self.call_void(self.imports.set_base, &[b]);
            }
            "ABORT" => {
                self.call_void(self.imports.abort, &[]);
                self.asm.trap(TRAP_ABORT);
                let after = self.asm.label();
                self.place(after, range)?;
            }

            _ => {
                if let Some(n) = parse_forth_number(word, self.base) {
                    self.push_const(n);
                } else {
                    return Err(CompileError {
                        message: format!("undefined Forth word '{word}'"),
                        range: Some(range.clone()),
                    });
                }
            }
        }
        Ok(())
    }

    fn place(&mut self, lbl: Label, _range: &Range<usize>) -> Result<(), CompileError> {
        self.asm
            .place(lbl)
            .expect("compiler label placement succeeds");
        Ok(())
    }

    fn finish(mut self, name: Option<&str>) -> Result<(FuncId, SpanMappings), CompileError> {
        self.asm.ret(Reg::EFFECT, &[]);
        let fid = self
            .builder
            .push_function_checked(
                self.asm,
                FunctionSig {
                    arg_types: vec![],
                    ret_types: vec![],
                },
            )
            .expect("compiler emits valid function bytecode");
        if let Some(n) = name {
            let _ = self.builder.set_function_name(fid, n);
        }
        Ok((fid, self.ranges))
    }
}

fn declare_imports(builder: &mut ModuleBuilder) -> HostImports {
    let void_sig = || HostSig {
        args: vec![],
        rets: vec![],
    };
    let one_i64 = || HostSig {
        args: vec![ValueType::I64],
        rets: vec![],
    };
    HostImports {
        push: builder.host_sig_for(SYM_PUSH, one_i64()),
        pop: builder.host_sig_for(
            SYM_POP,
            HostSig {
                args: vec![],
                rets: vec![ValueType::I64],
            },
        ),
        dup: builder.host_sig_for(SYM_DUP, void_sig()),
        qdup: builder.host_sig_for(SYM_QDUP, void_sig()),
        drop: builder.host_sig_for(SYM_DROP, void_sig()),
        swap: builder.host_sig_for(SYM_SWAP, void_sig()),
        over: builder.host_sig_for(SYM_OVER, void_sig()),
        rot: builder.host_sig_for(SYM_ROT, void_sig()),
        nip: builder.host_sig_for(SYM_NIP, void_sig()),
        tuck: builder.host_sig_for(SYM_TUCK, void_sig()),
        pick: builder.host_sig_for(SYM_PICK, void_sig()),
        two_dup: builder.host_sig_for(SYM_2DUP, void_sig()),
        two_drop: builder.host_sig_for(SYM_2DROP, void_sig()),
        two_swap: builder.host_sig_for(SYM_2SWAP, void_sig()),
        two_over: builder.host_sig_for(SYM_2OVER, void_sig()),
        depth: builder.host_sig_for(SYM_DEPTH, void_sig()),
        to_r: builder.host_sig_for(SYM_TO_R, void_sig()),
        from_r: builder.host_sig_for(SYM_FROM_R, void_sig()),
        r_fetch: builder.host_sig_for(SYM_R_FETCH, void_sig()),
        do_push: builder.host_sig_for(
            SYM_DO_PUSH,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64],
                rets: vec![],
            },
        ),
        do_step: builder.host_sig_for(
            SYM_DO_STEP,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![ValueType::Bool],
            },
        ),
        do_i: builder.host_sig_for(SYM_DO_I, void_sig()),
        do_j: builder.host_sig_for(SYM_DO_J, void_sig()),
        do_unloop: builder.host_sig_for(SYM_DO_UNLOOP, void_sig()),
        fetch: builder.host_sig_for(SYM_FETCH, void_sig()),
        store: builder.host_sig_for(SYM_STORE, void_sig()),
        cfetch: builder.host_sig_for(SYM_CFETCH, void_sig()),
        cstore: builder.host_sig_for(SYM_CSTORE, void_sig()),
        here: builder.host_sig_for(SYM_HERE, void_sig()),
        allot: builder.host_sig_for(SYM_ALLOT, void_sig()),
        comma: builder.host_sig_for(SYM_COMMA, void_sig()),
        alloc_var: builder.host_sig_for(
            SYM_ALLOC_VAR,
            HostSig {
                args: vec![],
                rets: vec![ValueType::I64],
            },
        ),
        alloc_str: builder.host_sig_for(
            SYM_ALLOC_STR,
            HostSig {
                args: vec![ValueType::Str],
                rets: vec![ValueType::I64, ValueType::I64],
            },
        ),
        c_comma: builder.host_sig_for(SYM_C_COMMA, void_sig()),
        align: builder.host_sig_for(SYM_ALIGN, void_sig()),
        fill: builder.host_sig_for(SYM_FILL, void_sig()),
        mem_move: builder.host_sig_for(SYM_MOVE, void_sig()),
        m_star: builder.host_sig_for(SYM_M_STAR, void_sig()),
        um_star: builder.host_sig_for(SYM_UM_STAR, void_sig()),
        fm_div_mod: builder.host_sig_for(SYM_FM_DIV_MOD, void_sig()),
        sm_div_rem: builder.host_sig_for(SYM_SM_DIV_REM, void_sig()),
        um_div_mod: builder.host_sig_for(SYM_UM_DIV_MOD, void_sig()),
        star_slash: builder.host_sig_for(SYM_STAR_SLASH, void_sig()),
        star_slash_mod: builder.host_sig_for(SYM_STAR_SLASH_MOD, void_sig()),
        dot: builder.host_sig_for(SYM_DOT, void_sig()),
        udot: builder.host_sig_for(SYM_UDOT, void_sig()),
        dot_s: builder.host_sig_for(SYM_DOT_S, void_sig()),
        emit: builder.host_sig_for(SYM_EMIT, void_sig()),
        cr: builder.host_sig_for(SYM_CR, void_sig()),
        print_str: builder.host_sig_for(
            SYM_PRINT_STR,
            HostSig {
                args: vec![ValueType::Str],
                rets: vec![],
            },
        ),
        type_str: builder.host_sig_for(SYM_TYPE, void_sig()),
        key: builder.host_sig_for(SYM_KEY, void_sig()),
        set_base: builder.host_sig_for(SYM_SET_BASE, one_i64()),
        abort: builder.host_sig_for(SYM_ABORT, void_sig()),
        base_addr: builder.host_sig_for(SYM_BASE_ADDR, void_sig()),
        pic_start: builder.host_sig_for(SYM_PIC_START, void_sig()),
        pic_hold: builder.host_sig_for(SYM_PIC_HOLD, void_sig()),
        pic_sign: builder.host_sig_for(SYM_PIC_SIGN, void_sig()),
        pic_dig: builder.host_sig_for(SYM_PIC_DIG, void_sig()),
        pic_digs: builder.host_sig_for(SYM_PIC_DIGS, void_sig()),
        pic_end: builder.host_sig_for(SYM_PIC_END, void_sig()),
        to_number: builder.host_sig_for(SYM_TO_NUMBER, void_sig()),
        accept: builder.host_sig_for(SYM_ACCEPT, void_sig()),
        state_addr: builder.host_sig_for(SYM_STATE_ADDR, void_sig()),
        set_state: builder.host_sig_for(SYM_SET_STATE, one_i64()),
        reg_word: builder.host_sig_for(
            SYM_REG_WORD,
            HostSig {
                args: vec![ValueType::Str, ValueType::I64, ValueType::I64],
                rets: vec![],
            },
        ),
        find: builder.host_sig_for(SYM_FIND, void_sig()),
    }
}

/// Compile a parsed `ForthProgram` into verified `execution_tape` bytecode.
///
/// Function layout in the resulting tape:
/// - Each colon definition is pushed first as `FuncId(0..N-1)` in source order,
///   with Forth's standard sequential visibility (redefining a word shadows
///   earlier definitions for subsequent words while earlier words keep calling
///   what was defined before them!).
/// - The top-level entry point `main` is pushed LAST as `FuncId(N)`, and
///   executes all top-level `VARIABLE` / `CONSTANT` initializations and
///   top-level expressions in exact source order.
pub fn compile_program(
    name: impl Into<String>,
    source: impl Into<String>,
    program: &ForthProgram,
) -> Result<(CompiledForth, FuncId), CompileError> {
    let name = name.into();
    let source = source.into();

    let mut builder = ModuleBuilder::new();
    builder.set_module_name(&name);
    let imports = declare_imports(&mut builder);

    let num_colons: u32 = program
        .items
        .iter()
        .filter(|it| matches!(it, TopItem::ColonDef { .. }))
        .count() as u32;
    let execute_fid = FuncId(num_colons);

    let mut dict: HashMap<String, WordEntry> = HashMap::new();
    let mut next_global: u32 = 0;
    let mut next_func_index: u32 = 0;
    let mut all_mappings: Vec<(FuncId, Pc, Range<usize>)> = Vec::new();
    let mut colon_fids: Vec<FuncId> = Vec::new();
    let mut global_xts: Vec<(i64, u32)> = Vec::new();

    // First compile every colon word in source order while recording top-level
    // actions (VARIABLE/CONSTANT initializations and Exec nodes) in order,
    // using the exact dictionary snapshot visible at each top-level point!
    enum MainStep<'p> {
        AllocVar {
            gidx: u32,
            range: Range<usize>,
        },
        BindConst {
            gidx: u32,
            range: Range<usize>,
        },
        BindCreate {
            gidx: u32,
            range: Range<usize>,
        },
        RegWord {
            name: String,
            xt: i64,
            flag: i64,
        },
        Exec {
            node: &'p Node,
            dict: HashMap<String, WordEntry>,
            base: u32,
        },
    }
    let mut main_steps: Vec<MainStep<'_>> = Vec::new();
    let mut compile_base: u32 = 10;

    for item in &program.items {
        match item {
            TopItem::ColonDef {
                name,
                body,
                immediate,
                range,
            } => {
                let my_fid = FuncId(next_func_index);
                next_func_index += 1;
                let def_dict = Arc::new(dict.clone());

                let mut emitter = FunctionEmitter::new(
                    &mut builder,
                    imports,
                    Some(my_fid),
                    execute_fid,
                    compile_base,
                );
                emitter.note_span(range);
                emitter.emit_nodes(body, &dict, true)?;
                let (actual_fid, ranges) = emitter.finish(Some(name))?;
                debug_assert_eq!(actual_fid, my_fid);
                for (pc, r) in ranges {
                    all_mappings.push((actual_fid, pc, r));
                }
                colon_fids.push(actual_fid);
                main_steps.push(MainStep::RegWord {
                    name: name.clone(),
                    xt: i64::from(actual_fid.0),
                    flag: if *immediate { 1 } else { -1 },
                });
                dict.insert(
                    name.clone(),
                    WordEntry::Colon {
                        fid: actual_fid,
                        immediate: *immediate,
                        body: body.clone(),
                        def_dict,
                    },
                );
            }
            TopItem::Variable { name, range } => {
                let gidx = next_global;
                next_global += 1;
                let xt = -(i64::from(gidx) + 1);
                global_xts.push((xt, gidx));
                dict.insert(name.clone(), WordEntry::Variable(gidx));
                main_steps.push(MainStep::AllocVar {
                    gidx,
                    range: range.clone(),
                });
                main_steps.push(MainStep::RegWord {
                    name: name.clone(),
                    xt,
                    flag: -1,
                });
            }
            TopItem::Constant { name, range } => {
                let gidx = next_global;
                next_global += 1;
                let xt = -(i64::from(gidx) + 100_001);
                global_xts.push((xt, gidx));
                dict.insert(name.clone(), WordEntry::Constant(gidx));
                main_steps.push(MainStep::BindConst {
                    gidx,
                    range: range.clone(),
                });
                main_steps.push(MainStep::RegWord {
                    name: name.clone(),
                    xt,
                    flag: -1,
                });
            }
            TopItem::Create { name, range } => {
                let gidx = next_global;
                next_global += 1;
                let xt = -(i64::from(gidx) + 1);
                global_xts.push((xt, gidx));
                dict.insert(name.clone(), WordEntry::Variable(gidx));
                main_steps.push(MainStep::BindCreate {
                    gidx,
                    range: range.clone(),
                });
                main_steps.push(MainStep::RegWord {
                    name: name.clone(),
                    xt,
                    flag: -1,
                });
            }
            TopItem::Exec(node) => {
                if let NodeKind::Word(w) = &node.kind {
                    if w == "HEX" {
                        compile_base = 16;
                    } else if w == "DECIMAL" {
                        compile_base = 10;
                    }
                }
                main_steps.push(MainStep::Exec {
                    node,
                    dict: dict.clone(),
                    base: compile_base,
                });
            }
        }
    }

    // Emit indirect `forth_execute` dispatcher at `FuncId(num_colons)`
    {
        let mut ex_asm = Asm::new();
        ex_asm.set_register_types(vec![ValueType::Unit]);
        let r_xt = ex_asm.alloc_register(ValueType::I64);
        ex_asm.host_call(Reg::EFFECT, imports.pop, Reg::EFFECT, &[], &[r_xt]);

        // Colon words occupy the dense non-negative token range. Negative tokens
        // retain the existing global lookup and invalid tokens still trap.
        let globals = ex_asm.label();
        let targets: Vec<_> = colon_fids.iter().map(|_| ex_asm.label()).collect();
        ex_asm.br_table(r_xt, &targets, globals);
        for (index, (fid, target)) in colon_fids.into_iter().zip(targets).enumerate() {
            debug_assert_eq!(fid.0 as usize, index);
            ex_asm.place(target).expect("colon execution token");
            ex_asm.tail_call(fid, Reg::EFFECT, &[]);
        }
        ex_asm.place(globals).expect("global execution token");
        for &(xt, gidx) in &global_xts {
            let c_xt = ex_asm.alloc_register(ValueType::I64);
            let is_match = ex_asm.alloc_register(ValueType::Bool);
            let hit = ex_asm.label();
            let next = ex_asm.label();
            ex_asm.const_i64(c_xt, xt);
            ex_asm.i64_eq(is_match, r_xt, c_xt);
            ex_asm.br(is_match, hit, next);
            ex_asm.place(hit).expect("execute label");
            let val = ex_asm.alloc_register(ValueType::I64);
            ex_asm.global_get(val, gidx);
            ex_asm.host_call(Reg::EFFECT, imports.push, Reg::EFFECT, &[val], &[]);
            ex_asm.ret(Reg::EFFECT, &[]);
            ex_asm.place(next).expect("execute label");
        }
        ex_asm.trap(TRAP_ABORT);

        let actual_ex = builder
            .push_function_checked(
                ex_asm,
                FunctionSig {
                    arg_types: vec![],
                    ret_types: vec![],
                },
            )
            .expect("compiler emits valid execute dispatcher");
        debug_assert_eq!(actual_ex, execute_fid);
        let _ = builder.set_function_name(actual_ex, "forth_execute");
    }

    // Emit top-level `main` function
    let mut main_em = FunctionEmitter::new(&mut builder, imports, None, execute_fid, 10);
    for step in main_steps {
        match step {
            MainStep::AllocVar { gidx, range } => {
                main_em.note_span(&range);
                let addr = main_em.asm.alloc_register(ValueType::I64);
                main_em
                    .asm
                    .host_call(Reg::EFFECT, imports.alloc_var, Reg::EFFECT, &[], &[addr]);
                main_em.asm.global_set(gidx, addr);
            }
            MainStep::BindConst { gidx, range } => {
                main_em.note_span(&range);
                let val = main_em.pop_reg();
                main_em.asm.global_set(gidx, val);
            }
            MainStep::BindCreate { gidx, range } => {
                // CREATE aligns HERE and binds the name to that aligned address without allocating bytes
                main_em.note_span(&range);
                main_em.call_void(imports.align, &[]);
                main_em.call_void(imports.here, &[]);
                let addr = main_em.pop_reg();
                main_em.asm.global_set(gidx, addr);
            }
            MainStep::RegWord { name, xt, flag } => {
                let cid = main_em.builder.const_str(&name);
                let r_name = main_em.asm.alloc_register(ValueType::Str);
                let r_xt = main_em.asm.alloc_register(ValueType::I64);
                let r_flag = main_em.asm.alloc_register(ValueType::I64);
                main_em.asm.const_pool(r_name, cid);
                main_em.asm.const_i64(r_xt, xt);
                main_em.asm.const_i64(r_flag, flag);
                main_em.call_void(imports.reg_word, &[r_name, r_xt, r_flag]);
            }
            MainStep::Exec { node, dict, base } => {
                main_em.base = base;
                main_em.emit_node(node, &dict, false)?;
            }
        }
    }
    let (main_fid, main_ranges) = main_em.finish(Some("main"))?;
    for (pc, r) in main_ranges {
        all_mappings.push((main_fid, pc, r));
    }

    let verified = builder
        .build_verified()
        .expect("compiler emits valid execution_tape bytecode");
    let program_out = verified.module().clone();
    let mappings = all_mappings
        .into_iter()
        .map(|(func, pc, range)| SourceMapping {
            location: CodeLocation { func, pc },
            document: SourceId(0),
            range,
        })
        .collect();
    let source_map = SourceMap::new(
        &program_out,
        vec![SourceDocument { name, text: source }],
        mappings,
        SourceLimits::default(),
    )
    .expect("compiler emits valid SourceMap spans");

    Ok((
        CompiledForth {
            program: program_out,
            verified,
            source_map,
        },
        main_fid,
    ))
}

fn parse_forth_number(word: &str, base: u32) -> Option<i64> {
    if let Some(hex) = word.strip_prefix('$') {
        return i64::from_str_radix(hex, 16).ok();
    }
    if let Some(dec) = word.strip_prefix('#') {
        return dec.parse::<i64>().ok();
    }
    if let Some(bin) = word.strip_prefix('%') {
        return i64::from_str_radix(bin, 2).ok();
    }
    if let Some(rest) = word.strip_prefix('-') {
        if rest.is_empty() {
            unreachable!("bare '-' is matched as builtin word before parse_number");
        }
        return u64::from_str_radix(rest, base)
            .ok()
            .map(|u| (u as i64).wrapping_neg());
    }
    u64::from_str_radix(word, base).ok().map(|u| u as i64)
}
