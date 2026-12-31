//! Compiles Tiny BASIC (Dennis Allison + Li-Chen Wang's Palo Alto Tiny BASIC)
//! directly to verified `execution_tape` bytecode with exact `SourceMap` spans
//! and narrow typed host calls for I/O, array `@(i)`, `RND`, `GOSUB`, and `FOR`/`NEXT`.
//!
//! Architecture:
//! - Variables A..Z live in VM computation globals 0..26 (`I32`, wrapped to 16-bit
//!   signed two's complement after every arithmetic op).
//! - Literal `GOTO N` compiles directly to a verified `jmp` to line `N`'s label.
//! - Computed `GOTO <expr>` / `GOSUB <expr>` stores the evaluated target in VM
//!   global 26 and jumps through a shared SSA-valid `line_dispatch` ladder.
//! - `GOSUB` / `RETURN` uses a host-managed return-site ID stack (`tb.push_ret` /
//!   `tb.pop_ret`) with a shared `RETURN` branch table.
//! - `FOR var = start TO limit [STEP step]` / `NEXT var` uses a host-managed loop
//!   stack (`tb.for_push` / `tb.for_step`) keyed by `(var, loop_site_id)` with a
//!   branch table at each `NEXT`. Site zero continues after the loop.
//! - Array `@(expr)`, `RND(expr)`, `SIZE`, and `PRINT` formatting (`#width`, `,`, `;`)
//!   all use narrow typed host calls, keeping every run deterministic and replayable!

use crate::ast::{
    BasicProgram, BinOp, Expr, ExprKind, InputItem, LValue, Line, PrintElem, RelOp, Stmt,
};
use execution_tape::asm::{Asm, FunctionSig, Label, ModuleBuilder, Reg};
use execution_tape::host::HostSig;
use execution_tape::module::{HostSigId, Module, Pc, ValueType};
use execution_tape::source::{SourceDocument, SourceId, SourceLimits, SourceMap, SourceMapping};
use execution_tape::trace::CodeLocation;
use execution_tape::verifier::VerifiedModule;
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;

/// Host ABI symbols used by compiled Tiny BASIC programs.
pub const SYM_PRINT_STR: &str = "tb.print_str";
pub const SYM_PRINT_NUM: &str = "tb.print_num";
pub const SYM_PRINT_SPC: &str = "tb.print_spc";
pub const SYM_PRINT_NL: &str = "tb.print_nl";
pub const SYM_PRINT_SET_WIDTH: &str = "tb.print_set_width";
pub const SYM_INPUT_NUM: &str = "tb.input_num";
pub const SYM_PUSH_RET: &str = "tb.push_ret";
pub const SYM_POP_RET: &str = "tb.pop_ret";
pub const SYM_ARR_GET: &str = "tb.arr_get";
pub const SYM_ARR_SET: &str = "tb.arr_set";
pub const SYM_RND: &str = "tb.rnd";
pub const SYM_SIZE: &str = "tb.size";
pub const SYM_FOR_PUSH: &str = "tb.for_push";
pub const SYM_FOR_STEP: &str = "tb.for_step";

/// Trap code raised if `RETURN` executes with an empty GOSUB stack or unknown site.
pub const TRAP_BAD_RETURN: u32 = 1;
/// Trap code raised if a computed `GOTO`/`GOSUB` evaluates to a nonexistent line number.
pub const TRAP_BAD_TARGET: u32 = 2;
/// Trap code raised if `NEXT <var>` has no matching active `FOR <var>` loop.
pub const TRAP_BAD_NEXT: u32 = 3;

/// Reserved VM global slot holding the dynamic target line number for computed GOTO/GOSUB.
const GLOBAL_DISPATCH_TARGET: u32 = 26;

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

/// A compiled and statically verified Tiny BASIC tape + its exact source map.
pub struct CompiledBasic {
    pub program: Module,
    pub verified: VerifiedModule,
    pub source_map: SourceMap,
}

struct HostImports {
    print_str: HostSigId,
    print_num: HostSigId,
    print_spc: HostSigId,
    print_nl: HostSigId,
    print_set_width: HostSigId,
    input_num: HostSigId,
    push_ret: HostSigId,
    pop_ret: HostSigId,
    arr_get: HostSigId,
    arr_set: HostSigId,
    rnd: HostSigId,
    size: HostSigId,
    for_push: HostSigId,
    for_step: HostSigId,
}

struct Compiler {
    builder: ModuleBuilder,
    imports: HostImports,
    asm: Asm,
    /// Map of BASIC line number -> Label in `asm`.
    line_labels: HashMap<u16, Label>,
    /// Label jumped to by `END` / `STOP` (or falling off the last line).
    end_label: Label,
    /// Shared `RETURN` dispatch label.
    return_label: Label,
    /// Shared dynamic target dispatch label for computed `GOTO <expr>` / `GOSUB <expr>`.
    dispatch_label: Label,
    /// Whether any statement jumped through `dispatch_label`.
    uses_computed_dispatch: bool,
    /// Ordered `(line_number, label)` pairs for the computed target dispatch ladder.
    ordered_lines: Vec<(u16, Label)>,
    /// One-based sites on the host return and loop stacks, in allocation order.
    gosub_returns: Vec<Label>,
    for_loops: Vec<Label>,
    /// Recorded `(pc, byte_range)` pairs for building the `SourceMap`.
    ranges: Vec<(Pc, Range<usize>)>,
    /// Preallocated constant registers initialized in the entry prelude.
    r_shift16: Reg,
    r_zero: Reg,
    r_one: Reg,
}

impl Compiler {
    fn new(name: &str, program: &BasicProgram) -> Result<Self, CompileError> {
        let mut builder = ModuleBuilder::new();
        builder.set_module_name(name);

        let imports = HostImports {
            print_str: builder.host_sig_for(
                SYM_PRINT_STR,
                HostSig {
                    args: vec![ValueType::Str],
                    rets: vec![],
                },
            ),
            print_num: builder.host_sig_for(
                SYM_PRINT_NUM,
                HostSig {
                    args: vec![ValueType::I32],
                    rets: vec![],
                },
            ),
            print_spc: builder.host_sig_for(
                SYM_PRINT_SPC,
                HostSig {
                    args: vec![],
                    rets: vec![],
                },
            ),
            print_nl: builder.host_sig_for(
                SYM_PRINT_NL,
                HostSig {
                    args: vec![],
                    rets: vec![],
                },
            ),
            print_set_width: builder.host_sig_for(
                SYM_PRINT_SET_WIDTH,
                HostSig {
                    args: vec![ValueType::I32],
                    rets: vec![],
                },
            ),
            input_num: builder.host_sig_for(
                SYM_INPUT_NUM,
                HostSig {
                    args: vec![],
                    rets: vec![ValueType::I32],
                },
            ),
            push_ret: builder.host_sig_for(
                SYM_PUSH_RET,
                HostSig {
                    args: vec![ValueType::I32],
                    rets: vec![],
                },
            ),
            pop_ret: builder.host_sig_for(
                SYM_POP_RET,
                HostSig {
                    args: vec![],
                    rets: vec![ValueType::I32],
                },
            ),
            arr_get: builder.host_sig_for(
                SYM_ARR_GET,
                HostSig {
                    args: vec![ValueType::I32],
                    rets: vec![ValueType::I32],
                },
            ),
            arr_set: builder.host_sig_for(
                SYM_ARR_SET,
                HostSig {
                    args: vec![ValueType::I32, ValueType::I32],
                    rets: vec![],
                },
            ),
            rnd: builder.host_sig_for(
                SYM_RND,
                HostSig {
                    args: vec![ValueType::I32],
                    rets: vec![ValueType::I32],
                },
            ),
            size: builder.host_sig_for(
                SYM_SIZE,
                HostSig {
                    args: vec![],
                    rets: vec![ValueType::I32],
                },
            ),
            // tb.for_push(var_idx, limit, step, site_id)
            for_push: builder.host_sig_for(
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
            ),
            // tb.for_step(var_idx, current_val) -> (new_val, site_id_or_0_if_done_or_neg1_if_err)
            for_step: builder.host_sig_for(
                SYM_FOR_STEP,
                HostSig {
                    args: vec![ValueType::I32, ValueType::I32],
                    rets: vec![ValueType::I32, ValueType::I32],
                },
            ),
        };

        let mut asm = Asm::new();
        // Register 0 is always Reg::EFFECT (Unit).
        asm.set_register_types(vec![ValueType::Unit]);

        let r_zero = asm.alloc_register(ValueType::I32);
        let r_one = asm.alloc_register(ValueType::I32);
        let r_shift16 = asm.alloc_register(ValueType::I32);
        asm.const_i32(r_zero, 0);
        asm.const_i32(r_one, 1);
        asm.const_i32(r_shift16, 16);

        // Initialize all 26 Tiny BASIC variables A..Z (globals 0..26) plus the
        // computed GOTO/GOSUB dispatch slot (global 26) to 0.
        for var in 0..=GLOBAL_DISPATCH_TARGET {
            asm.global_set(var, r_zero);
        }

        let mut line_labels = HashMap::new();
        let mut ordered_lines = Vec::with_capacity(program.lines.len());
        for line in &program.lines {
            let lbl = asm.label_named(&format!("line_{}", line.number));
            line_labels.insert(line.number, lbl);
            ordered_lines.push((line.number, lbl));
        }
        let end_label = asm.label_named("end");
        let return_label = asm.label_named("return_dispatch");
        let dispatch_label = asm.label_named("line_dispatch");

        Ok(Self {
            builder,
            imports,
            asm,
            line_labels,
            end_label,
            return_label,
            dispatch_label,
            uses_computed_dispatch: false,
            ordered_lines,
            gosub_returns: Vec::new(),
            for_loops: Vec::new(),
            ranges: Vec::new(),
            r_shift16,
            r_zero,
            r_one,
        })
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

    /// Sign-extend the low 16 bits of an `I32` register to emulate exact 16-bit
    /// signed Tiny BASIC arithmetic (`(x << 16) >> 16`).
    fn wrap_i16(&mut self, val: Reg) -> Reg {
        let shifted = self.asm.alloc_register(ValueType::I32);
        let wrapped = self.asm.alloc_register(ValueType::I32);
        self.asm.i32_shl(shifted, val, self.r_shift16);
        self.asm.i32_shr(wrapped, shifted, self.r_shift16);
        wrapped
    }

    fn emit_expr(&mut self, expr: &Expr) -> Reg {
        match &expr.kind {
            ExprKind::Number(n) => {
                let dst = self.asm.alloc_register(ValueType::I32);
                self.note_span(&expr.range);
                self.asm.const_i32(dst, i32::from(*n));
                dst
            }
            ExprKind::Var(v) => {
                let dst = self.asm.alloc_register(ValueType::I32);
                self.note_span(&expr.range);
                self.asm.global_get(dst, u32::from(*v));
                dst
            }
            ExprKind::Array(idx_expr) => {
                let idx = self.emit_expr(idx_expr);
                let dst = self.asm.alloc_register(ValueType::I32);
                self.note_span(&expr.range);
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.arr_get,
                    Reg::EFFECT,
                    &[idx],
                    &[dst],
                );
                dst
            }
            ExprKind::Rnd(arg_expr) => {
                let arg = self.emit_expr(arg_expr);
                let dst = self.asm.alloc_register(ValueType::I32);
                self.note_span(&expr.range);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.rnd, Reg::EFFECT, &[arg], &[dst]);
                dst
            }
            ExprKind::Abs(arg_expr) => {
                let v = self.emit_expr(arg_expr);
                let is_neg = self.asm.alloc_register(ValueType::Bool);
                let neg_v = self.asm.alloc_register(ValueType::I32);
                let out = self.asm.alloc_register(ValueType::I32);
                self.note_span(&expr.range);
                self.asm.i32_lt(is_neg, v, self.r_zero);
                self.asm.i32_sub(neg_v, self.r_zero, v);
                let wrapped_neg = self.wrap_i16(neg_v);
                self.asm.select(out, is_neg, wrapped_neg, v);
                out
            }
            ExprKind::Size => {
                let dst = self.asm.alloc_register(ValueType::I32);
                self.note_span(&expr.range);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.size, Reg::EFFECT, &[], &[dst]);
                dst
            }
            ExprKind::Neg(inner) => {
                let v = self.emit_expr(inner);
                let raw = self.asm.alloc_register(ValueType::I32);
                self.note_span(&expr.range);
                self.asm.i32_sub(raw, self.r_zero, v);
                self.wrap_i16(raw)
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let a = self.emit_expr(lhs);
                let b = self.emit_expr(rhs);
                let raw = self.asm.alloc_register(ValueType::I32);
                self.note_span(&expr.range);
                match op {
                    BinOp::Add => {
                        self.asm.i32_add(raw, a, b);
                    }
                    BinOp::Sub => {
                        self.asm.i32_sub(raw, a, b);
                    }
                    BinOp::Mul => {
                        self.asm.i32_mul(raw, a, b);
                    }
                    BinOp::Div => {
                        self.asm.i32_div(raw, a, b);
                    }
                }
                self.wrap_i16(raw)
            }
            ExprKind::Rel { op, lhs, rhs } => {
                let a = self.emit_expr(lhs);
                let b = self.emit_expr(rhs);
                self.note_span(&expr.range);
                let cond = self.emit_relop(a, *op, b);
                let out = self.asm.alloc_register(ValueType::I32);
                self.asm.select(out, cond, self.r_one, self.r_zero);
                out
            }
        }
    }

    fn emit_relop(&mut self, lhs: Reg, op: RelOp, rhs: Reg) -> Reg {
        let cond = self.asm.alloc_register(ValueType::Bool);
        match op {
            RelOp::Eq => {
                self.asm.i32_eq(cond, lhs, rhs);
                cond
            }
            RelOp::Ne => {
                let eq = self.asm.alloc_register(ValueType::Bool);
                self.asm.i32_eq(eq, lhs, rhs);
                self.asm.bool_not(cond, eq);
                cond
            }
            RelOp::Lt => {
                self.asm.i32_lt(cond, lhs, rhs);
                cond
            }
            RelOp::Le => {
                self.asm.i32_le(cond, lhs, rhs);
                cond
            }
            RelOp::Gt => {
                self.asm.i32_gt(cond, lhs, rhs);
                cond
            }
            RelOp::Ge => {
                self.asm.i32_ge(cond, lhs, rhs);
                cond
            }
        }
    }

    fn emit_store_lvalue(&mut self, target: &LValue, val: Reg, range: &Range<usize>) {
        match target {
            LValue::Var(v) => {
                self.note_span(range);
                self.asm.global_set(u32::from(*v), val);
            }
            LValue::Array(idx_expr) => {
                let idx = self.emit_expr(idx_expr);
                self.note_span(range);
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.arr_set,
                    Reg::EFFECT,
                    &[idx, val],
                    &[],
                );
            }
        }
    }

    /// Returns `true` if executing `stmts` immediately executes `RETURN`
    /// (ignoring leading `REM` comments).
    fn starts_with_return(stmts: &[Stmt]) -> bool {
        for stmt in stmts {
            match stmt {
                Stmt::Rem(_) => continue,
                Stmt::Return => return true,
                _ => return false,
            }
        }
        false
    }

    /// Emit a slice of statements in sequence; returns `true` if control can fall through to `next_label`.
    /// `next_is_return` is `true` when falling through to `next_label` immediately executes `RETURN`,
    /// enabling tail-call `GOSUB` optimization (`GOSUB target` -> direct jump with zero stack growth!).
    fn emit_stmt_seq(
        &mut self,
        stmts: &[Stmt],
        range: &Range<usize>,
        next_label: Label,
        next_is_return: bool,
    ) -> Result<bool, CompileError> {
        for (i, stmt) in stmts.iter().enumerate() {
            let is_last = i + 1 == stmts.len();
            let after_lbl = if is_last {
                next_label
            } else {
                self.asm.label()
            };
            let tail_return = if is_last {
                next_is_return
            } else {
                Self::starts_with_return(&stmts[i + 1..])
            };
            let falls = self.emit_stmt(stmt, range, after_lbl, tail_return)?;
            if !is_last {
                if falls {
                    self.asm.jmp(after_lbl);
                }
                self.asm
                    .place(after_lbl)
                    .expect("compiler label placement succeeds");
            } else {
                return Ok(falls);
            }
        }
        unreachable!("grammar guarantees non-empty statement list")
    }

    /// Emit `stmt`. Returns `true` if control can fall through to `next_label`.
    fn emit_stmt(
        &mut self,
        stmt: &Stmt,
        range: &Range<usize>,
        next_label: Label,
        next_is_return: bool,
    ) -> Result<bool, CompileError> {
        match stmt {
            Stmt::Rem(_) => Ok(true),
            Stmt::Print { items, newline } => {
                // Reset numeric field width to 0 at start of each PRINT statement
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.print_set_width,
                    Reg::EFFECT,
                    &[self.r_zero],
                    &[],
                );
                for item in items {
                    match item {
                        PrintElem::Tab => {
                            self.note_span(range);
                            self.asm.host_call(
                                Reg::EFFECT,
                                self.imports.print_spc,
                                Reg::EFFECT,
                                &[],
                                &[],
                            );
                        }
                        PrintElem::Width(w_expr) => {
                            let w = self.emit_expr(w_expr);
                            self.note_span(&w_expr.range);
                            self.asm.host_call(
                                Reg::EFFECT,
                                self.imports.print_set_width,
                                Reg::EFFECT,
                                &[w],
                                &[],
                            );
                        }
                        PrintElem::Str(s) => {
                            let cid = self.builder.const_str(s);
                            let r = self.asm.alloc_register(ValueType::Str);
                            self.note_span(range);
                            self.asm.const_pool(r, cid);
                            self.asm.host_call(
                                Reg::EFFECT,
                                self.imports.print_str,
                                Reg::EFFECT,
                                &[r],
                                &[],
                            );
                        }
                        PrintElem::Expr(e) => {
                            let r = self.emit_expr(e);
                            self.note_span(&e.range);
                            self.asm.host_call(
                                Reg::EFFECT,
                                self.imports.print_num,
                                Reg::EFFECT,
                                &[r],
                                &[],
                            );
                        }
                    }
                }
                if *newline {
                    self.note_span(range);
                    self.asm
                        .host_call(Reg::EFFECT, self.imports.print_nl, Reg::EFFECT, &[], &[]);
                }
                Ok(true)
            }
            Stmt::Let(assigns) => {
                for (target, expr) in assigns {
                    let val = self.emit_expr(expr);
                    self.emit_store_lvalue(target, val, range);
                }
                Ok(true)
            }
            Stmt::Input(items) => {
                for item in items {
                    match item {
                        InputItem::Prompt(s) => {
                            let cid = self.builder.const_str(s);
                            let r = self.asm.alloc_register(ValueType::Str);
                            self.note_span(range);
                            self.asm.const_pool(r, cid);
                            self.asm.host_call(
                                Reg::EFFECT,
                                self.imports.print_str,
                                Reg::EFFECT,
                                &[r],
                                &[],
                            );
                        }
                        InputItem::Target(lv) => {
                            let raw = self.asm.alloc_register(ValueType::I32);
                            self.note_span(range);
                            self.asm.host_call(
                                Reg::EFFECT,
                                self.imports.input_num,
                                Reg::EFFECT,
                                &[],
                                &[raw],
                            );
                            let wrapped = self.wrap_i16(raw);
                            self.emit_store_lvalue(lv, wrapped, range);
                        }
                    }
                }
                Ok(true)
            }
            Stmt::For {
                var,
                start,
                limit,
                step,
            } => {
                let r_start = self.emit_expr(start);
                let r_limit = self.emit_expr(limit);
                let r_step = if let Some(step_expr) = step {
                    self.emit_expr(step_expr)
                } else {
                    self.r_one
                };
                self.note_span(range);
                self.asm.global_set(u32::from(*var), r_start);

                let site_id =
                    i32::try_from(self.for_loops.len() + 1).expect("FOR loop count fits in i32");
                let body_lbl = self.asm.label_named(&format!("for_body_{site_id}"));
                self.for_loops.push(body_lbl);

                let r_var = self.asm.alloc_register(ValueType::I32);
                let r_site = self.asm.alloc_register(ValueType::I32);
                self.asm.const_i32(r_var, i32::from(*var));
                self.asm.const_i32(r_site, site_id);
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.for_push,
                    Reg::EFFECT,
                    &[r_var, r_limit, r_step, r_site],
                    &[],
                );
                // Fall into the first iteration body right after FOR
                self.asm.jmp(body_lbl);
                self.asm
                    .place(body_lbl)
                    .expect("compiler label placement succeeds");
                Ok(true)
            }
            Stmt::Next(var) => {
                let r_var = self.asm.alloc_register(ValueType::I32);
                let r_cur = self.asm.alloc_register(ValueType::I32);
                let r_new = self.asm.alloc_register(ValueType::I32);
                let r_site = self.asm.alloc_register(ValueType::I32);
                self.note_span(range);
                self.asm.const_i32(r_var, i32::from(*var));
                self.asm.global_get(r_cur, u32::from(*var));
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.for_step,
                    Reg::EFFECT,
                    &[r_var, r_cur],
                    &[r_new, r_site],
                );
                // Update loop variable
                self.asm.global_set(u32::from(*var), r_new);

                // Site zero completes the loop. Negative and unknown sites are invalid.
                let invalid = self.asm.label();
                let mut targets = vec![next_label];
                targets.extend_from_slice(&self.for_loops);
                self.asm.br_table(r_site, &targets, invalid);
                self.asm.place(invalid).expect("invalid NEXT site");
                self.asm.trap(TRAP_BAD_NEXT);
                Ok(false)
            }
            Stmt::Goto(target_expr) => {
                if let ExprKind::Number(n) = target_expr.kind {
                    let target = u16::try_from(n).ok();
                    let Some(lbl) = target.and_then(|t| self.line_labels.get(&t).copied()) else {
                        return Err(CompileError {
                            message: format!("GOTO target line {n} does not exist"),
                            range: Some(range.clone()),
                        });
                    };
                    self.note_span(range);
                    self.asm.jmp(lbl);
                } else {
                    let r_target = self.emit_expr(target_expr);
                    self.note_span(range);
                    self.asm.global_set(GLOBAL_DISPATCH_TARGET, r_target);
                    self.uses_computed_dispatch = true;
                    self.asm.jmp(self.dispatch_label);
                }
                Ok(false)
            }
            Stmt::Gosub(target_expr) => {
                let direct_lbl = if let ExprKind::Number(n) = target_expr.kind {
                    let target = u16::try_from(n).ok();
                    let Some(lbl) = target.and_then(|t| self.line_labels.get(&t).copied()) else {
                        return Err(CompileError {
                            message: format!("GOSUB target line {n} does not exist"),
                            range: Some(range.clone()),
                        });
                    };
                    Some(lbl)
                } else {
                    None
                };

                let computed_reg = if direct_lbl.is_none() {
                    Some(self.emit_expr(target_expr))
                } else {
                    None
                };

                // Tail-call GOSUB optimization: if control would immediately execute
                // `RETURN` upon returning from this `GOSUB`, jump directly to the
                // target subroutine without pushing a return address onto `gosub_stack`!
                if next_is_return {
                    self.note_span(range);
                    if let Some(lbl) = direct_lbl {
                        self.asm.jmp(lbl);
                    } else {
                        let r_target = computed_reg.expect("computed target register");
                        self.asm.global_set(GLOBAL_DISPATCH_TARGET, r_target);
                        self.uses_computed_dispatch = true;
                        self.asm.jmp(self.dispatch_label);
                    }
                    return Ok(false);
                }

                let site_id = i32::try_from(self.gosub_returns.len() + 1)
                    .expect("GOSUB site count fits in i32");
                let resume_lbl = self.asm.label_named(&format!("gosub_ret_{site_id}"));
                self.gosub_returns.push(resume_lbl);

                let r_id = self.asm.alloc_register(ValueType::I32);
                self.note_span(range);
                self.asm.const_i32(r_id, site_id);
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.push_ret,
                    Reg::EFFECT,
                    &[r_id],
                    &[],
                );

                if let Some(lbl) = direct_lbl {
                    self.asm.jmp(lbl);
                } else {
                    let r_target = computed_reg.expect("computed target register");
                    self.asm.global_set(GLOBAL_DISPATCH_TARGET, r_target);
                    self.uses_computed_dispatch = true;
                    self.asm.jmp(self.dispatch_label);
                }

                self.asm
                    .place(resume_lbl)
                    .expect("compiler label placement succeeds");
                Ok(true)
            }
            Stmt::Return => {
                self.note_span(range);
                self.asm.jmp(self.return_label);
                Ok(false)
            }
            Stmt::End | Stmt::Stop => {
                self.note_span(range);
                self.asm.jmp(self.end_label);
                Ok(false)
            }
            Stmt::If { cond, then_stmts } => {
                let cond_reg = match &cond.kind {
                    ExprKind::Rel { lhs, op, rhs } => {
                        let a = self.emit_expr(lhs);
                        let b = self.emit_expr(rhs);
                        self.note_span(range);
                        self.emit_relop(a, *op, b)
                    }
                    _ => {
                        let v = self.emit_expr(cond);
                        self.note_span(range);
                        self.emit_relop(v, RelOp::Ne, self.r_zero)
                    }
                };
                let then_lbl = self.asm.label();
                self.asm.br(cond_reg, then_lbl, next_label);
                self.asm
                    .place(then_lbl)
                    .expect("compiler label placement succeeds");
                let falls = self.emit_stmt_seq(then_stmts, range, next_label, next_is_return)?;
                if falls {
                    self.asm.jmp(next_label);
                }
                Ok(false)
            }
        }
    }

    fn emit_lines(&mut self, lines: &[Line]) -> Result<(), CompileError> {
        if let Some(first) = lines.first() {
            let first_lbl = self.line_labels[&first.number];
            self.asm.jmp(first_lbl);
        } else {
            self.asm.jmp(self.end_label);
        }

        for (idx, line) in lines.iter().enumerate() {
            let this_lbl = self.line_labels[&line.number];
            let next_line = lines.get(idx + 1);
            let next_lbl = next_line
                .map(|l| self.line_labels[&l.number])
                .unwrap_or(self.end_label);
            let next_is_return = lines[idx + 1..]
                .iter()
                .find(|l| !l.stmts.iter().all(|st| matches!(st, Stmt::Rem(_))))
                .is_some_and(|l| Self::starts_with_return(&l.stmts));

            self.asm
                .place(this_lbl)
                .expect("compiler label placement succeeds");
            let falls = self.emit_stmt_seq(&line.stmts, &line.range, next_lbl, next_is_return)?;
            if falls {
                self.asm.jmp(next_lbl);
            }
        }

        // Emit shared RETURN dispatch block
        self.asm
            .place(self.return_label)
            .expect("compiler label placement succeeds");
        if self.gosub_returns.is_empty() {
            self.asm.trap(TRAP_BAD_RETURN);
        } else {
            let ret_id = self.asm.alloc_register(ValueType::I32);
            self.asm.host_call(
                Reg::EFFECT,
                self.imports.pop_ret,
                Reg::EFFECT,
                &[],
                &[ret_id],
            );
            let invalid = self.asm.label();
            let mut targets = vec![invalid];
            targets.extend_from_slice(&self.gosub_returns);
            self.asm.br_table(ret_id, &targets, invalid);
            self.asm.place(invalid).expect("invalid RETURN site");
            self.asm.trap(TRAP_BAD_RETURN);
        }

        // Emit shared computed GOTO/GOSUB target dispatch block
        self.asm
            .place(self.dispatch_label)
            .expect("compiler label placement succeeds");
        if !self.uses_computed_dispatch || self.ordered_lines.is_empty() {
            self.asm.trap(TRAP_BAD_TARGET);
        } else {
            let target_reg = self.asm.alloc_register(ValueType::I32);
            self.asm.global_get(target_reg, GLOBAL_DISPATCH_TARGET);
            let lines = self.ordered_lines.clone();
            for (line_num, target_lbl) in lines {
                let c_num = self.asm.alloc_register(ValueType::I32);
                let is_match = self.asm.alloc_register(ValueType::Bool);
                let next_check = self.asm.label();
                self.asm.const_i32(c_num, i32::from(line_num));
                self.asm.i32_eq(is_match, target_reg, c_num);
                self.asm.br(is_match, target_lbl, next_check);
                self.asm
                    .place(next_check)
                    .expect("compiler label placement succeeds");
            }
            self.asm.trap(TRAP_BAD_TARGET);
        }

        // Emit unified END block
        self.asm
            .place(self.end_label)
            .expect("compiler label placement succeeds");
        self.asm.ret(Reg::EFFECT, &[]);
        Ok(())
    }

    fn finish(mut self, name: String, source: String) -> Result<CompiledBasic, CompileError> {
        let entry = self
            .builder
            .push_function_checked(
                self.asm,
                FunctionSig {
                    arg_types: vec![],
                    ret_types: vec![],
                },
            )
            .expect("compiler emits valid function bytecode");
        let _ = self.builder.set_function_name(entry, "main");
        let verified = self
            .builder
            .build_verified()
            .expect("compiler emits valid execution_tape bytecode");
        let program = verified.module().clone();
        let mappings = self
            .ranges
            .into_iter()
            .map(|(pc, range)| SourceMapping {
                location: CodeLocation { func: entry, pc },
                document: SourceId(0),
                range,
            })
            .collect();
        let source_map = SourceMap::new(
            &program,
            vec![SourceDocument { name, text: source }],
            mappings,
            SourceLimits::default(),
        )
        .expect("compiler emits valid SourceMap spans");
        Ok(CompiledBasic {
            program,
            verified,
            source_map,
        })
    }
}

/// Compile a parsed Tiny BASIC program into verified `execution_tape` bytecode.
pub fn compile_program(
    name: impl Into<String>,
    source: impl Into<String>,
    program: &BasicProgram,
) -> Result<CompiledBasic, CompileError> {
    let name = name.into();
    let source = source.into();
    let mut compiler = Compiler::new(&name, program)?;
    compiler.emit_lines(&program.lines)?;
    compiler.finish(name, source)
}
