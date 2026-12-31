//! Compiles Logo (`TO ... END` procedures, `REPEAT`, `IF`/`IFELSE`, `MAKE`,
//! turtle commands, and native 64-bit floating-point arithmetic/trig) directly
//! to verified `execution_tape` bytecode with exact `SourceMap` spans!
//!
//! Architecture:
//! - Every Logo numeric value is a native `execution_tape` `ValueType::F64`.
//! - Every `TO NAME :p1 :p2 ... END` procedure compiles to its own native
//!   `execution_tape` function (`FuncId`) taking `params.len()` `F64` arguments,
//!   so recursive procedures (like fractals, Koch snowflakes, Hilbert curves,
//!   spiral trees) use real `execution_tape` call frames and native `f64` math!
//! - All arithmetic (`+`, `-`, `*`, `/`, unary `-`), comparisons (`=`, `<>`,
//!   `<`, `<=`, `>`, `>=`), and math functions (`SIN`, `COS`, `SQRT`, `ABS`,
//!   `INT`, `ROUND`) compile directly to native `execution_tape` `f64_*` SSA
//!   instructions!
//! - Turtle motion, pen state, colors, `MAKE` globals, `REPCOUNT` stack,
//!   `RANDOM`, and `PRINT` use narrow typed host calls (`logo.*`), keeping
//!   turtle drawings completely deterministic and inspectable.

use crate::ast::{
    BinOp, ColorSpec, Expr, ExprKind, LogoProgram, MathOp, PrintArg, ProcDef, RelOp, Stmt, StmtKind,
};
use execution_tape::asm::{Asm, FunctionSig, ModuleBuilder, Reg};
use execution_tape::host::HostSig;
use execution_tape::module::{HostSigId, Module, Pc, ValueType};
use execution_tape::source::{SourceDocument, SourceId, SourceLimits, SourceMap, SourceMapping};
use execution_tape::trace::CodeLocation;
use execution_tape::value::FuncId;
use execution_tape::verifier::VerifiedModule;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt;
use std::ops::Range;

/// Host ABI symbols used by compiled Logo tapes.
pub const SYM_FD: &str = "logo.fd";
pub const SYM_RT: &str = "logo.rt";
pub const SYM_PEN: &str = "logo.pen";
pub const SYM_HOME: &str = "logo.home";
pub const SYM_CLEAR: &str = "logo.clear";
pub const SYM_SHOW_TURTLE: &str = "logo.show_turtle";
pub const SYM_SETXY: &str = "logo.setxy";
pub const SYM_SETX: &str = "logo.setx";
pub const SYM_SETY: &str = "logo.sety";
pub const SYM_SETH: &str = "logo.seth";
pub const SYM_SET_COLOR_IDX: &str = "logo.set_color_idx";
pub const SYM_SET_COLOR_NAME: &str = "logo.set_color_name";
pub const SYM_SET_COLOR_RGB: &str = "logo.set_color_rgb";
pub const SYM_SET_PENSIZE: &str = "logo.set_pensize";
pub const SYM_ARC: &str = "logo.arc";
pub const SYM_XCOR: &str = "logo.xcor";
pub const SYM_YCOR: &str = "logo.ycor";
pub const SYM_HEADING: &str = "logo.heading";
pub const SYM_RANDOM: &str = "logo.random";
pub const SYM_REP_PUSH: &str = "logo.rep_push";
pub const SYM_REP_SET: &str = "logo.rep_set";
pub const SYM_REP_POP: &str = "logo.rep_pop";
pub const SYM_REPCOUNT: &str = "logo.repcount";
pub const SYM_GLOBAL_SET: &str = "logo.global_set";
pub const SYM_GLOBAL_GET: &str = "logo.global_get";
pub const SYM_PRINT_NUM: &str = "logo.print_num";
pub const SYM_PRINT_STR: &str = "logo.print_str";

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

/// A compiled and statically verified Logo tape + its exact source map.
pub struct CompiledLogo {
    pub program: Module,
    pub verified: VerifiedModule,
    pub source_map: SourceMap,
}

#[derive(Clone, Copy)]
struct HostImports {
    fd: HostSigId,
    rt: HostSigId,
    pen: HostSigId,
    home: HostSigId,
    clear: HostSigId,
    show_turtle: HostSigId,
    setxy: HostSigId,
    setx: HostSigId,
    sety: HostSigId,
    seth: HostSigId,
    set_color_idx: HostSigId,
    set_color_name: HostSigId,
    set_color_rgb: HostSigId,
    set_pensize: HostSigId,
    arc: HostSigId,
    xcor: HostSigId,
    ycor: HostSigId,
    heading: HostSigId,
    random: HostSigId,
    rep_push: HostSigId,
    rep_set: HostSigId,
    rep_pop: HostSigId,
    repcount: HostSigId,
    global_set: HostSigId,
    global_get: HostSigId,
    print_num: HostSigId,
    print_str: HostSigId,
}

#[derive(Clone, Copy, Debug)]
struct ProcInfo {
    fid: FuncId,
    arity: usize,
}

struct FunctionEmitter<'a> {
    builder: &'a mut ModuleBuilder,
    imports: HostImports,
    procs: &'a HashMap<String, ProcInfo>,
    asm: Asm,
    /// Parameter name -> register holding its `F64` value (`Reg(1..=arity)`).
    params: HashMap<String, Reg>,
    /// Ordered parameter registers (`Reg(1..=arity)`) for self-tail-call updates.
    param_regs: Vec<Reg>,
    /// `(proc_name, entry_label)` when compiling a named `TO ... END` procedure,
    /// enabling O(1)-stack self-tail-call optimization (`jmp entry_label`).
    self_tail: Option<(String, execution_tape::asm::Label)>,
    ranges: SpanMappings,
    r_zero: Reg,
    r_one: Reg,
    r_deg2rad: Reg,
}

impl<'a> FunctionEmitter<'a> {
    fn new(
        builder: &'a mut ModuleBuilder,
        imports: HostImports,
        procs: &'a HashMap<String, ProcInfo>,
        proc_name: Option<&str>,
        param_names: &[String],
    ) -> Result<Self, CompileError> {
        let mut asm = Asm::new();
        let mut reg_types = vec![ValueType::Unit];
        let mut params = HashMap::new();
        let mut param_regs = Vec::with_capacity(param_names.len());
        for (i, name) in param_names.iter().enumerate() {
            reg_types.push(ValueType::F64);
            let r = Reg((i + 1) as u32);
            params.insert(name.clone(), r);
            param_regs.push(r);
        }
        asm.set_register_types(reg_types);

        let r_zero = asm.alloc_register(ValueType::F64);
        let r_one = asm.alloc_register(ValueType::F64);
        let r_deg2rad = asm.alloc_register(ValueType::F64);
        asm.const_f64(r_zero, 0.0);
        asm.const_f64(r_one, 1.0);
        asm.const_f64(r_deg2rad, PI / 180.0);

        let self_tail = if let Some(name) = proc_name {
            let entry_lbl = asm.label();
            asm.jmp(entry_lbl);
            asm.place(entry_lbl)
                .expect("compiler label placement succeeds");
            Some((name.to_string(), entry_lbl))
        } else {
            None
        };

        Ok(Self {
            builder,
            imports,
            procs,
            asm,
            params,
            param_regs,
            self_tail,
            ranges: Vec::new(),
            r_zero,
            r_one,
            r_deg2rad,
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

    fn const_str_reg(&mut self, s: &str) -> Reg {
        let cid = self.builder.const_str(s);
        let r = self.asm.alloc_register(ValueType::Str);
        self.asm.const_pool(r, cid);
        r
    }

    fn emit_expr(&mut self, expr: &Expr) -> Result<Reg, CompileError> {
        self.note_span(&expr.range);
        match &expr.kind {
            ExprKind::Number(n) => {
                let dst = self.asm.alloc_register(ValueType::F64);
                self.asm.const_f64(dst, *n);
                Ok(dst)
            }
            ExprKind::Var(name) => {
                if let Some(&r) = self.params.get(name) {
                    return Ok(r);
                }
                let r_name = self.const_str_reg(name);
                let dst = self.asm.alloc_register(ValueType::F64);
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.global_get,
                    Reg::EFFECT,
                    &[r_name],
                    &[dst],
                );
                Ok(dst)
            }
            ExprKind::Repcount => {
                let dst = self.asm.alloc_register(ValueType::F64);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.repcount, Reg::EFFECT, &[], &[dst]);
                Ok(dst)
            }
            ExprKind::XCor => {
                let dst = self.asm.alloc_register(ValueType::F64);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.xcor, Reg::EFFECT, &[], &[dst]);
                Ok(dst)
            }
            ExprKind::YCor => {
                let dst = self.asm.alloc_register(ValueType::F64);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.ycor, Reg::EFFECT, &[], &[dst]);
                Ok(dst)
            }
            ExprKind::Heading => {
                let dst = self.asm.alloc_register(ValueType::F64);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.heading, Reg::EFFECT, &[], &[dst]);
                Ok(dst)
            }
            ExprKind::Neg(inner) => {
                let v = self.emit_expr(inner)?;
                let dst = self.asm.alloc_register(ValueType::F64);
                self.asm.f64_neg(dst, v);
                Ok(dst)
            }
            ExprKind::Math { op, arg } => {
                let v = self.emit_expr(arg)?;
                let dst = self.asm.alloc_register(ValueType::F64);
                match op {
                    MathOp::Sin => {
                        // Logo SIN/COS take degrees!
                        let rad = self.asm.alloc_register(ValueType::F64);
                        self.asm.f64_mul(rad, v, self.r_deg2rad);
                        self.asm.f64_sin(dst, rad);
                    }
                    MathOp::Cos => {
                        let rad = self.asm.alloc_register(ValueType::F64);
                        self.asm.f64_mul(rad, v, self.r_deg2rad);
                        self.asm.f64_cos(dst, rad);
                    }
                    MathOp::Sqrt => {
                        self.asm.f64_sqrt(dst, v);
                    }
                    MathOp::Abs => {
                        self.asm.f64_abs(dst, v);
                    }
                    MathOp::Int => {
                        self.asm.f64_trunc(dst, v);
                    }
                    MathOp::Round => {
                        self.asm.f64_round_half_away(dst, v);
                    }
                    MathOp::Random => {
                        self.asm.host_call(
                            Reg::EFFECT,
                            self.imports.random,
                            Reg::EFFECT,
                            &[v],
                            &[dst],
                        );
                    }
                }
                Ok(dst)
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let a = self.emit_expr(lhs)?;
                let b = self.emit_expr(rhs)?;
                let dst = self.asm.alloc_register(ValueType::F64);
                match op {
                    BinOp::Add => {
                        self.asm.f64_add(dst, a, b);
                    }
                    BinOp::Sub => {
                        self.asm.f64_sub(dst, a, b);
                    }
                    BinOp::Mul => {
                        self.asm.f64_mul(dst, a, b);
                    }
                    BinOp::Div => {
                        self.asm.f64_div(dst, a, b);
                    }
                }
                Ok(dst)
            }
            ExprKind::Rel { op, lhs, rhs } => {
                let a = self.emit_expr(lhs)?;
                let b = self.emit_expr(rhs)?;
                let cond = self.emit_relop(a, *op, b);
                let dst = self.asm.alloc_register(ValueType::F64);
                self.asm.select(dst, cond, self.r_one, self.r_zero);
                Ok(dst)
            }
        }
    }

    fn emit_relop(&mut self, lhs: Reg, op: RelOp, rhs: Reg) -> Reg {
        let cond = self.asm.alloc_register(ValueType::Bool);
        match op {
            RelOp::Eq => {
                self.asm.f64_eq(cond, lhs, rhs);
                cond
            }
            RelOp::Ne => {
                let eq = self.asm.alloc_register(ValueType::Bool);
                self.asm.f64_eq(eq, lhs, rhs);
                self.asm.bool_not(cond, eq);
                cond
            }
            RelOp::Lt => {
                self.asm.f64_lt(cond, lhs, rhs);
                cond
            }
            RelOp::Le => {
                self.asm.f64_le(cond, lhs, rhs);
                cond
            }
            RelOp::Gt => {
                self.asm.f64_gt(cond, lhs, rhs);
                cond
            }
            RelOp::Ge => {
                self.asm.f64_ge(cond, lhs, rhs);
                cond
            }
        }
    }

    fn emit_stmts(&mut self, stmts: &[Stmt], in_tail: bool) -> Result<(), CompileError> {
        let last = stmts.len().saturating_sub(1);
        for (idx, stmt) in stmts.iter().enumerate() {
            self.emit_stmt(stmt, in_tail && idx == last)?;
        }
        Ok(())
    }

    fn emit_stmt(&mut self, stmt: &Stmt, in_tail: bool) -> Result<(), CompileError> {
        self.note_span(&stmt.range);
        match &stmt.kind {
            StmtKind::Forward(e) => {
                let d = self.emit_expr(e)?;
                self.asm
                    .host_call(Reg::EFFECT, self.imports.fd, Reg::EFFECT, &[d], &[]);
            }
            StmtKind::Back(e) => {
                let d = self.emit_expr(e)?;
                let neg = self.asm.alloc_register(ValueType::F64);
                self.asm.f64_neg(neg, d);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.fd, Reg::EFFECT, &[neg], &[]);
            }
            StmtKind::Right(e) => {
                let a = self.emit_expr(e)?;
                self.asm
                    .host_call(Reg::EFFECT, self.imports.rt, Reg::EFFECT, &[a], &[]);
            }
            StmtKind::Left(e) => {
                let a = self.emit_expr(e)?;
                let neg = self.asm.alloc_register(ValueType::F64);
                self.asm.f64_neg(neg, a);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.rt, Reg::EFFECT, &[neg], &[]);
            }
            StmtKind::PenUp => {
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.const_bool(b, false);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.pen, Reg::EFFECT, &[b], &[]);
            }
            StmtKind::PenDown => {
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.const_bool(b, true);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.pen, Reg::EFFECT, &[b], &[]);
            }
            StmtKind::Home => {
                self.asm
                    .host_call(Reg::EFFECT, self.imports.home, Reg::EFFECT, &[], &[]);
            }
            StmtKind::ClearScreen => {
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.const_bool(b, true);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.clear, Reg::EFFECT, &[b], &[]);
            }
            StmtKind::Clean => {
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.const_bool(b, false);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.clear, Reg::EFFECT, &[b], &[]);
            }
            StmtKind::HideTurtle => {
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.const_bool(b, false);
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.show_turtle,
                    Reg::EFFECT,
                    &[b],
                    &[],
                );
            }
            StmtKind::ShowTurtle => {
                let b = self.asm.alloc_register(ValueType::Bool);
                self.asm.const_bool(b, true);
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.show_turtle,
                    Reg::EFFECT,
                    &[b],
                    &[],
                );
            }
            StmtKind::SetXY(xe, ye) => {
                let x = self.emit_expr(xe)?;
                let y = self.emit_expr(ye)?;
                self.asm
                    .host_call(Reg::EFFECT, self.imports.setxy, Reg::EFFECT, &[x, y], &[]);
            }
            StmtKind::SetX(xe) => {
                let x = self.emit_expr(xe)?;
                self.asm
                    .host_call(Reg::EFFECT, self.imports.setx, Reg::EFFECT, &[x], &[]);
            }
            StmtKind::SetY(ye) => {
                let y = self.emit_expr(ye)?;
                self.asm
                    .host_call(Reg::EFFECT, self.imports.sety, Reg::EFFECT, &[y], &[]);
            }
            StmtKind::SetHeading(he) => {
                let h = self.emit_expr(he)?;
                self.asm
                    .host_call(Reg::EFFECT, self.imports.seth, Reg::EFFECT, &[h], &[]);
            }
            StmtKind::SetPenColor(spec) => match spec {
                ColorSpec::Index(e) => {
                    let idx = self.emit_expr(e)?;
                    self.asm.host_call(
                        Reg::EFFECT,
                        self.imports.set_color_idx,
                        Reg::EFFECT,
                        &[idx],
                        &[],
                    );
                }
                ColorSpec::Named(name) => {
                    let rn = self.const_str_reg(name);
                    self.asm.host_call(
                        Reg::EFFECT,
                        self.imports.set_color_name,
                        Reg::EFFECT,
                        &[rn],
                        &[],
                    );
                }
                ColorSpec::Rgb(re, ge, be) => {
                    let r = self.emit_expr(re)?;
                    let g = self.emit_expr(ge)?;
                    let b = self.emit_expr(be)?;
                    self.asm.host_call(
                        Reg::EFFECT,
                        self.imports.set_color_rgb,
                        Reg::EFFECT,
                        &[r, g, b],
                        &[],
                    );
                }
            },
            StmtKind::SetPenSize(e) => {
                let w = self.emit_expr(e)?;
                self.asm.host_call(
                    Reg::EFFECT,
                    self.imports.set_pensize,
                    Reg::EFFECT,
                    &[w],
                    &[],
                );
            }
            StmtKind::Arc { angle, radius } => {
                let a = self.emit_expr(angle)?;
                let r = self.emit_expr(radius)?;
                self.asm
                    .host_call(Reg::EFFECT, self.imports.arc, Reg::EFFECT, &[a, r], &[]);
            }
            StmtKind::Make { name, value } => {
                let v = self.emit_expr(value)?;
                if let Some(&param_reg) = self.params.get(name) {
                    self.asm.mov(param_reg, v);
                } else {
                    let rn = self.const_str_reg(name);
                    self.asm.host_call(
                        Reg::EFFECT,
                        self.imports.global_set,
                        Reg::EFFECT,
                        &[rn, v],
                        &[],
                    );
                }
            }
            StmtKind::Repeat { count, body } => {
                let raw_n = self.emit_expr(count)?;
                let limit = self.asm.alloc_register(ValueType::F64);
                self.asm.f64_trunc(limit, raw_n);

                let idx = self.asm.alloc_register(ValueType::F64);
                self.asm.mov(idx, self.r_one);
                self.asm
                    .host_call(Reg::EFFECT, self.imports.rep_push, Reg::EFFECT, &[], &[]);

                let top_lbl = self.asm.label();
                let body_lbl = self.asm.label();
                let end_lbl = self.asm.label();
                self.asm.jmp(top_lbl);

                self.place(top_lbl, &stmt.range)?;
                let keep = self.asm.alloc_register(ValueType::Bool);
                self.asm.f64_le(keep, idx, limit);
                self.asm.br(keep, body_lbl, end_lbl);

                self.place(body_lbl, &stmt.range)?;
                self.asm
                    .host_call(Reg::EFFECT, self.imports.rep_set, Reg::EFFECT, &[idx], &[]);
                self.emit_stmts(body, false)?;
                let next_idx = self.asm.alloc_register(ValueType::F64);
                self.asm.f64_add(next_idx, idx, self.r_one);
                self.asm.mov(idx, next_idx);
                self.asm.jmp(top_lbl);

                self.place(end_lbl, &stmt.range)?;
                self.asm
                    .host_call(Reg::EFFECT, self.imports.rep_pop, Reg::EFFECT, &[], &[]);
            }
            StmtKind::If { cond, then_body } => {
                let cond_reg = self.emit_cond_bool(cond)?;
                let then_lbl = self.asm.label();
                let end_lbl = self.asm.label();
                self.asm.br(cond_reg, then_lbl, end_lbl);
                self.place(then_lbl, &stmt.range)?;
                self.emit_stmts(then_body, in_tail)?;
                self.asm.jmp(end_lbl);
                self.place(end_lbl, &stmt.range)?;
            }
            StmtKind::IfElse {
                cond,
                then_body,
                else_body,
            } => {
                let cond_reg = self.emit_cond_bool(cond)?;
                let then_lbl = self.asm.label();
                let else_lbl = self.asm.label();
                let end_lbl = self.asm.label();
                self.asm.br(cond_reg, then_lbl, else_lbl);
                self.place(then_lbl, &stmt.range)?;
                self.emit_stmts(then_body, in_tail)?;
                self.asm.jmp(end_lbl);
                self.place(else_lbl, &stmt.range)?;
                self.emit_stmts(else_body, in_tail)?;
                self.asm.jmp(end_lbl);
                self.place(end_lbl, &stmt.range)?;
            }
            StmtKind::Print(arg) => match arg {
                PrintArg::Text(s) => {
                    let rs = self.const_str_reg(s);
                    self.asm.host_call(
                        Reg::EFFECT,
                        self.imports.print_str,
                        Reg::EFFECT,
                        &[rs],
                        &[],
                    );
                }
                PrintArg::Expr(e) => {
                    let v = self.emit_expr(e)?;
                    self.asm
                        .host_call(Reg::EFFECT, self.imports.print_num, Reg::EFFECT, &[v], &[]);
                }
            },
            StmtKind::Output(e) => {
                let _v = self.emit_expr(e)?;
                self.asm.ret(Reg::EFFECT, &[]);
                let dead = self.asm.label();
                self.place(dead, &stmt.range)?;
            }
            StmtKind::Stop => {
                self.asm.ret(Reg::EFFECT, &[]);
                let dead = self.asm.label();
                self.place(dead, &stmt.range)?;
            }
            StmtKind::Call { callee, args } => {
                let Some(&info) = self.procs.get(callee) else {
                    return Err(CompileError {
                        message: format!("unknown Logo procedure '{callee}'"),
                        range: Some(stmt.range.clone()),
                    });
                };
                if args.len() != info.arity {
                    return Err(CompileError {
                        message: format!(
                            "procedure '{callee}' expects {} argument(s), got {}",
                            info.arity,
                            args.len()
                        ),
                        range: Some(stmt.range.clone()),
                    });
                }
                let mut arg_regs = Vec::with_capacity(args.len());
                for a in args {
                    arg_regs.push(self.emit_expr(a)?);
                }
                if in_tail
                    && let Some((ref self_name, entry_lbl)) = self.self_tail
                    && self_name == callee
                {
                    // Proper self-tail-call optimization: snapshot all new argument
                    // values into fresh temporaries first (so swapped params like
                    // `FOO :b :a` cannot clobber each other), update parameter
                    // registers, and jump back to procedure entry in O(1) stack!
                    let mut temps = Vec::with_capacity(arg_regs.len());
                    for r in arg_regs {
                        let tmp = self.asm.alloc_register(ValueType::F64);
                        self.asm.mov(tmp, r);
                        temps.push(tmp);
                    }
                    for (&dst, src) in self.param_regs.iter().zip(temps) {
                        self.asm.mov(dst, src);
                    }
                    self.asm.jmp(entry_lbl);
                    let dead = self.asm.label();
                    self.place(dead, &stmt.range)?;
                } else {
                    self.asm
                        .call(Reg::EFFECT, info.fid, Reg::EFFECT, &arg_regs, &[]);
                }
            }
        }
        Ok(())
    }

    fn emit_cond_bool(&mut self, cond: &Expr) -> Result<Reg, CompileError> {
        if let ExprKind::Rel { op, lhs, rhs } = &cond.kind {
            let a = self.emit_expr(lhs)?;
            let b = self.emit_expr(rhs)?;
            Ok(self.emit_relop(a, *op, b))
        } else {
            let v = self.emit_expr(cond)?;
            Ok(self.emit_relop(v, RelOp::Ne, self.r_zero))
        }
    }

    fn place(
        &mut self,
        lbl: execution_tape::asm::Label,
        _range: &Range<usize>,
    ) -> Result<(), CompileError> {
        self.asm
            .place(lbl)
            .expect("compiler label placement succeeds");
        Ok(())
    }

    fn finish(mut self, name: &str, arity: usize) -> Result<(FuncId, SpanMappings), CompileError> {
        self.asm.ret(Reg::EFFECT, &[]);
        let fid = self
            .builder
            .push_function_checked(
                self.asm,
                FunctionSig {
                    arg_types: vec![ValueType::F64; arity],
                    ret_types: vec![],
                },
            )
            .expect("compiler emits valid function bytecode");
        let _ = self.builder.set_function_name(fid, name);
        Ok((fid, self.ranges))
    }
}

fn declare_imports(builder: &mut ModuleBuilder) -> HostImports {
    let void_sig = || HostSig {
        args: vec![],
        rets: vec![],
    };
    let one_f64 = || HostSig {
        args: vec![ValueType::F64],
        rets: vec![],
    };
    let one_bool = || HostSig {
        args: vec![ValueType::Bool],
        rets: vec![],
    };
    let ret_f64 = || HostSig {
        args: vec![],
        rets: vec![ValueType::F64],
    };
    HostImports {
        fd: builder.host_sig_for(SYM_FD, one_f64()),
        rt: builder.host_sig_for(SYM_RT, one_f64()),
        pen: builder.host_sig_for(SYM_PEN, one_bool()),
        home: builder.host_sig_for(SYM_HOME, void_sig()),
        clear: builder.host_sig_for(SYM_CLEAR, one_bool()),
        show_turtle: builder.host_sig_for(SYM_SHOW_TURTLE, one_bool()),
        setxy: builder.host_sig_for(
            SYM_SETXY,
            HostSig {
                args: vec![ValueType::F64, ValueType::F64],
                rets: vec![],
            },
        ),
        setx: builder.host_sig_for(SYM_SETX, one_f64()),
        sety: builder.host_sig_for(SYM_SETY, one_f64()),
        seth: builder.host_sig_for(SYM_SETH, one_f64()),
        set_color_idx: builder.host_sig_for(SYM_SET_COLOR_IDX, one_f64()),
        set_color_name: builder.host_sig_for(
            SYM_SET_COLOR_NAME,
            HostSig {
                args: vec![ValueType::Str],
                rets: vec![],
            },
        ),
        set_color_rgb: builder.host_sig_for(
            SYM_SET_COLOR_RGB,
            HostSig {
                args: vec![ValueType::F64, ValueType::F64, ValueType::F64],
                rets: vec![],
            },
        ),
        set_pensize: builder.host_sig_for(SYM_SET_PENSIZE, one_f64()),
        arc: builder.host_sig_for(
            SYM_ARC,
            HostSig {
                args: vec![ValueType::F64, ValueType::F64],
                rets: vec![],
            },
        ),
        xcor: builder.host_sig_for(SYM_XCOR, ret_f64()),
        ycor: builder.host_sig_for(SYM_YCOR, ret_f64()),
        heading: builder.host_sig_for(SYM_HEADING, ret_f64()),
        random: builder.host_sig_for(
            SYM_RANDOM,
            HostSig {
                args: vec![ValueType::F64],
                rets: vec![ValueType::F64],
            },
        ),
        rep_push: builder.host_sig_for(SYM_REP_PUSH, void_sig()),
        rep_set: builder.host_sig_for(SYM_REP_SET, one_f64()),
        rep_pop: builder.host_sig_for(SYM_REP_POP, void_sig()),
        repcount: builder.host_sig_for(SYM_REPCOUNT, ret_f64()),
        global_set: builder.host_sig_for(
            SYM_GLOBAL_SET,
            HostSig {
                args: vec![ValueType::Str, ValueType::F64],
                rets: vec![],
            },
        ),
        global_get: builder.host_sig_for(
            SYM_GLOBAL_GET,
            HostSig {
                args: vec![ValueType::Str],
                rets: vec![ValueType::F64],
            },
        ),
        print_num: builder.host_sig_for(SYM_PRINT_NUM, one_f64()),
        print_str: builder.host_sig_for(
            SYM_PRINT_STR,
            HostSig {
                args: vec![ValueType::Str],
                rets: vec![],
            },
        ),
    }
}

/// Compile a parsed `LogoProgram` into verified `execution_tape` bytecode.
/// Returns `(CompiledLogo, main_func_id)`.
pub fn compile_program(
    name: impl Into<String>,
    source: impl Into<String>,
    program: &LogoProgram,
) -> Result<(CompiledLogo, FuncId), CompileError> {
    let name = name.into();
    let source = source.into();

    let mut builder = ModuleBuilder::new();
    builder.set_module_name(&name);
    let imports = declare_imports(&mut builder);

    // Pre-register every procedure's FuncId so mutually recursive and
    // forward-referenced procedures work seamlessly!
    let mut procs: HashMap<String, ProcInfo> = HashMap::new();
    for (idx, proc_def) in program.procs.iter().enumerate() {
        let info = ProcInfo {
            fid: FuncId(idx as u32),
            arity: proc_def.params.len(),
        };
        if procs.insert(proc_def.name.clone(), info).is_some() {
            return Err(CompileError {
                message: format!("duplicate procedure definition '{}'", proc_def.name),
                range: Some(proc_def.range.clone()),
            });
        }
    }

    let mut all_mappings: Vec<(FuncId, Pc, Range<usize>)> = Vec::new();

    for (idx, proc_def) in program.procs.iter().enumerate() {
        let (fid, ranges) = compile_proc(&mut builder, imports, &procs, proc_def)?;
        debug_assert_eq!(fid, FuncId(idx as u32));
        for (pc, r) in ranges {
            all_mappings.push((fid, pc, r));
        }
    }

    // Emit top-level `main`
    let mut main_em = FunctionEmitter::new(&mut builder, imports, &procs, None, &[])?;
    main_em.emit_stmts(&program.stmts, false)?;
    let (main_fid, main_ranges) = main_em.finish("main", 0)?;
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
        CompiledLogo {
            program: program_out,
            verified,
            source_map,
        },
        main_fid,
    ))
}

fn compile_proc(
    builder: &mut ModuleBuilder,
    imports: HostImports,
    procs: &HashMap<String, ProcInfo>,
    proc_def: &ProcDef,
) -> Result<(FuncId, SpanMappings), CompileError> {
    let mut em = FunctionEmitter::new(
        builder,
        imports,
        procs,
        Some(&proc_def.name),
        &proc_def.params,
    )?;
    em.note_span(&proc_def.range);
    em.emit_stmts(&proc_def.body, true)?;
    em.finish(&proc_def.name, proc_def.params.len())
}
