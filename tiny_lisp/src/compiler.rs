//! Compiles McCarthy LISP 1.5 (1960 / 1962) directly to verified `execution_tape`
//! bytecode with exact `SourceMap` spans!
//!
//! Architecture:
//! - Every Lisp runtime value is a tagged `I64` handle managed by the host heap
//!   (`0 = NIL`, `1 = T`, plus interned symbols, boxed integers, cons cells, and
//!   first-class function closures).
//! - Every `(LAMBDA (params...) body)` and `(LABEL name (LAMBDA ...))` and
//!   `(DEFUN name (params...) body)` compiles to its OWN verified `execution_tape`
//!   function (`FuncId`) with signature `(env: I64, args_list: I64) -> I64`!
//! - `lisp_apply` branches on the closure's integer function ID and tail-calls
//!   the selected lambda. Lambdas in tail position transfer back to `lisp_apply`.
//! - Special forms compiled directly into `execution_tape` SSA control flow:
//!   `QUOTE`, `COND`, `AND`, `OR`, `LAMBDA`, `LABEL`, `DEFUN` / `DEFINE`, `SETQ`,
//!   `PROGN`.
//! - McCarthy's 7 primitives + LISP 1.5 staples:
//!   `ATOM`, `EQ`, `CAR`, `CDR`, `CONS`, `NULL`, `NUMBERP`, `LIST`, `EQUAL`,
//!   `PLUS`/`+`, `DIFFERENCE`/`-`, `TIMES`/`*`, `QUOTIENT`/`/`, `REMAINDER`,
//!   `ZEROP`, `LESSP`/`<`, `GREATERP`/`>`, `ADD1`, `SUB1`, `PRINT`, `TERPRI`.

use crate::ast::{SExpr, SExprKind};
use execution_tape::asm::{Asm, FunctionSig, ModuleBuilder, Reg};
use execution_tape::host::HostSig;
use execution_tape::module::{HostSigId, Module, Pc, ValueType};
use execution_tape::source::{SourceDocument, SourceId, SourceLimits, SourceMap, SourceMapping};
use execution_tape::trace::CodeLocation;
use execution_tape::value::FuncId;
use execution_tape::verifier::VerifiedModule;
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;

/// Reserved handle constants shared between compiler and host runtime.
pub const VAL_NIL: i64 = 0;
pub const VAL_T: i64 = 1;

/// Host ABI symbols used by compiled LISP 1.5 tapes.
pub const SYM_INTERN: &str = "l.intern";
pub const SYM_INT: &str = "l.int";
pub const SYM_CONS: &str = "l.cons";
pub const SYM_CAR: &str = "l.car";
pub const SYM_CDR: &str = "l.cdr";
pub const SYM_ATOM: &str = "l.atom";
pub const SYM_EQ: &str = "l.eq";
pub const SYM_EQUAL: &str = "l.equal";
pub const SYM_NUMBERP: &str = "l.numberp";
pub const SYM_ENV_LOOKUP: &str = "l.env_lookup";
pub const SYM_ENV_EXTEND: &str = "l.env_extend";
pub const SYM_GLOBAL_DEF: &str = "l.global_def";
pub const SYM_MAKE_CLOSURE: &str = "l.make_closure";
pub const SYM_CLOSURE_PARTS: &str = "l.closure_parts";
pub const SYM_PRIM_APPLY: &str = "l.prim_apply";
pub const SYM_PRINT: &str = "l.print";
pub const SYM_TERPRI: &str = "l.terpri";

/// Trap code for runtime Lisp errors (unbound symbol, wrong arity, calling non-function).
pub const TRAP_LISP_ERROR: u32 = 1;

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

/// A compiled and statically verified LISP 1.5 tape + its exact source map.
pub struct CompiledLisp {
    pub program: Module,
    pub verified: VerifiedModule,
    pub source_map: SourceMap,
}

#[derive(Clone, Copy)]
struct HostImports {
    intern: HostSigId,
    int: HostSigId,
    cons: HostSigId,
    car: HostSigId,
    cdr: HostSigId,
    atom: HostSigId,
    eq: HostSigId,
    equal: HostSigId,
    numberp: HostSigId,
    env_lookup: HostSigId,
    env_extend: HostSigId,
    global_def: HostSigId,
    make_closure: HostSigId,
    closure_parts: HostSigId,
    prim_apply: HostSigId,
    print: HostSigId,
    terpri: HostSigId,
}

/// Built-in primitive identifiers (passed to `l.prim_apply(prim_id, args_list)`).
pub const PRIM_CAR: i64 = 1;
pub const PRIM_CDR: i64 = 2;
pub const PRIM_CONS: i64 = 3;
pub const PRIM_ATOM: i64 = 4;
pub const PRIM_EQ: i64 = 5;
pub const PRIM_NULL: i64 = 6;
pub const PRIM_EQUAL: i64 = 7;
pub const PRIM_NUMBERP: i64 = 8;
pub const PRIM_LIST: i64 = 9;
pub const PRIM_PLUS: i64 = 10;
pub const PRIM_DIFFERENCE: i64 = 11;
pub const PRIM_TIMES: i64 = 12;
pub const PRIM_QUOTIENT: i64 = 13;
pub const PRIM_REMAINDER: i64 = 14;
pub const PRIM_ZEROP: i64 = 15;
pub const PRIM_LESSP: i64 = 16;
pub const PRIM_GREATERP: i64 = 17;
pub const PRIM_ADD1: i64 = 18;
pub const PRIM_SUB1: i64 = 19;
pub const PRIM_NOT: i64 = 20;
pub const PRIM_PRINT: i64 = 21;
pub const PRIM_TERPRI: i64 = 22;
pub const PRIM_CADR: i64 = 23;
pub const PRIM_CADDR: i64 = 24;
pub const PRIM_CAAR: i64 = 25;
pub const PRIM_CDAR: i64 = 26;
pub const PRIM_CDDR: i64 = 27;
pub const PRIM_CADAR: i64 = 28;
pub const PRIM_CADDAR: i64 = 29;
pub const PRIM_APPEND: i64 = 30;
pub const PRIM_REVERSE: i64 = 31;
pub const PRIM_LENGTH: i64 = 32;
pub const PRIM_MEMBER: i64 = 33;

pub(crate) fn builtin_prim_id(name: &str) -> Option<i64> {
    match name {
        "CAR" => Some(PRIM_CAR),
        "CDR" => Some(PRIM_CDR),
        "CONS" => Some(PRIM_CONS),
        "ATOM" => Some(PRIM_ATOM),
        "EQ" => Some(PRIM_EQ),
        "NULL" => Some(PRIM_NULL),
        "NOT" => Some(PRIM_NOT),
        "EQUAL" => Some(PRIM_EQUAL),
        "NUMBERP" => Some(PRIM_NUMBERP),
        "LIST" => Some(PRIM_LIST),
        "PLUS" | "+" => Some(PRIM_PLUS),
        "DIFFERENCE" | "-" => Some(PRIM_DIFFERENCE),
        "TIMES" | "*" => Some(PRIM_TIMES),
        "QUOTIENT" | "/" => Some(PRIM_QUOTIENT),
        "REMAINDER" | "MOD" => Some(PRIM_REMAINDER),
        "ZEROP" => Some(PRIM_ZEROP),
        "LESSP" | "<" => Some(PRIM_LESSP),
        "GREATERP" | ">" => Some(PRIM_GREATERP),
        "ADD1" => Some(PRIM_ADD1),
        "SUB1" => Some(PRIM_SUB1),
        "PRINT" => Some(PRIM_PRINT),
        "TERPRI" => Some(PRIM_TERPRI),
        "CAAR" => Some(PRIM_CAAR),
        "CADR" => Some(PRIM_CADR),
        "CDAR" => Some(PRIM_CDAR),
        "CDDR" => Some(PRIM_CDDR),
        "CADDR" => Some(PRIM_CADDR),
        "CADAR" => Some(PRIM_CADAR),
        "CADDAR" => Some(PRIM_CADDAR),
        "APPEND" => Some(PRIM_APPEND),
        "REVERSE" => Some(PRIM_REVERSE),
        "LENGTH" => Some(PRIM_LENGTH),
        "MEMBER" => Some(PRIM_MEMBER),
        _ => None,
    }
}

/// Shared compiler state accumulating compiled `LAMBDA` functions before `main` and `apply`.
struct ModuleCompiler {
    builder: ModuleBuilder,
    imports: HostImports,
    /// Compiled lambda `FuncId`s + names (indexed `0..N`), built before `apply` & `main`.
    lambda_funcs: Vec<FuncId>,
    /// All source mappings across every function in the module.
    all_mappings: Vec<(FuncId, Pc, Range<usize>)>,
    /// The shared dynamic dispatcher immediately follows the lambda bodies.
    apply_fid: FuncId,
    /// Pending lambdas to compile after we know their FuncIds (actually compiled eagerly!).
    interned_names: HashMap<String, execution_tape::module::ConstId>,
}

impl ModuleCompiler {
    fn new(name: &str) -> Self {
        let mut builder = ModuleBuilder::new();
        builder.set_module_name(name);
        let imports = declare_imports(&mut builder);
        Self {
            builder,
            imports,
            lambda_funcs: Vec::new(),
            all_mappings: Vec::new(),
            apply_fid: FuncId(0),
            interned_names: HashMap::new(),
        }
    }

    fn const_str(&mut self, s: &str) -> execution_tape::module::ConstId {
        if let Some(&cid) = self.interned_names.get(s) {
            return cid;
        }
        let cid = self.builder.const_str(s);
        self.interned_names.insert(s.to_string(), cid);
        cid
    }

    /// Compile a `(LAMBDA (params...) body)` or `(LABEL self_name (LAMBDA (params...) body))`
    /// into a standalone `execution_tape` function `(captured_env: I64, args_list: I64) -> I64`.
    fn compile_lambda(
        &mut self,
        self_name: Option<&str>,
        params: &[String],
        body: &SExpr,
        range: &Range<usize>,
    ) -> Result<FuncId, CompileError> {
        // Reserve our FuncId? No — because nested lambdas inside `body` will be pushed
        // FIRST into `builder`, we build `Asm` locally and push our function AFTER compiling
        // `body`! Then `self.builder.push_function_checked` assigns our exact `FuncId`.
        let mut asm = Asm::new();
        // Registers: r0 = EFFECT, r1 = captured_env (I64), r2 = args_list (I64)
        asm.set_register_types(vec![ValueType::Unit, ValueType::I64, ValueType::I64]);
        let r_cap_env = Reg(1);
        let r_args = Reg(2);
        let r_nil = asm.alloc_register(ValueType::I64);
        let r_t = asm.alloc_register(ValueType::I64);
        asm.const_i64(r_nil, VAL_NIL);
        asm.const_i64(r_t, VAL_T);

        // Build parameter symbol list at runtime (or bind one-by-one from args_list)
        // Even cleaner: build the Lisp symbol list of parameter names, and call
        // `l.env_extend(captured_env, param_names_list, args_list)` -> new_env!
        let mut fn_ranges: SpanMappings = Vec::new();
        note_span(&mut fn_ranges, asm.pc(), range);

        let r_params_list = self.emit_symbol_list(&mut asm, params, r_nil);
        let r_env = asm.alloc_register(ValueType::I64);
        asm.host_call(
            Reg::EFFECT,
            self.imports.env_extend,
            Reg::EFFECT,
            &[r_cap_env, r_params_list, r_args],
            &[r_env],
        );

        self.emit_tail_expr(&mut asm, &mut fn_ranges, body, r_env, r_nil, r_t)?;

        let fid = self
            .builder
            .push_function_checked(
                asm,
                FunctionSig {
                    arg_types: vec![ValueType::I64, ValueType::I64],
                    ret_types: vec![ValueType::I64],
                },
            )
            .expect("compiler emits valid function bytecode");
        let fn_label = self_name
            .map(|n| format!("lisp_{n}"))
            .unwrap_or_else(|| format!("lambda_{}", fid.0));
        let _ = self.builder.set_function_name(fid, &fn_label);
        debug_assert_eq!(fid.0 as usize, self.lambda_funcs.len());
        self.lambda_funcs.push(fid);
        for (pc, r) in fn_ranges {
            self.all_mappings.push((fid, pc, r));
        }
        Ok(fid)
    }

    fn emit_symbol_list(&mut self, asm: &mut Asm, names: &[String], r_nil: Reg) -> Reg {
        let mut acc = r_nil;
        for name in names.iter().rev() {
            let sym = self.emit_intern(asm, name);
            let next = asm.alloc_register(ValueType::I64);
            asm.host_call(
                Reg::EFFECT,
                self.imports.cons,
                Reg::EFFECT,
                &[sym, acc],
                &[next],
            );
            acc = next;
        }
        acc
    }

    fn emit_intern(&mut self, asm: &mut Asm, name: &str) -> Reg {
        let cid = self.const_str(name);
        let r_str = asm.alloc_register(ValueType::Str);
        let r_sym = asm.alloc_register(ValueType::I64);
        asm.const_pool(r_str, cid);
        asm.host_call(
            Reg::EFFECT,
            self.imports.intern,
            Reg::EFFECT,
            &[r_str],
            &[r_sym],
        );
        r_sym
    }

    fn emit_quoted(&mut self, asm: &mut Asm, expr: &SExpr, r_nil: Reg, r_t: Reg) -> Reg {
        match &expr.kind {
            SExprKind::Nil => r_nil,
            SExprKind::Symbol(s) if s == "T" => r_t,
            SExprKind::Symbol(s) => self.emit_intern(asm, s),
            SExprKind::Int(n) => {
                let r_raw = asm.alloc_register(ValueType::I64);
                let r_box = asm.alloc_register(ValueType::I64);
                asm.const_i64(r_raw, *n);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.int,
                    Reg::EFFECT,
                    &[r_raw],
                    &[r_box],
                );
                r_box
            }
            SExprKind::Cons(a, d) => {
                let ra = self.emit_quoted(asm, a, r_nil, r_t);
                let rd = self.emit_quoted(asm, d, r_nil, r_t);
                let r_pair = asm.alloc_register(ValueType::I64);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.cons,
                    Reg::EFFECT,
                    &[ra, rd],
                    &[r_pair],
                );
                r_pair
            }
        }
    }

    /// Ordinary applications resume in this function after the call.
    fn emit_apply(&mut self, asm: &mut Asm, fn_val: Reg, args_list: Reg) -> Reg {
        let r_out = asm.alloc_register(ValueType::I64);
        asm.call(
            Reg::EFFECT,
            self.apply_fid,
            Reg::EFFECT,
            &[fn_val, args_list],
            &[r_out],
        );
        r_out
    }

    fn emit_expr(
        &mut self,
        asm: &mut Asm,
        ranges: &mut SpanMappings,
        expr: &SExpr,
        r_env: Reg,
        r_nil: Reg,
        r_t: Reg,
    ) -> Result<Reg, CompileError> {
        note_span(ranges, asm.pc(), &expr.range);
        match &expr.kind {
            SExprKind::Nil => Ok(r_nil),
            SExprKind::Int(n) => {
                let r_raw = asm.alloc_register(ValueType::I64);
                let r_box = asm.alloc_register(ValueType::I64);
                asm.const_i64(r_raw, *n);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.int,
                    Reg::EFFECT,
                    &[r_raw],
                    &[r_box],
                );
                Ok(r_box)
            }
            SExprKind::Symbol(s) => {
                if s == "T" {
                    return Ok(r_t);
                }
                let r_sym = self.emit_intern(asm, s);
                let r_val = asm.alloc_register(ValueType::I64);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.env_lookup,
                    Reg::EFFECT,
                    &[r_env, r_sym],
                    &[r_val],
                );
                Ok(r_val)
            }
            SExprKind::Cons(_, _) => {
                let Some(items) = expr.as_list() else {
                    return Err(CompileError {
                        message: "cannot evaluate improper (dotted) list as a form".into(),
                        range: Some(expr.range.clone()),
                    });
                };
                let head = items[0];
                let args = &items[1..];

                if let Some(head_sym) = head.as_symbol() {
                    match head_sym {
                        "QUOTE" => {
                            if args.len() != 1 {
                                return Err(CompileError {
                                    message: "QUOTE expects exactly 1 argument".into(),
                                    range: Some(expr.range.clone()),
                                });
                            }
                            return Ok(self.emit_quoted(asm, args[0], r_nil, r_t));
                        }
                        "COND" => {
                            return self.emit_cond(
                                asm,
                                ranges,
                                args,
                                r_env,
                                r_nil,
                                r_t,
                                &expr.range,
                            );
                        }
                        "AND" => {
                            return self.emit_and(
                                asm,
                                ranges,
                                args,
                                r_env,
                                r_nil,
                                r_t,
                                &expr.range,
                            );
                        }
                        "OR" => {
                            return self.emit_or(asm, ranges, args, r_env, r_nil, r_t, &expr.range);
                        }
                        "PROGN" => {
                            if args.is_empty() {
                                return Ok(r_nil);
                            }
                            let mut last = r_nil;
                            for a in args {
                                last = self.emit_expr(asm, ranges, a, r_env, r_nil, r_t)?;
                            }
                            return Ok(last);
                        }
                        "LAMBDA" => {
                            let (params, body) = parse_lambda_parts(args, &expr.range)?;
                            let fid = self.compile_lambda(None, &params, body, &expr.range)?;
                            let r_fid = asm.alloc_register(ValueType::I64);
                            let r_clos = asm.alloc_register(ValueType::I64);
                            asm.const_i64(r_fid, i64::from(fid.0));
                            asm.host_call(
                                Reg::EFFECT,
                                self.imports.make_closure,
                                Reg::EFFECT,
                                &[r_fid, r_env, r_nil],
                                &[r_clos],
                            );
                            return Ok(r_clos);
                        }
                        "LABEL" => {
                            // Classic McCarthy `(LABEL name (LAMBDA (params...) body))`
                            if args.len() != 2 {
                                return Err(CompileError {
                                    message: "LABEL expects (LABEL name (LAMBDA (params...) body))"
                                        .into(),
                                    range: Some(expr.range.clone()),
                                });
                            }
                            let Some(self_name) = args[0].as_symbol() else {
                                return Err(CompileError {
                                    message: "LABEL name must be a symbol".into(),
                                    range: Some(args[0].range.clone()),
                                });
                            };
                            let Some(lam_items) = args[1].as_list() else {
                                return Err(CompileError {
                                    message: "LABEL second argument must be a LAMBDA form".into(),
                                    range: Some(args[1].range.clone()),
                                });
                            };
                            if lam_items.first().and_then(|x| x.as_symbol()) != Some("LAMBDA") {
                                return Err(CompileError {
                                    message: "LABEL second argument must be a LAMBDA form".into(),
                                    range: Some(args[1].range.clone()),
                                });
                            }
                            let (params, body) =
                                parse_lambda_parts(&lam_items[1..], &args[1].range)?;
                            let fid =
                                self.compile_lambda(Some(self_name), &params, body, &expr.range)?;
                            let r_fid = asm.alloc_register(ValueType::I64);
                            let r_self_sym = self.emit_intern(asm, self_name);
                            let r_clos = asm.alloc_register(ValueType::I64);
                            asm.const_i64(r_fid, i64::from(fid.0));
                            asm.host_call(
                                Reg::EFFECT,
                                self.imports.make_closure,
                                Reg::EFFECT,
                                &[r_fid, r_env, r_self_sym],
                                &[r_clos],
                            );
                            return Ok(r_clos);
                        }
                        "DEFUN" => {
                            // `(DEFUN name (params...) body)` -> compiles lambda & binds globally
                            if args.len() != 3 {
                                return Err(CompileError {
                                    message: "DEFUN expects (DEFUN name (params...) body)".into(),
                                    range: Some(expr.range.clone()),
                                });
                            }
                            let Some(fn_name) = args[0].as_symbol() else {
                                return Err(CompileError {
                                    message: "DEFUN name must be a symbol".into(),
                                    range: Some(args[0].range.clone()),
                                });
                            };
                            let (params, body) = parse_lambda_parts(&args[1..], &expr.range)?;
                            let fid =
                                self.compile_lambda(Some(fn_name), &params, body, &expr.range)?;
                            let r_fid = asm.alloc_register(ValueType::I64);
                            let r_sym = self.emit_intern(asm, fn_name);
                            let r_clos = asm.alloc_register(ValueType::I64);
                            asm.const_i64(r_fid, i64::from(fid.0));
                            asm.host_call(
                                Reg::EFFECT,
                                self.imports.make_closure,
                                Reg::EFFECT,
                                &[r_fid, r_env, r_sym],
                                &[r_clos],
                            );
                            asm.host_call(
                                Reg::EFFECT,
                                self.imports.global_def,
                                Reg::EFFECT,
                                &[r_sym, r_clos],
                                &[],
                            );
                            return Ok(r_sym);
                        }
                        "DEFINE" => {
                            // Classic LISP 1.5 `(DEFINE ((name (LAMBDA ...)) ...))`
                            if args.len() != 1 {
                                return Err(CompileError {
                                    message: "DEFINE expects (DEFINE ((name (LAMBDA ...)) ...))"
                                        .into(),
                                    range: Some(expr.range.clone()),
                                });
                            }
                            let Some(pairs) = args[0].as_list() else {
                                return Err(CompileError {
                                    message: "DEFINE expects a list of (name expr) pairs".into(),
                                    range: Some(args[0].range.clone()),
                                });
                            };
                            let mut names_list = r_nil;
                            for pair in pairs.into_iter().rev() {
                                let Some(kv) = pair.as_list() else {
                                    return Err(CompileError {
                                        message: "DEFINE entry must be (name expr)".into(),
                                        range: Some(pair.range.clone()),
                                    });
                                };
                                if kv.len() != 2 {
                                    return Err(CompileError {
                                        message: "DEFINE entry must have 2 elements (name expr)"
                                            .into(),
                                        range: Some(pair.range.clone()),
                                    });
                                }
                                let Some(sym_name) = kv[0].as_symbol() else {
                                    return Err(CompileError {
                                        message: "DEFINE name must be a symbol".into(),
                                        range: Some(kv[0].range.clone()),
                                    });
                                };
                                let r_sym = self.emit_intern(asm, sym_name);
                                let r_val =
                                    self.emit_expr(asm, ranges, kv[1], r_env, r_nil, r_t)?;
                                asm.host_call(
                                    Reg::EFFECT,
                                    self.imports.global_def,
                                    Reg::EFFECT,
                                    &[r_sym, r_val],
                                    &[],
                                );
                                let next = asm.alloc_register(ValueType::I64);
                                asm.host_call(
                                    Reg::EFFECT,
                                    self.imports.cons,
                                    Reg::EFFECT,
                                    &[r_sym, names_list],
                                    &[next],
                                );
                                names_list = next;
                            }
                            return Ok(names_list);
                        }
                        "SETQ" => {
                            if args.len() != 2 {
                                return Err(CompileError {
                                    message: "SETQ expects (SETQ name expr)".into(),
                                    range: Some(expr.range.clone()),
                                });
                            }
                            let Some(sym_name) = args[0].as_symbol() else {
                                return Err(CompileError {
                                    message: "SETQ name must be a symbol".into(),
                                    range: Some(args[0].range.clone()),
                                });
                            };
                            let r_sym = self.emit_intern(asm, sym_name);
                            let r_val = self.emit_expr(asm, ranges, args[1], r_env, r_nil, r_t)?;
                            asm.host_call(
                                Reg::EFFECT,
                                self.imports.global_def,
                                Reg::EFFECT,
                                &[r_sym, r_val],
                                &[],
                            );
                            return Ok(r_val);
                        }
                        // Direct inline fast-paths for core McCarthy primitives!
                        "CAR" if args.len() == 1 => {
                            let a = self.emit_expr(asm, ranges, args[0], r_env, r_nil, r_t)?;
                            let dst = asm.alloc_register(ValueType::I64);
                            asm.host_call(Reg::EFFECT, self.imports.car, Reg::EFFECT, &[a], &[dst]);
                            return Ok(dst);
                        }
                        "CDR" if args.len() == 1 => {
                            let a = self.emit_expr(asm, ranges, args[0], r_env, r_nil, r_t)?;
                            let dst = asm.alloc_register(ValueType::I64);
                            asm.host_call(Reg::EFFECT, self.imports.cdr, Reg::EFFECT, &[a], &[dst]);
                            return Ok(dst);
                        }
                        "CONS" if args.len() == 2 => {
                            let a = self.emit_expr(asm, ranges, args[0], r_env, r_nil, r_t)?;
                            let d = self.emit_expr(asm, ranges, args[1], r_env, r_nil, r_t)?;
                            let dst = asm.alloc_register(ValueType::I64);
                            asm.host_call(
                                Reg::EFFECT,
                                self.imports.cons,
                                Reg::EFFECT,
                                &[a, d],
                                &[dst],
                            );
                            return Ok(dst);
                        }
                        "ATOM" if args.len() == 1 => {
                            let a = self.emit_expr(asm, ranges, args[0], r_env, r_nil, r_t)?;
                            let dst = asm.alloc_register(ValueType::I64);
                            asm.host_call(
                                Reg::EFFECT,
                                self.imports.atom,
                                Reg::EFFECT,
                                &[a],
                                &[dst],
                            );
                            return Ok(dst);
                        }
                        "EQ" if args.len() == 2 => {
                            let a = self.emit_expr(asm, ranges, args[0], r_env, r_nil, r_t)?;
                            let b = self.emit_expr(asm, ranges, args[1], r_env, r_nil, r_t)?;
                            let dst = asm.alloc_register(ValueType::I64);
                            asm.host_call(
                                Reg::EFFECT,
                                self.imports.eq,
                                Reg::EFFECT,
                                &[a, b],
                                &[dst],
                            );
                            return Ok(dst);
                        }
                        "NULL" | "NOT" if args.len() == 1 => {
                            let a = self.emit_expr(asm, ranges, args[0], r_env, r_nil, r_t)?;
                            let is_nil = asm.alloc_register(ValueType::Bool);
                            let dst = asm.alloc_register(ValueType::I64);
                            asm.i64_eq(is_nil, a, r_nil);
                            asm.select(dst, is_nil, r_t, r_nil);
                            return Ok(dst);
                        }
                        "EQUAL" if args.len() == 2 => {
                            let a = self.emit_expr(asm, ranges, args[0], r_env, r_nil, r_t)?;
                            let b = self.emit_expr(asm, ranges, args[1], r_env, r_nil, r_t)?;
                            let dst = asm.alloc_register(ValueType::I64);
                            asm.host_call(
                                Reg::EFFECT,
                                self.imports.equal,
                                Reg::EFFECT,
                                &[a, b],
                                &[dst],
                            );
                            return Ok(dst);
                        }
                        "NUMBERP" if args.len() == 1 => {
                            let a = self.emit_expr(asm, ranges, args[0], r_env, r_nil, r_t)?;
                            let dst = asm.alloc_register(ValueType::I64);
                            asm.host_call(
                                Reg::EFFECT,
                                self.imports.numberp,
                                Reg::EFFECT,
                                &[a],
                                &[dst],
                            );
                            return Ok(dst);
                        }
                        "PRINT" if args.len() == 1 => {
                            let a = self.emit_expr(asm, ranges, args[0], r_env, r_nil, r_t)?;
                            asm.host_call(Reg::EFFECT, self.imports.print, Reg::EFFECT, &[a], &[]);
                            return Ok(a);
                        }
                        "TERPRI" if args.is_empty() => {
                            asm.host_call(Reg::EFFECT, self.imports.terpri, Reg::EFFECT, &[], &[]);
                            return Ok(r_nil);
                        }
                        other => {
                            // Built-in primitive call (evaluates args left-to-right, calls `l.prim_apply`)
                            if let Some(pid) = builtin_prim_id(other) {
                                let r_args =
                                    self.emit_arg_list(asm, ranges, args, r_env, r_nil, r_t)?;
                                let r_pid = asm.alloc_register(ValueType::I64);
                                let r_out = asm.alloc_register(ValueType::I64);
                                asm.const_i64(r_pid, pid);
                                asm.host_call(
                                    Reg::EFFECT,
                                    self.imports.prim_apply,
                                    Reg::EFFECT,
                                    &[r_pid, r_args],
                                    &[r_out],
                                );
                                return Ok(r_out);
                            }
                        }
                    }
                }

                // General function call: evaluate head expression (symbol, LAMBDA, LABEL, or expr)
                // and arguments left-to-right, then call module `apply(fn_val, args_list)`!
                let r_fn = self.emit_expr(asm, ranges, head, r_env, r_nil, r_t)?;
                let r_args = self.emit_arg_list(asm, ranges, args, r_env, r_nil, r_t)?;
                Ok(self.emit_apply(asm, r_fn, r_args))
            }
        }
    }

    /// Tail position propagates through the last expression of each branch.
    fn emit_tail_expr(
        &mut self,
        asm: &mut Asm,
        ranges: &mut SpanMappings,
        expr: &SExpr,
        r_env: Reg,
        r_nil: Reg,
        r_t: Reg,
    ) -> Result<(), CompileError> {
        note_span(ranges, asm.pc(), &expr.range);
        if let SExprKind::Cons(_, _) = &expr.kind {
            let Some(elems) = expr.as_list() else {
                return Err(CompileError {
                    message: "cannot evaluate improper (dotted) list as a form".into(),
                    range: Some(expr.range.clone()),
                });
            };
            let head = elems[0];
            let args = &elems[1..];
            if let Some(sym) = head.as_symbol() {
                match sym {
                    "COND" => {
                        for clause in args {
                            let Some(parts) = clause.as_list() else {
                                return Err(CompileError {
                                    message: "COND clause must be a list (test expr)".into(),
                                    range: Some(clause.range.clone()),
                                });
                            };
                            if parts.len() != 2 {
                                return Err(CompileError {
                                    message: "COND clause must have 2 elements (test expr)".into(),
                                    range: Some(clause.range.clone()),
                                });
                            }
                            let r_test =
                                self.emit_expr(asm, ranges, parts[0], r_env, r_nil, r_t)?;
                            let is_nil = asm.alloc_register(ValueType::Bool);
                            let then_lbl = asm.label();
                            let next_lbl = asm.label();
                            asm.i64_eq(is_nil, r_test, r_nil);
                            asm.br(is_nil, next_lbl, then_lbl);

                            asm.place(then_lbl)
                                .expect("compiler label placement succeeds");
                            self.emit_tail_expr(asm, ranges, parts[1], r_env, r_nil, r_t)?;

                            asm.place(next_lbl)
                                .expect("compiler label placement succeeds");
                        }
                        asm.ret(Reg::EFFECT, &[r_nil]);
                        return Ok(());
                    }
                    "AND" => {
                        if args.is_empty() {
                            asm.ret(Reg::EFFECT, &[r_t]);
                            return Ok(());
                        }
                        let (last, init) = args.split_last().expect("non-empty AND");
                        for a in init {
                            let v = self.emit_expr(asm, ranges, a, r_env, r_nil, r_t)?;
                            let is_nil = asm.alloc_register(ValueType::Bool);
                            let short_lbl = asm.label();
                            let next_lbl = asm.label();
                            asm.i64_eq(is_nil, v, r_nil);
                            asm.br(is_nil, short_lbl, next_lbl);
                            asm.place(short_lbl)
                                .expect("compiler label placement succeeds");
                            asm.ret(Reg::EFFECT, &[r_nil]);
                            asm.place(next_lbl)
                                .expect("compiler label placement succeeds");
                        }
                        return self.emit_tail_expr(asm, ranges, last, r_env, r_nil, r_t);
                    }
                    "OR" => {
                        if args.is_empty() {
                            asm.ret(Reg::EFFECT, &[r_nil]);
                            return Ok(());
                        }
                        let (last, init) = args.split_last().expect("non-empty OR");
                        for a in init {
                            let v = self.emit_expr(asm, ranges, a, r_env, r_nil, r_t)?;
                            let is_nil = asm.alloc_register(ValueType::Bool);
                            let hit_lbl = asm.label();
                            let next_lbl = asm.label();
                            asm.i64_eq(is_nil, v, r_nil);
                            asm.br(is_nil, next_lbl, hit_lbl);
                            asm.place(hit_lbl)
                                .expect("compiler label placement succeeds");
                            asm.ret(Reg::EFFECT, &[v]);
                            asm.place(next_lbl)
                                .expect("compiler label placement succeeds");
                        }
                        return self.emit_tail_expr(asm, ranges, last, r_env, r_nil, r_t);
                    }
                    "PROGN" => {
                        if let Some((last, init)) = args.split_last() {
                            for a in init {
                                let _ = self.emit_expr(asm, ranges, a, r_env, r_nil, r_t)?;
                            }
                            return self.emit_tail_expr(asm, ranges, last, r_env, r_nil, r_t);
                        }
                        asm.ret(Reg::EFFECT, &[r_nil]);
                        return Ok(());
                    }
                    // Special forms & built-in fast-paths evaluate directly and return non-tail value
                    "QUOTE" | "LAMBDA" | "LABEL" | "DEFUN" | "DEFINE" | "SETQ" | "CAR" | "CDR"
                    | "CONS" | "ATOM" | "EQ" | "NULL" | "NOT" | "EQUAL" | "NUMBERP" | "PRINT"
                    | "TERPRI" => {
                        let v = self.emit_expr(asm, ranges, expr, r_env, r_nil, r_t)?;
                        asm.ret(Reg::EFFECT, &[v]);
                        return Ok(());
                    }
                    other if builtin_prim_id(other).is_some() => {
                        let v = self.emit_expr(asm, ranges, expr, r_env, r_nil, r_t)?;
                        asm.ret(Reg::EFFECT, &[v]);
                        return Ok(());
                    }
                    _ => {}
                }
            }

            let r_fn = self.emit_expr(asm, ranges, head, r_env, r_nil, r_t)?;
            let r_args = self.emit_arg_list(asm, ranges, args, r_env, r_nil, r_t)?;
            asm.tail_call(self.apply_fid, Reg::EFFECT, &[r_fn, r_args]);
            return Ok(());
        }

        let v = self.emit_expr(asm, ranges, expr, r_env, r_nil, r_t)?;
        asm.ret(Reg::EFFECT, &[v]);
        Ok(())
    }

    fn emit_arg_list(
        &mut self,
        asm: &mut Asm,
        ranges: &mut SpanMappings,
        args: &[&SExpr],
        r_env: Reg,
        r_nil: Reg,
        r_t: Reg,
    ) -> Result<Reg, CompileError> {
        // Evaluate arguments strictly left-to-right, then build cons list right-to-left
        let mut evaluated = Vec::with_capacity(args.len());
        for a in args {
            evaluated.push(self.emit_expr(asm, ranges, a, r_env, r_nil, r_t)?);
        }
        let mut acc = r_nil;
        for r_val in evaluated.into_iter().rev() {
            let next = asm.alloc_register(ValueType::I64);
            asm.host_call(
                Reg::EFFECT,
                self.imports.cons,
                Reg::EFFECT,
                &[r_val, acc],
                &[next],
            );
            acc = next;
        }
        Ok(acc)
    }

    /// Emit `(COND (p1 e1) (p2 e2) ...)` using native `execution_tape` branches
    /// and a dedicated result register written via a VM-safe SSA register merge?
    /// Note: in `execution_tape`, a register written in two branches and read at a
    /// join block IS valid as long as the register is initialized on all paths before
    /// the join (or initialized to `r_nil` before the `COND`!).
    #[allow(clippy::too_many_arguments)]
    fn emit_cond(
        &mut self,
        asm: &mut Asm,
        ranges: &mut SpanMappings,
        clauses: &[&SExpr],
        r_env: Reg,
        r_nil: Reg,
        r_t: Reg,
        _range: &Range<usize>,
    ) -> Result<Reg, CompileError> {
        let r_res = asm.alloc_register(ValueType::I64);
        asm.mov(r_res, r_nil);
        let done_lbl = asm.label();

        for clause in clauses {
            let Some(parts) = clause.as_list() else {
                return Err(CompileError {
                    message: "COND clause must be a list (test expr)".into(),
                    range: Some(clause.range.clone()),
                });
            };
            if parts.len() != 2 {
                return Err(CompileError {
                    message: "COND clause must have 2 elements (test expr)".into(),
                    range: Some(clause.range.clone()),
                });
            }
            let r_test = self.emit_expr(asm, ranges, parts[0], r_env, r_nil, r_t)?;
            let is_nil = asm.alloc_register(ValueType::Bool);
            let then_lbl = asm.label();
            let next_lbl = asm.label();
            asm.i64_eq(is_nil, r_test, r_nil);
            asm.br(is_nil, next_lbl, then_lbl);

            asm.place(then_lbl)
                .expect("compiler label placement succeeds");
            let r_val = self.emit_expr(asm, ranges, parts[1], r_env, r_nil, r_t)?;
            asm.mov(r_res, r_val);
            asm.jmp(done_lbl);

            asm.place(next_lbl)
                .expect("compiler label placement succeeds");
        }
        asm.jmp(done_lbl);
        asm.place(done_lbl)
            .expect("compiler label placement succeeds");
        Ok(r_res)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_and(
        &mut self,
        asm: &mut Asm,
        ranges: &mut SpanMappings,
        args: &[&SExpr],
        r_env: Reg,
        r_nil: Reg,
        r_t: Reg,
        _range: &Range<usize>,
    ) -> Result<Reg, CompileError> {
        let r_res = asm.alloc_register(ValueType::I64);
        asm.mov(r_res, r_t);
        let done_lbl = asm.label();
        for a in args {
            let v = self.emit_expr(asm, ranges, a, r_env, r_nil, r_t)?;
            asm.mov(r_res, v);
            let is_nil = asm.alloc_register(ValueType::Bool);
            let next_lbl = asm.label();
            asm.i64_eq(is_nil, v, r_nil);
            asm.br(is_nil, done_lbl, next_lbl);
            asm.place(next_lbl)
                .expect("compiler label placement succeeds");
        }
        asm.jmp(done_lbl);
        asm.place(done_lbl)
            .expect("compiler label placement succeeds");
        Ok(r_res)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_or(
        &mut self,
        asm: &mut Asm,
        ranges: &mut SpanMappings,
        args: &[&SExpr],
        r_env: Reg,
        r_nil: Reg,
        r_t: Reg,
        _range: &Range<usize>,
    ) -> Result<Reg, CompileError> {
        let r_res = asm.alloc_register(ValueType::I64);
        asm.mov(r_res, r_nil);
        let done_lbl = asm.label();
        for a in args {
            let v = self.emit_expr(asm, ranges, a, r_env, r_nil, r_t)?;
            asm.mov(r_res, v);
            let is_nil = asm.alloc_register(ValueType::Bool);
            let next_lbl = asm.label();
            asm.i64_eq(is_nil, v, r_nil);
            asm.br(is_nil, next_lbl, done_lbl);
            asm.place(next_lbl)
                .expect("compiler label placement succeeds");
        }
        asm.jmp(done_lbl);
        asm.place(done_lbl)
            .expect("compiler label placement succeeds");
        Ok(r_res)
    }

    /// Emit the module-level `apply(fn_val: I64, args_list: I64) -> I64` function.
    /// Calls `l.closure_parts(fn_val) -> (func_id, cap_env)` and dispatches to the
    /// matching compiled `execution_tape` lambda function!
    fn emit_apply_dispatcher(&mut self) -> Result<FuncId, CompileError> {
        let mut asm = Asm::new();
        asm.set_register_types(vec![ValueType::Unit, ValueType::I64, ValueType::I64]);
        let r_fn = Reg(1);
        let r_args = Reg(2);

        let r_out = asm.alloc_register(ValueType::I64);
        let c_neg1 = asm.alloc_register(ValueType::I64);
        asm.const_i64(c_neg1, -1);

        let r_fid = asm.alloc_register(ValueType::I64);
        let r_cap_env = asm.alloc_register(ValueType::I64);
        asm.host_call(
            Reg::EFFECT,
            self.imports.closure_parts,
            Reg::EFFECT,
            &[r_fn],
            &[r_fid, r_cap_env],
        );

        // First-class primitive dispatch: `closure_parts` returns `(-1, prim_id)`!
        let is_prim = asm.alloc_register(ValueType::Bool);
        let prim_lbl = asm.label();
        let closure_lbl = asm.label();
        asm.i64_eq(is_prim, r_fid, c_neg1);
        asm.br(is_prim, prim_lbl, closure_lbl);

        asm.place(prim_lbl)
            .expect("compiler label placement succeeds");
        asm.host_call(
            Reg::EFFECT,
            self.imports.prim_apply,
            Reg::EFFECT,
            &[r_cap_env, r_args],
            &[r_out],
        );
        asm.ret(Reg::EFFECT, &[r_out]);

        asm.place(closure_lbl)
            .expect("compiler label placement succeeds");

        // Lambda IDs are dense from zero. A non-primitive outside that range is invalid.
        let targets: Vec<_> = self.lambda_funcs.iter().map(|_| asm.label()).collect();
        let invalid = asm.label();
        asm.br_table(r_fid, &targets, invalid);
        for (&fid, label) in self.lambda_funcs.iter().zip(targets) {
            asm.place(label).expect("lambda target");
            asm.tail_call(fid, Reg::EFFECT, &[r_cap_env, r_args]);
        }
        asm.place(invalid).expect("invalid closure");
        asm.trap(TRAP_LISP_ERROR);

        let fid = self
            .builder
            .push_function_checked(
                asm,
                FunctionSig {
                    arg_types: vec![ValueType::I64, ValueType::I64],
                    ret_types: vec![ValueType::I64],
                },
            )
            .expect("compiler emits valid function bytecode");
        let _ = self.builder.set_function_name(fid, "lisp_apply");
        Ok(fid)
    }
}

fn note_span(ranges: &mut SpanMappings, pc: Pc, range: &Range<usize>) {
    if let Some(last) = ranges.last_mut()
        && last.0 == pc
    {
        last.1 = range.clone();
        return;
    }
    ranges.push((pc, range.clone()));
}

fn parse_lambda_parts<'a>(
    args: &[&'a SExpr],
    range: &Range<usize>,
) -> Result<(Vec<String>, &'a SExpr), CompileError> {
    if args.len() != 2 {
        return Err(CompileError {
            message: "LAMBDA expects (LAMBDA (params...) body)".into(),
            range: Some(range.clone()),
        });
    }
    let Some(param_nodes) = args[0].as_list() else {
        return Err(CompileError {
            message: "LAMBDA parameter list must be a proper list".into(),
            range: Some(args[0].range.clone()),
        });
    };
    let mut params = Vec::with_capacity(param_nodes.len());
    for p in param_nodes {
        let Some(name) = p.as_symbol() else {
            return Err(CompileError {
                message: "LAMBDA parameter must be a symbol".into(),
                range: Some(p.range.clone()),
            });
        };
        params.push(name.to_string());
    }
    Ok((params, args[1]))
}

/// Count how many `LAMBDA`/`LABEL`/`DEFUN` forms will be compiled into standalone
/// `execution_tape` functions so we know the exact `FuncId` of `lisp_apply` ahead of time.
fn count_lambdas(expr: &SExpr) -> u32 {
    let Some(items) = expr.as_list() else {
        return 0;
    };
    let Some(head) = items.first().and_then(|x| x.as_symbol()) else {
        return items.iter().map(|e| count_lambdas(e)).sum();
    };
    match head {
        "QUOTE" => 0,
        "LAMBDA" => 1 + items.get(2).map_or(0, |b| count_lambdas(b)),
        "LABEL" => items.get(2).map_or(0, |lam| count_lambdas(lam)),
        "DEFUN" => 1 + items.get(3).map_or(0, |b| count_lambdas(b)),
        "DEFINE" => items
            .get(1)
            .and_then(|x| x.as_list())
            .map(|pairs| {
                pairs
                    .into_iter()
                    .filter_map(|p| p.as_list())
                    .filter_map(|kv| kv.get(1).copied())
                    .map(count_lambdas)
                    .sum()
            })
            .unwrap_or(0),
        "COND" => items[1..]
            .iter()
            .filter_map(|c| c.as_list())
            .flat_map(|parts| parts.into_iter())
            .map(count_lambdas)
            .sum(),
        _ => items[1..].iter().map(|e| count_lambdas(e)).sum(),
    }
}

fn declare_imports(builder: &mut ModuleBuilder) -> HostImports {
    HostImports {
        intern: builder.host_sig_for(
            SYM_INTERN,
            HostSig {
                args: vec![ValueType::Str],
                rets: vec![ValueType::I64],
            },
        ),
        int: builder.host_sig_for(
            SYM_INT,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        cons: builder.host_sig_for(
            SYM_CONS,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        car: builder.host_sig_for(
            SYM_CAR,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        cdr: builder.host_sig_for(
            SYM_CDR,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        atom: builder.host_sig_for(
            SYM_ATOM,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        eq: builder.host_sig_for(
            SYM_EQ,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        equal: builder.host_sig_for(
            SYM_EQUAL,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        numberp: builder.host_sig_for(
            SYM_NUMBERP,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        env_lookup: builder.host_sig_for(
            SYM_ENV_LOOKUP,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        env_extend: builder.host_sig_for(
            SYM_ENV_EXTEND,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64, ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        global_def: builder.host_sig_for(
            SYM_GLOBAL_DEF,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64],
                rets: vec![],
            },
        ),
        make_closure: builder.host_sig_for(
            SYM_MAKE_CLOSURE,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64, ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        closure_parts: builder.host_sig_for(
            SYM_CLOSURE_PARTS,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![ValueType::I64, ValueType::I64],
            },
        ),
        prim_apply: builder.host_sig_for(
            SYM_PRIM_APPLY,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        print: builder.host_sig_for(
            SYM_PRINT,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![],
            },
        ),
        terpri: builder.host_sig_for(
            SYM_TERPRI,
            HostSig {
                args: vec![],
                rets: vec![],
            },
        ),
    }
}

/// Compile a list of top-level LISP 1.5 expressions into verified `execution_tape` bytecode.
/// Returns `(CompiledLisp, main_func_id)`, where `main() -> I64` returns the value
/// handle of the last top-level expression.
pub fn compile_program(
    name: impl Into<String>,
    source: impl Into<String>,
    exprs: &[SExpr],
) -> Result<(CompiledLisp, FuncId), CompileError> {
    let name = name.into();
    let source = source.into();

    let total_lambdas: u32 = exprs.iter().map(count_lambdas).sum();
    let mut mc = ModuleCompiler::new(&name);
    // Lambdas occupy FuncId(0 .. total_lambdas), `lisp_apply` is FuncId(total_lambdas),
    // and `main` is FuncId(total_lambdas + 1).
    mc.apply_fid = FuncId(total_lambdas);

    let mut main_asm = Asm::new();
    main_asm.set_register_types(vec![ValueType::Unit]);
    let r_nil = main_asm.alloc_register(ValueType::I64);
    let r_t = main_asm.alloc_register(ValueType::I64);
    main_asm.const_i64(r_nil, VAL_NIL);
    main_asm.const_i64(r_t, VAL_T);

    let mut main_ranges: SpanMappings = Vec::new();
    let mut last_val = r_nil;
    for expr in exprs {
        last_val = mc.emit_expr(&mut main_asm, &mut main_ranges, expr, r_nil, r_nil, r_t)?;
    }
    main_asm.ret(Reg::EFFECT, &[last_val]);

    // Push `lisp_apply` right after all compiled lambdas!
    let actual_apply_fid = mc.emit_apply_dispatcher()?;
    debug_assert_eq!(actual_apply_fid, mc.apply_fid);

    // Push `main`
    let main_fid = mc
        .builder
        .push_function_checked(
            main_asm,
            FunctionSig {
                arg_types: vec![],
                ret_types: vec![ValueType::I64],
            },
        )
        .expect("compiler emits valid function bytecode");
    let _ = mc.builder.set_function_name(main_fid, "main");
    for (pc, r) in main_ranges {
        mc.all_mappings.push((main_fid, pc, r));
    }

    let verified = mc
        .builder
        .build_verified()
        .expect("compiler emits valid execution_tape bytecode");
    let program = verified.module().clone();
    let mappings = mc
        .all_mappings
        .into_iter()
        .map(|(func, pc, range)| SourceMapping {
            location: CodeLocation { func, pc },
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

    Ok((
        CompiledLisp {
            program,
            verified,
            source_map,
        },
        main_fid,
    ))
}
