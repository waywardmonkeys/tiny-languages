//! Compiles an R7RS-small Scheme subset directly to verified `execution_tape`
//! bytecode with exact `SourceMap` spans!
//!
//! Architecture:
//! - True **Lisp-1** with lexical environments (mutable environment frames so
//!   `set!`, internal `define`, and `letrec` work per R7RS-small!).
//! - Lambda bodies return one value or tail-call `scheme_apply`. It resolves
//!   a closure's function reference and host environment and tail-calls the
//!   function through a single shared signature.
//! - Supports R7RS-small core forms:
//!   `quote` / `'`, `quasiquote` / `` ` `` / `,` / `,@`, `if`, `cond` (`else`),
//!   `when`, `unless`, `and`, `or`, `begin`, `lambda` (fixed & variadic rest args),
//!   `define` (variable & `(define (f x ...) body...)`, including internal defines),
//!   `set!`, `let`, named `let`, `let*`, `letrec`.
//! - First-class primitives (`+`, `-`, `*`, `/`, `quotient`, `remainder`, `modulo`,
//!   `=`, `<`, `>`, `<=`, `>=`, `zero?`, `positive?`, `negative?`, `even?`, `odd?`,
//!   `abs`, `min`, `max`, `not`, `boolean?`, `null?`, `pair?`, `list?`, `number?`,
//!   `integer?`, `real?`, `string?`, `symbol?`, `vector?`, `procedure?`,
//!   `eq?`, `eqv?`, `equal?`, `cons`, `car`, `cdr`, `set-car!`, `set-cdr!`,
//!   `caar`/`cadr`/`cdar`/`cddr`/`caddr`, `list`, `length`, `append`, `reverse`,
//!   `list-ref`, `list-tail`, `assoc`, `member`, `vector`, `make-vector`,
//!   `vector-length`, `vector-ref`, `vector-set!`, `vector->list`, `list->vector`,
//!   `string-length`, `string-append`, `number->string`, `string->number`,
//!   `symbol->string`, `string->symbol`, `apply`, `display`, `write`, `newline`).

use crate::ast::{Datum, DatumKind};
use execution_tape::asm::{Asm, FunctionSig, ModuleBuilder, Reg};
use execution_tape::host::HostSig;
use execution_tape::host_binding::HostImport;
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
pub const VAL_FALSE: i64 = 1;
pub const VAL_TRUE: i64 = 2;
pub const VAL_VOID: i64 = 3;

/// Host ABI symbols used by compiled R7RS-small Scheme tapes.
pub const SYM_INTERN: &str = "s.intern";
pub const SYM_INT: &str = "s.int";
pub const SYM_FLOAT: &str = "s.float";
pub const SYM_STR: &str = "s.str";
pub const SYM_CHAR: &str = "s.char";
pub const SYM_NUM_LIT: &str = "s.num_lit";
pub const SYM_BYTEVEC_FROM_LIST: &str = "s.bytevec_from_list";
pub const SYM_CONS: &str = "s.cons";
pub const SYM_APPEND2: &str = "s.append2";
pub const SYM_LIST_TO_VEC: &str = "s.list_to_vec";
pub const SYM_ENV_NEW: &str = "s.env_new";
pub const SYM_ENV_DEFINE: &str = "s.env_define";
pub const SYM_ENV_SET: &str = "s.env_set";
pub const SYM_ENV_LOOKUP: &str = "s.env_lookup";
pub const SYM_ENV_BIND_PARAMS: &str = "s.env_bind_params";
pub const SYM_MAKE_CLOSURE: &str = "s.make_closure";
pub(crate) const MAKE_CLOSURE: HostImport = HostImport::new(
    SYM_MAKE_CLOSURE,
    &[ValueType::Func, ValueType::I64],
    &[ValueType::I64],
);
pub(crate) const CLOSURE_TARGET: HostImport =
    HostImport::new("s.closure_target", &[ValueType::I64], &[ValueType::Func]);
pub const SYM_CALL_DISPATCH: &str = "s.call_dispatch";
pub const SYM_PRIM_APPLY: &str = "s.prim_apply";
pub const SYM_UNPACK_APPLY: &str = "s.unpack_apply";

/// Trap code for runtime Scheme errors.
pub const TRAP_SCHEME_ERROR: u32 = 1;

/// Sentinel returned by `s.call_dispatch` when `fn_val` is `apply`.
pub const DISPATCH_APPLY_BUILTIN: i64 = -2;
/// Sentinel returned by `s.call_dispatch` when `fn_val` is a primitive (`prim_id` in 2nd ret).
pub const DISPATCH_PRIMITIVE: i64 = -1;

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

/// A compiled and statically verified R7RS-small Scheme tape + its exact source map.
pub struct CompiledScheme {
    pub program: Module,
    pub verified: VerifiedModule,
    pub source_map: SourceMap,
}

#[derive(Clone, Copy)]
struct HostImports {
    intern: HostSigId,
    int: HostSigId,
    float: HostSigId,
    str_val: HostSigId,
    char_val: HostSigId,
    num_lit: HostSigId,
    bytevec_from_list: HostSigId,
    cons: HostSigId,
    append2: HostSigId,
    list_to_vec: HostSigId,
    env_new: HostSigId,
    env_define: HostSigId,
    env_set: HostSigId,
    env_lookup: HostSigId,
    env_bind_params: HostSigId,
    make_closure: HostSigId,
    closure_target: HostSigId,
    call_dispatch: HostSigId,
    prim_apply: HostSigId,
    unpack_apply: HostSigId,
}

/// Core Scheme IR after macro/derived-form desugaring (`let`, `let*`, `letrec`,
/// `cond`, `when`, `unless`, named `let`, `(define (f x) ...)`).
#[derive(Debug, Clone)]
enum Expr {
    Const(Datum, Range<usize>),
    Quote(Datum, Range<usize>),
    Quasiquote(Datum, Range<usize>),
    Var(String, Range<usize>),
    If {
        test: Box<Expr>,
        then_br: Box<Expr>,
        else_br: Box<Expr>,
        range: Range<usize>,
    },
    Begin(Vec<Expr>, Range<usize>),
    And(Vec<Expr>, Range<usize>),
    Or(Vec<Expr>, Range<usize>),
    Define {
        name: String,
        val: Box<Expr>,
        range: Range<usize>,
    },
    Set {
        name: String,
        val: Box<Expr>,
        range: Range<usize>,
    },
    Lambda {
        name: Option<String>,
        params: Vec<String>,
        rest_param: Option<String>,
        body: Box<Expr>,
        range: Range<usize>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
        range: Range<usize>,
    },
}

fn parse_formals(datum: &Datum) -> Result<(Vec<String>, Option<String>), CompileError> {
    let mut params = Vec::new();
    let mut cur = datum;
    loop {
        match &cur.kind {
            DatumKind::Nil => return Ok((params, None)),
            DatumKind::Symbol(rest) => return Ok((params, Some(rest.clone()))),
            DatumKind::Cons(head, tail) => {
                let Some(sym) = head.as_symbol() else {
                    return Err(CompileError {
                        message: "lambda parameter must be a symbol".into(),
                        range: Some(head.range.clone()),
                    });
                };
                params.push(sym.to_string());
                cur = tail;
            }
            _ => {
                return Err(CompileError {
                    message: "invalid parameter list".into(),
                    range: Some(cur.range.clone()),
                });
            }
        }
    }
}

fn desugar_body(body: &[&Datum], range: &Range<usize>) -> Result<Expr, CompileError> {
    if body.is_empty() {
        return Err(CompileError {
            message: "empty body is not allowed".into(),
            range: Some(range.clone()),
        });
    }
    let exprs = body
        .iter()
        .map(|d| desugar(d))
        .collect::<Result<Vec<_>, _>>()?;
    if exprs.len() == 1 {
        Ok(exprs.into_iter().next().unwrap())
    } else {
        Ok(Expr::Begin(exprs, range.clone()))
    }
}

fn desugar(datum: &Datum) -> Result<Expr, CompileError> {
    let range = datum.range.clone();
    match &datum.kind {
        DatumKind::Bool(_)
        | DatumKind::Char(_)
        | DatumKind::Int(_)
        | DatumKind::Float(_)
        | DatumKind::NumLit(_)
        | DatumKind::Str(_) => Ok(Expr::Const(datum.clone(), range)),
        DatumKind::Vector(_) | DatumKind::Bytevector(_) => Ok(Expr::Quote(datum.clone(), range)),
        DatumKind::Nil => Ok(Expr::Quote(datum.clone(), range)),
        DatumKind::Symbol(s) => Ok(Expr::Var(s.clone(), range)),
        DatumKind::Cons(_, _) => {
            let Some(items) = datum.as_list() else {
                return Err(CompileError {
                    message: "cannot evaluate improper list".into(),
                    range: Some(range),
                });
            };
            let head = items[0];
            let args = &items[1..];
            if let Some(sym) = head.as_symbol() {
                match sym {
                    "quote" => {
                        if args.len() != 1 {
                            return Err(CompileError {
                                message: "quote expects 1 argument".into(),
                                range: Some(range),
                            });
                        }
                        return Ok(Expr::Quote(args[0].clone(), range));
                    }
                    "quasiquote" => {
                        if args.len() != 1 {
                            return Err(CompileError {
                                message: "quasiquote expects 1 argument".into(),
                                range: Some(range),
                            });
                        }
                        return Ok(Expr::Quasiquote(args[0].clone(), range));
                    }
                    "if" => {
                        if args.len() != 2 && args.len() != 3 {
                            return Err(CompileError {
                                message: "if expects 2 or 3 arguments".into(),
                                range: Some(range),
                            });
                        }
                        let test = Box::new(desugar(args[0])?);
                        let then_br = Box::new(desugar(args[1])?);
                        let else_br = if args.len() == 3 {
                            Box::new(desugar(args[2])?)
                        } else {
                            Box::new(Expr::Const(
                                Datum {
                                    kind: DatumKind::Bool(false),
                                    range: range.clone(),
                                },
                                range.clone(),
                            ))
                        };
                        return Ok(Expr::If {
                            test,
                            then_br,
                            else_br,
                            range,
                        });
                    }
                    "when" => {
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "when expects test and body".into(),
                                range: Some(range),
                            });
                        }
                        return Ok(Expr::If {
                            test: Box::new(desugar(args[0])?),
                            then_br: Box::new(desugar_body(&args[1..], &range)?),
                            else_br: Box::new(Expr::Const(
                                Datum {
                                    kind: DatumKind::Bool(false),
                                    range: range.clone(),
                                },
                                range.clone(),
                            )),
                            range,
                        });
                    }
                    "unless" => {
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "unless expects test and body".into(),
                                range: Some(range),
                            });
                        }
                        return Ok(Expr::If {
                            test: Box::new(desugar(args[0])?),
                            then_br: Box::new(Expr::Const(
                                Datum {
                                    kind: DatumKind::Bool(false),
                                    range: range.clone(),
                                },
                                range.clone(),
                            )),
                            else_br: Box::new(desugar_body(&args[1..], &range)?),
                            range,
                        });
                    }
                    "cond" => {
                        let mut acc = Expr::Const(
                            Datum {
                                kind: DatumKind::Bool(false),
                                range: range.clone(),
                            },
                            range.clone(),
                        );
                        for clause in args.iter().rev() {
                            let Some(parts) = clause.as_list() else {
                                return Err(CompileError {
                                    message: "cond clause must be a list".into(),
                                    range: Some(clause.range.clone()),
                                });
                            };
                            if parts.is_empty() {
                                return Err(CompileError {
                                    message: "empty cond clause".into(),
                                    range: Some(clause.range.clone()),
                                });
                            }
                            if parts[0].as_symbol() == Some("else") {
                                acc = desugar_body(&parts[1..], &clause.range)?;
                            } else if parts.len() == 1 {
                                // `(cond (test) ...)` returns `test` if truthy
                                let t = desugar(parts[0])?;
                                acc = Expr::Or(vec![t, acc], clause.range.clone());
                            } else if parts.len() == 3 && parts[1].as_symbol() == Some("=>") {
                                // `(cond (test => proc) ...)` binds test once and passes to proc if truthy
                                let tmp = "__cond_val".to_string();
                                let test_expr = desugar(parts[0])?;
                                let proc_expr = desugar(parts[2])?;
                                let r = clause.range.clone();
                                let body = Expr::If {
                                    test: Box::new(Expr::Var(tmp.clone(), r.clone())),
                                    then_br: Box::new(Expr::Call {
                                        callee: Box::new(proc_expr),
                                        args: vec![Expr::Var(tmp.clone(), r.clone())],
                                        range: r.clone(),
                                    }),
                                    else_br: Box::new(acc),
                                    range: r.clone(),
                                };
                                acc = Expr::Call {
                                    callee: Box::new(Expr::Lambda {
                                        name: None,
                                        params: vec![tmp],
                                        rest_param: None,
                                        body: Box::new(body),
                                        range: r.clone(),
                                    }),
                                    args: vec![test_expr],
                                    range: r,
                                };
                            } else {
                                let test = Box::new(desugar(parts[0])?);
                                let then_br = Box::new(desugar_body(&parts[1..], &clause.range)?);
                                acc = Expr::If {
                                    test,
                                    then_br,
                                    else_br: Box::new(acc),
                                    range: clause.range.clone(),
                                };
                            }
                        }
                        return Ok(acc);
                    }
                    "case" => {
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "case expects key and clauses".into(),
                                range: Some(range),
                            });
                        }
                        let key_expr = desugar(args[0])?;
                        let key_sym = "__case_key".to_string();
                        let mut acc = Expr::Const(
                            Datum {
                                kind: DatumKind::Bool(false),
                                range: range.clone(),
                            },
                            range.clone(),
                        );
                        for clause in args[1..].iter().rev() {
                            let Some(parts) = clause.as_list() else {
                                return Err(CompileError {
                                    message: "case clause must be a list".into(),
                                    range: Some(clause.range.clone()),
                                });
                            };
                            if parts.len() < 2 {
                                return Err(CompileError {
                                    message: "case clause needs datums and body".into(),
                                    range: Some(clause.range.clone()),
                                });
                            }
                            let cr = clause.range.clone();
                            let body = if parts.len() == 3 && parts[1].as_symbol() == Some("=>") {
                                Expr::Call {
                                    callee: Box::new(desugar(parts[2])?),
                                    args: vec![Expr::Var(key_sym.clone(), cr.clone())],
                                    range: cr.clone(),
                                }
                            } else {
                                desugar_body(&parts[1..], &cr)?
                            };
                            if parts[0].as_symbol() == Some("else") {
                                acc = body;
                            } else {
                                let test = Expr::Call {
                                    callee: Box::new(Expr::Var("memv".into(), cr.clone())),
                                    args: vec![
                                        Expr::Var(key_sym.clone(), cr.clone()),
                                        Expr::Quote(parts[0].clone(), parts[0].range.clone()),
                                    ],
                                    range: cr.clone(),
                                };
                                acc = Expr::If {
                                    test: Box::new(test),
                                    then_br: Box::new(body),
                                    else_br: Box::new(acc),
                                    range: cr,
                                };
                            }
                        }
                        return Ok(Expr::Call {
                            callee: Box::new(Expr::Lambda {
                                name: None,
                                params: vec![key_sym],
                                rest_param: None,
                                body: Box::new(acc),
                                range: range.clone(),
                            }),
                            args: vec![key_expr],
                            range,
                        });
                    }
                    "begin" => {
                        let exprs = args
                            .iter()
                            .map(|a| desugar(a))
                            .collect::<Result<Vec<_>, _>>()?;
                        return Ok(Expr::Begin(exprs, range));
                    }
                    "and" => {
                        let exprs = args
                            .iter()
                            .map(|a| desugar(a))
                            .collect::<Result<Vec<_>, _>>()?;
                        return Ok(Expr::And(exprs, range));
                    }
                    "or" => {
                        let exprs = args
                            .iter()
                            .map(|a| desugar(a))
                            .collect::<Result<Vec<_>, _>>()?;
                        return Ok(Expr::Or(exprs, range));
                    }
                    "lambda" => {
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "lambda expects formals and body".into(),
                                range: Some(range),
                            });
                        }
                        let (params, rest_param) = parse_formals(args[0])?;
                        let body = Box::new(desugar_body(&args[1..], &range)?);
                        return Ok(Expr::Lambda {
                            name: None,
                            params,
                            rest_param,
                            body,
                            range,
                        });
                    }
                    "define" => {
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "define expects name and value/body".into(),
                                range: Some(range),
                            });
                        }
                        if let Some(var_name) = args[0].as_symbol() {
                            if args.len() != 2 {
                                return Err(CompileError {
                                    message: "variable define expects 2 arguments".into(),
                                    range: Some(range),
                                });
                            }
                            let mut val = desugar(args[1])?;
                            if let Expr::Lambda { ref mut name, .. } = val {
                                *name = Some(var_name.to_string());
                            }
                            return Ok(Expr::Define {
                                name: var_name.to_string(),
                                val: Box::new(val),
                                range,
                            });
                        }
                        // Procedure shorthand: `(define (f x y . rest) body...)`
                        if let DatumKind::Cons(fn_head, formals) = &args[0].kind {
                            let Some(fn_name) = fn_head.as_symbol() else {
                                return Err(CompileError {
                                    message: "procedure define name must be a symbol".into(),
                                    range: Some(fn_head.range.clone()),
                                });
                            };
                            let (params, rest_param) = parse_formals(formals)?;
                            let body = Box::new(desugar_body(&args[1..], &range)?);
                            return Ok(Expr::Define {
                                name: fn_name.to_string(),
                                val: Box::new(Expr::Lambda {
                                    name: Some(fn_name.to_string()),
                                    params,
                                    rest_param,
                                    body,
                                    range: range.clone(),
                                }),
                                range,
                            });
                        }
                        return Err(CompileError {
                            message: "invalid define target".into(),
                            range: Some(args[0].range.clone()),
                        });
                    }
                    "set!" => {
                        if args.len() != 2 {
                            return Err(CompileError {
                                message: "set! expects 2 arguments".into(),
                                range: Some(range),
                            });
                        }
                        let Some(name) = args[0].as_symbol() else {
                            return Err(CompileError {
                                message: "set! target must be a symbol".into(),
                                range: Some(args[0].range.clone()),
                            });
                        };
                        return Ok(Expr::Set {
                            name: name.to_string(),
                            val: Box::new(desugar(args[1])?),
                            range,
                        });
                    }
                    "let" => {
                        // Support both `(let ((x e)...) body...)` and named `(let loop ((x e)...) body...)`
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "let expects bindings and body".into(),
                                range: Some(range),
                            });
                        }
                        if let Some(loop_name) = args[0].as_symbol() {
                            if args.len() < 3 {
                                return Err(CompileError {
                                    message: "named let expects name, bindings, and body".into(),
                                    range: Some(range),
                                });
                            }
                            let (params, inits) = parse_let_bindings(args[1])?;
                            let body = desugar_body(&args[2..], &range)?;
                            // Desugar `(let loop ((p i)...) body)` into:
                            // `((lambda () (define loop (lambda (p...) body)) (loop i...)))`
                            let loop_fn = Expr::Lambda {
                                name: Some(loop_name.to_string()),
                                params,
                                rest_param: None,
                                body: Box::new(body),
                                range: range.clone(),
                            };
                            let def = Expr::Define {
                                name: loop_name.to_string(),
                                val: Box::new(loop_fn),
                                range: range.clone(),
                            };
                            let call = Expr::Call {
                                callee: Box::new(Expr::Var(loop_name.to_string(), range.clone())),
                                args: inits,
                                range: range.clone(),
                            };
                            let wrapper = Expr::Lambda {
                                name: None,
                                params: vec![],
                                rest_param: None,
                                body: Box::new(Expr::Begin(vec![def, call], range.clone())),
                                range: range.clone(),
                            };
                            return Ok(Expr::Call {
                                callee: Box::new(wrapper),
                                args: vec![],
                                range,
                            });
                        }
                        let (params, inits) = parse_let_bindings(args[0])?;
                        let body = desugar_body(&args[1..], &range)?;
                        return Ok(Expr::Call {
                            callee: Box::new(Expr::Lambda {
                                name: None,
                                params,
                                rest_param: None,
                                body: Box::new(body),
                                range: range.clone(),
                            }),
                            args: inits,
                            range,
                        });
                    }
                    "let*" => {
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "let* expects bindings and body".into(),
                                range: Some(range),
                            });
                        }
                        let (params, inits) = parse_let_bindings(args[0])?;
                        let mut acc = desugar_body(&args[1..], &range)?;
                        for (p, init) in params.into_iter().zip(inits).rev() {
                            acc = Expr::Call {
                                callee: Box::new(Expr::Lambda {
                                    name: None,
                                    params: vec![p],
                                    rest_param: None,
                                    body: Box::new(acc),
                                    range: range.clone(),
                                }),
                                args: vec![init],
                                range: range.clone(),
                            };
                        }
                        return Ok(acc);
                    }
                    "letrec" | "letrec*" => {
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "letrec expects bindings and body".into(),
                                range: Some(range),
                            });
                        }
                        let (params, inits) = parse_let_bindings(args[0])?;
                        let body = desugar_body(&args[1..], &range)?;
                        // `((lambda (p...) (set! p init)... body) #f ...)`
                        let mut seq = Vec::with_capacity(params.len() + 1);
                        let mut dummy_args = Vec::with_capacity(params.len());
                        for (p, init) in params.iter().zip(inits) {
                            seq.push(Expr::Set {
                                name: p.clone(),
                                val: Box::new(init),
                                range: range.clone(),
                            });
                            dummy_args.push(Expr::Const(
                                Datum {
                                    kind: DatumKind::Bool(false),
                                    range: range.clone(),
                                },
                                range.clone(),
                            ));
                        }
                        seq.push(body);
                        return Ok(Expr::Call {
                            callee: Box::new(Expr::Lambda {
                                name: None,
                                params,
                                rest_param: None,
                                body: Box::new(Expr::Begin(seq, range.clone())),
                                range: range.clone(),
                            }),
                            args: dummy_args,
                            range,
                        });
                    }
                    "do" => {
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "do expects bindings and termination clause".into(),
                                range: Some(range),
                            });
                        }
                        let Some(binding_specs) = args[0].as_list() else {
                            return Err(CompileError {
                                message: "do bindings must be a proper list".into(),
                                range: Some(args[0].range.clone()),
                            });
                        };
                        let mut vars = Vec::with_capacity(binding_specs.len());
                        let mut inits = Vec::with_capacity(binding_specs.len());
                        let mut steps = Vec::with_capacity(binding_specs.len());
                        for spec in binding_specs {
                            let Some(parts) = spec.as_list() else {
                                return Err(CompileError {
                                    message: "do binding must be (var init [step])".into(),
                                    range: Some(spec.range.clone()),
                                });
                            };
                            if parts.len() < 2 || parts.len() > 3 {
                                return Err(CompileError {
                                    message: "do binding must have 2 or 3 elements".into(),
                                    range: Some(spec.range.clone()),
                                });
                            }
                            let Some(var_name) = parts[0].as_symbol() else {
                                return Err(CompileError {
                                    message: "do variable name must be a symbol".into(),
                                    range: Some(parts[0].range.clone()),
                                });
                            };
                            vars.push(var_name.to_string());
                            inits.push(desugar(parts[1])?);
                            if parts.len() == 3 {
                                steps.push(desugar(parts[2])?);
                            } else {
                                steps.push(Expr::Var(var_name.to_string(), parts[0].range.clone()));
                            }
                        }
                        let Some(term_parts) = args[1].as_list() else {
                            return Err(CompileError {
                                message: "do termination clause must be a list".into(),
                                range: Some(args[1].range.clone()),
                            });
                        };
                        if term_parts.is_empty() {
                            return Err(CompileError {
                                message: "do termination clause cannot be empty".into(),
                                range: Some(args[1].range.clone()),
                            });
                        }
                        let test = Box::new(desugar(term_parts[0])?);
                        let then_br = if term_parts.len() == 1 {
                            Box::new(Expr::Const(
                                Datum {
                                    kind: DatumKind::Bool(false),
                                    range: range.clone(),
                                },
                                range.clone(),
                            ))
                        } else {
                            Box::new(desugar_body(&term_parts[1..], &args[1].range)?)
                        };
                        let loop_name = "__do_loop".to_string();
                        let mut iter_seq = Vec::with_capacity(args.len() - 1);
                        for cmd in &args[2..] {
                            iter_seq.push(desugar(cmd)?);
                        }
                        iter_seq.push(Expr::Call {
                            callee: Box::new(Expr::Var(loop_name.clone(), range.clone())),
                            args: steps,
                            range: range.clone(),
                        });
                        let else_br = Box::new(Expr::Begin(iter_seq, range.clone()));
                        let loop_lambda = Expr::Lambda {
                            name: Some(loop_name.clone()),
                            params: vars,
                            rest_param: None,
                            body: Box::new(Expr::If {
                                test,
                                then_br,
                                else_br,
                                range: range.clone(),
                            }),
                            range: range.clone(),
                        };
                        return Ok(Expr::Call {
                            callee: Box::new(Expr::Lambda {
                                name: None,
                                params: vec![loop_name.clone()],
                                rest_param: None,
                                body: Box::new(Expr::Begin(
                                    vec![
                                        Expr::Set {
                                            name: loop_name.clone(),
                                            val: Box::new(loop_lambda),
                                            range: range.clone(),
                                        },
                                        Expr::Call {
                                            callee: Box::new(Expr::Var(loop_name, range.clone())),
                                            args: inits,
                                            range: range.clone(),
                                        },
                                    ],
                                    range.clone(),
                                )),
                                range: range.clone(),
                            }),
                            args: vec![Expr::Const(
                                Datum {
                                    kind: DatumKind::Bool(false),
                                    range: range.clone(),
                                },
                                range.clone(),
                            )],
                            range,
                        });
                    }
                    "delay" => {
                        if args.len() != 1 {
                            return Err(CompileError {
                                message: "delay expects 1 expression".into(),
                                range: Some(range),
                            });
                        }
                        let thunk = Expr::Lambda {
                            name: None,
                            params: vec![],
                            rest_param: None,
                            body: Box::new(Expr::Call {
                                callee: Box::new(Expr::Var("make-promise".into(), range.clone())),
                                args: vec![desugar(args[0])?],
                                range: range.clone(),
                            }),
                            range: range.clone(),
                        };
                        return Ok(Expr::Call {
                            callee: Box::new(Expr::Var("__make-promise-box".into(), range.clone())),
                            args: vec![
                                Expr::Const(
                                    Datum {
                                        kind: DatumKind::Bool(false),
                                        range: range.clone(),
                                    },
                                    range.clone(),
                                ),
                                thunk,
                            ],
                            range,
                        });
                    }
                    "delay-force" => {
                        if args.len() != 1 {
                            return Err(CompileError {
                                message: "delay-force expects 1 expression".into(),
                                range: Some(range),
                            });
                        }
                        let thunk = Expr::Lambda {
                            name: None,
                            params: vec![],
                            rest_param: None,
                            body: Box::new(desugar(args[0])?),
                            range: range.clone(),
                        };
                        return Ok(Expr::Call {
                            callee: Box::new(Expr::Var("__make-promise-box".into(), range.clone())),
                            args: vec![
                                Expr::Const(
                                    Datum {
                                        kind: DatumKind::Bool(false),
                                        range: range.clone(),
                                    },
                                    range.clone(),
                                ),
                                thunk,
                            ],
                            range,
                        });
                    }
                    "case-lambda" => {
                        // `(case-lambda ((formals) body...) ...)` ->
                        // `(lambda __cl_args (cond ((= (length __cl_args) N) (apply (lambda formals body...) __cl_args)) ...))`
                        let args_sym = "__cl_args".to_string();
                        let mut acc = Expr::Call {
                            callee: Box::new(Expr::Var("error".into(), range.clone())),
                            args: vec![Expr::Const(
                                Datum {
                                    kind: DatumKind::Str("case-lambda: no matching clause".into()),
                                    range: range.clone(),
                                },
                                range.clone(),
                            )],
                            range: range.clone(),
                        };
                        for clause in args.iter().rev() {
                            let Some(parts) = clause.as_list() else {
                                return Err(CompileError {
                                    message: "case-lambda clause must be a list".into(),
                                    range: Some(clause.range.clone()),
                                });
                            };
                            if parts.len() < 2 {
                                return Err(CompileError {
                                    message: "case-lambda clause expects formals and body".into(),
                                    range: Some(clause.range.clone()),
                                });
                            }
                            let (params, rest_param) = parse_formals(parts[0])?;
                            let body = Box::new(desugar_body(&parts[1..], &clause.range)?);
                            let n = params.len() as i64;
                            let cmp_op = if rest_param.is_some() { ">=" } else { "=" };
                            let len_call = Expr::Call {
                                callee: Box::new(Expr::Var("length".into(), clause.range.clone())),
                                args: vec![Expr::Var(args_sym.clone(), clause.range.clone())],
                                range: clause.range.clone(),
                            };
                            let test = Expr::Call {
                                callee: Box::new(Expr::Var(cmp_op.into(), clause.range.clone())),
                                args: vec![
                                    len_call,
                                    Expr::Const(
                                        Datum {
                                            kind: DatumKind::Int(n),
                                            range: clause.range.clone(),
                                        },
                                        clause.range.clone(),
                                    ),
                                ],
                                range: clause.range.clone(),
                            };
                            let clause_fn = Expr::Lambda {
                                name: None,
                                params,
                                rest_param,
                                body,
                                range: clause.range.clone(),
                            };
                            let then_br = Expr::Call {
                                callee: Box::new(Expr::Var("apply".into(), clause.range.clone())),
                                args: vec![
                                    clause_fn,
                                    Expr::Var(args_sym.clone(), clause.range.clone()),
                                ],
                                range: clause.range.clone(),
                            };
                            acc = Expr::If {
                                test: Box::new(test),
                                then_br: Box::new(then_br),
                                else_br: Box::new(acc),
                                range: clause.range.clone(),
                            };
                        }
                        return Ok(Expr::Lambda {
                            name: None,
                            params: vec![],
                            rest_param: Some(args_sym),
                            body: Box::new(acc),
                            range,
                        });
                    }
                    "parameterize" => {
                        // `(parameterize ((p1 v1) ...) body...)` -> save old values, set new, run body, restore old!
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "parameterize expects bindings and body".into(),
                                range: Some(range),
                            });
                        }
                        let Some(pairs) = args[0].as_list() else {
                            return Err(CompileError {
                                message: "parameterize bindings must be a list".into(),
                                range: Some(args[0].range.clone()),
                            });
                        };
                        let mut acc = desugar_body(&args[1..], &range)?;
                        for (i, pair) in pairs.iter().enumerate().rev() {
                            let Some(parts) = pair.as_list() else {
                                return Err(CompileError {
                                    message: "parameterize binding must be (param val)".into(),
                                    range: Some(pair.range.clone()),
                                });
                            };
                            if parts.len() != 2 {
                                return Err(CompileError {
                                    message: "parameterize binding expects 2 elements".into(),
                                    range: Some(pair.range.clone()),
                                });
                            }
                            let p_var = format!("__pm_p{i}");
                            let old_var = format!("__pm_old{i}");
                            let res_var = format!("__pm_res{i}");
                            let p_expr = desugar(parts[0])?;
                            let v_expr = desugar(parts[1])?;
                            // ((lambda (p)
                            //    ((lambda (old)
                            //       (p v)
                            //       ((lambda (res) (p old) res) body))
                            //     (p)))
                            //  p_expr)
                            let restore_and_ret = Expr::Call {
                                callee: Box::new(Expr::Lambda {
                                    name: None,
                                    params: vec![res_var.clone()],
                                    rest_param: None,
                                    body: Box::new(Expr::Begin(
                                        vec![
                                            Expr::Call {
                                                callee: Box::new(Expr::Var(
                                                    p_var.clone(),
                                                    range.clone(),
                                                )),
                                                args: vec![Expr::Var(
                                                    old_var.clone(),
                                                    range.clone(),
                                                )],
                                                range: range.clone(),
                                            },
                                            Expr::Var(res_var, range.clone()),
                                        ],
                                        range.clone(),
                                    )),
                                    range: range.clone(),
                                }),
                                args: vec![acc],
                                range: range.clone(),
                            };
                            let set_and_run = Expr::Call {
                                callee: Box::new(Expr::Lambda {
                                    name: None,
                                    params: vec![old_var],
                                    rest_param: None,
                                    body: Box::new(Expr::Begin(
                                        vec![
                                            Expr::Call {
                                                callee: Box::new(Expr::Var(
                                                    p_var.clone(),
                                                    range.clone(),
                                                )),
                                                args: vec![v_expr],
                                                range: range.clone(),
                                            },
                                            restore_and_ret,
                                        ],
                                        range.clone(),
                                    )),
                                    range: range.clone(),
                                }),
                                args: vec![Expr::Call {
                                    callee: Box::new(Expr::Var(p_var.clone(), range.clone())),
                                    args: vec![],
                                    range: range.clone(),
                                }],
                                range: range.clone(),
                            };
                            acc = Expr::Call {
                                callee: Box::new(Expr::Lambda {
                                    name: None,
                                    params: vec![p_var],
                                    rest_param: None,
                                    body: Box::new(set_and_run),
                                    range: range.clone(),
                                }),
                                args: vec![p_expr],
                                range: range.clone(),
                            };
                        }
                        return Ok(acc);
                    }
                    "let-values" | "let*-values" => {
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "let-values expects bindings and body".into(),
                                range: Some(range),
                            });
                        }
                        let Some(clauses) = args[0].as_list() else {
                            return Err(CompileError {
                                message: "let-values bindings must be a list".into(),
                                range: Some(args[0].range.clone()),
                            });
                        };
                        let body = desugar_body(&args[1..], &range)?;
                        if clauses.is_empty() {
                            // `(let-values () body...)` still introduces a fresh lexical scope!
                            return Ok(Expr::Call {
                                callee: Box::new(Expr::Lambda {
                                    name: None,
                                    params: vec![],
                                    rest_param: None,
                                    body: Box::new(body),
                                    range: range.clone(),
                                }),
                                args: vec![],
                                range,
                            });
                        }
                        // Nest each clause via `(call-with-values (lambda () init) (lambda formals ...))`
                        // (For `let-values` with multiple clauses, evaluate all inits first into temp lists!)
                        if sym == "let*-values" || clauses.len() == 1 {
                            let mut acc = body;
                            for clause in clauses.iter().rev() {
                                let Some(parts) = clause.as_list() else {
                                    return Err(CompileError {
                                        message: "let-values clause must be (formals init)".into(),
                                        range: Some(clause.range.clone()),
                                    });
                                };
                                if parts.len() != 2 {
                                    return Err(CompileError {
                                        message: "let-values clause expects 2 elements".into(),
                                        range: Some(clause.range.clone()),
                                    });
                                }
                                let (params, rest_param) = parse_formals(parts[0])?;
                                let init = desugar(parts[1])?;
                                acc = Expr::Call {
                                    callee: Box::new(Expr::Var(
                                        "apply".into(),
                                        clause.range.clone(),
                                    )),
                                    args: vec![
                                        Expr::Lambda {
                                            name: None,
                                            params,
                                            rest_param,
                                            body: Box::new(acc),
                                            range: clause.range.clone(),
                                        },
                                        Expr::Call {
                                            callee: Box::new(Expr::Var(
                                                "__unpack-values".into(),
                                                clause.range.clone(),
                                            )),
                                            args: vec![init],
                                            range: clause.range.clone(),
                                        },
                                    ],
                                    range: clause.range.clone(),
                                };
                            }
                            return Ok(acc);
                        } else {
                            // Parallel `let-values`: bind temp vars to unpacked value lists first, then apply each!
                            let mut tmp_names = Vec::with_capacity(clauses.len());
                            let mut tmp_inits = Vec::with_capacity(clauses.len());
                            let mut parsed_formals = Vec::with_capacity(clauses.len());
                            for (i, clause) in clauses.iter().enumerate() {
                                let Some(parts) = clause.as_list() else {
                                    return Err(CompileError {
                                        message: "let-values clause must be (formals init)".into(),
                                        range: Some(clause.range.clone()),
                                    });
                                };
                                if parts.len() != 2 {
                                    return Err(CompileError {
                                        message: "let-values clause expects 2 elements".into(),
                                        range: Some(clause.range.clone()),
                                    });
                                }
                                parsed_formals.push(parse_formals(parts[0])?);
                                tmp_names.push(format!("__lv_t{i}"));
                                tmp_inits.push(Expr::Call {
                                    callee: Box::new(Expr::Var(
                                        "__unpack-values".into(),
                                        clause.range.clone(),
                                    )),
                                    args: vec![desugar(parts[1])?],
                                    range: clause.range.clone(),
                                });
                            }
                            let mut acc = body;
                            for ((params, rest_param), tname) in
                                parsed_formals.into_iter().zip(tmp_names.iter()).rev()
                            {
                                acc = Expr::Call {
                                    callee: Box::new(Expr::Var("apply".into(), range.clone())),
                                    args: vec![
                                        Expr::Lambda {
                                            name: None,
                                            params,
                                            rest_param,
                                            body: Box::new(acc),
                                            range: range.clone(),
                                        },
                                        Expr::Var(tname.clone(), range.clone()),
                                    ],
                                    range: range.clone(),
                                };
                            }
                            return Ok(Expr::Call {
                                callee: Box::new(Expr::Lambda {
                                    name: None,
                                    params: tmp_names,
                                    rest_param: None,
                                    body: Box::new(acc),
                                    range: range.clone(),
                                }),
                                args: tmp_inits,
                                range,
                            });
                        }
                    }
                    "define-values" => {
                        // `(define-values formals expr)`
                        if args.len() != 2 {
                            return Err(CompileError {
                                message: "define-values expects formals and expression".into(),
                                range: Some(range),
                            });
                        }
                        let (params, rest_param) = parse_formals(args[0])?;
                        let init = desugar(args[1])?;
                        let list_var = "__dv_vals".to_string();
                        let mut seq = Vec::new();
                        // Define temp list `__dv_vals` holding `(__unpack-values init)`
                        seq.push(Expr::Define {
                            name: list_var.clone(),
                            val: Box::new(Expr::Call {
                                callee: Box::new(Expr::Var(
                                    "__unpack-values".into(),
                                    range.clone(),
                                )),
                                args: vec![init],
                                range: range.clone(),
                            }),
                            range: range.clone(),
                        });
                        for (i, pname) in params.iter().enumerate() {
                            seq.push(Expr::Define {
                                name: pname.clone(),
                                val: Box::new(Expr::Call {
                                    callee: Box::new(Expr::Var("list-ref".into(), range.clone())),
                                    args: vec![
                                        Expr::Var(list_var.clone(), range.clone()),
                                        Expr::Const(
                                            Datum {
                                                kind: DatumKind::Int(i as i64),
                                                range: range.clone(),
                                            },
                                            range.clone(),
                                        ),
                                    ],
                                    range: range.clone(),
                                }),
                                range: range.clone(),
                            });
                        }
                        if let Some(rname) = rest_param {
                            seq.push(Expr::Define {
                                name: rname,
                                val: Box::new(Expr::Call {
                                    callee: Box::new(Expr::Var("list-tail".into(), range.clone())),
                                    args: vec![
                                        Expr::Var(list_var, range.clone()),
                                        Expr::Const(
                                            Datum {
                                                kind: DatumKind::Int(params.len() as i64),
                                                range: range.clone(),
                                            },
                                            range.clone(),
                                        ),
                                    ],
                                    range: range.clone(),
                                }),
                                range: range.clone(),
                            });
                        }
                        return Ok(Expr::Begin(seq, range));
                    }
                    "define-record-type" => {
                        // `(define-record-type <name> (ctor field...) pred (field acc [mut]) ...)`
                        if args.len() < 3 {
                            return Err(CompileError {
                                message:
                                    "define-record-type expects name, constructor, and predicate"
                                        .into(),
                                range: Some(range),
                            });
                        }
                        let Some(type_name) = args[0].as_symbol() else {
                            return Err(CompileError {
                                message: "define-record-type name must be a symbol".into(),
                                range: Some(args[0].range.clone()),
                            });
                        };
                        let Some(ctor_parts) = args[1].as_list() else {
                            return Err(CompileError {
                                message: "define-record-type constructor must be (name field...)"
                                    .into(),
                                range: Some(args[1].range.clone()),
                            });
                        };
                        let Some(ctor_name) = ctor_parts.first().and_then(|d| d.as_symbol()) else {
                            return Err(CompileError {
                                message: "define-record-type constructor name must be a symbol"
                                    .into(),
                                range: Some(args[1].range.clone()),
                            });
                        };
                        let Some(pred_name) = args[2].as_symbol() else {
                            return Err(CompileError {
                                message: "define-record-type predicate must be a symbol".into(),
                                range: Some(args[2].range.clone()),
                            });
                        };
                        let ctor_fields: Vec<String> = ctor_parts[1..]
                            .iter()
                            .map(|d| {
                                d.as_symbol()
                                    .map(str::to_string)
                                    .ok_or_else(|| CompileError {
                                        message: "record constructor field must be a symbol".into(),
                                        range: Some(d.range.clone()),
                                    })
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let tag_datum = Datum {
                            kind: DatumKind::Symbol(type_name.to_string()),
                            range: args[0].range.clone(),
                        };
                        let mut defs = Vec::new();
                        // Collect field order from field specs
                        let mut all_fields: Vec<String> = Vec::new();
                        let mut accessors: Vec<(String, usize, Option<String>)> = Vec::new();
                        for spec in &args[3..] {
                            let Some(sp) = spec.as_list() else {
                                return Err(CompileError {
                                    message: "record field spec must be (field acc [mut])".into(),
                                    range: Some(spec.range.clone()),
                                });
                            };
                            if sp.len() < 2 || sp.len() > 3 {
                                return Err(CompileError {
                                    message: "record field spec expects 2 or 3 elements".into(),
                                    range: Some(spec.range.clone()),
                                });
                            }
                            let fname = sp[0]
                                .as_symbol()
                                .ok_or_else(|| CompileError {
                                    message: "record field name must be a symbol".into(),
                                    range: Some(sp[0].range.clone()),
                                })?
                                .to_string();
                            let acc_name = sp[1]
                                .as_symbol()
                                .ok_or_else(|| CompileError {
                                    message: "record accessor name must be a symbol".into(),
                                    range: Some(sp[1].range.clone()),
                                })?
                                .to_string();
                            let mut_name = if sp.len() == 3 {
                                Some(
                                    sp[2]
                                        .as_symbol()
                                        .ok_or_else(|| CompileError {
                                            message: "record mutator name must be a symbol".into(),
                                            range: Some(sp[2].range.clone()),
                                        })?
                                        .to_string(),
                                )
                            } else {
                                None
                            };
                            let idx = all_fields.len();
                            all_fields.push(fname);
                            accessors.push((acc_name, idx, mut_name));
                        }
                        // Constructor: `(define (ctor f1 f2 ...) (__make-record 'tag val_for_slot0 ...))`
                        let mut ctor_call_args =
                            vec![Expr::Quote(tag_datum.clone(), range.clone())];
                        for field_name in &all_fields {
                            if ctor_fields.contains(field_name) {
                                ctor_call_args.push(Expr::Var(field_name.clone(), range.clone()));
                            } else {
                                ctor_call_args.push(Expr::Const(
                                    Datum {
                                        kind: DatumKind::Bool(false),
                                        range: range.clone(),
                                    },
                                    range.clone(),
                                ));
                            }
                        }
                        defs.push(Expr::Define {
                            name: ctor_name.to_string(),
                            val: Box::new(Expr::Lambda {
                                name: Some(ctor_name.to_string()),
                                params: ctor_fields,
                                rest_param: None,
                                body: Box::new(Expr::Call {
                                    callee: Box::new(Expr::Var(
                                        "__make-record".into(),
                                        range.clone(),
                                    )),
                                    args: ctor_call_args,
                                    range: range.clone(),
                                }),
                                range: range.clone(),
                            }),
                            range: range.clone(),
                        });
                        // Predicate: `(define (pred obj) (__record-is? 'tag obj))`
                        defs.push(Expr::Define {
                            name: pred_name.to_string(),
                            val: Box::new(Expr::Lambda {
                                name: Some(pred_name.to_string()),
                                params: vec!["__r".into()],
                                rest_param: None,
                                body: Box::new(Expr::Call {
                                    callee: Box::new(Expr::Var(
                                        "__record-is?".into(),
                                        range.clone(),
                                    )),
                                    args: vec![
                                        Expr::Quote(tag_datum, range.clone()),
                                        Expr::Var("__r".into(), range.clone()),
                                    ],
                                    range: range.clone(),
                                }),
                                range: range.clone(),
                            }),
                            range: range.clone(),
                        });
                        // Accessors & optional mutators
                        for (acc_name, idx, mut_name) in accessors {
                            defs.push(Expr::Define {
                                name: acc_name.clone(),
                                val: Box::new(Expr::Lambda {
                                    name: Some(acc_name),
                                    params: vec!["__r".into()],
                                    rest_param: None,
                                    body: Box::new(Expr::Call {
                                        callee: Box::new(Expr::Var(
                                            "__record-ref".into(),
                                            range.clone(),
                                        )),
                                        args: vec![
                                            Expr::Var("__r".into(), range.clone()),
                                            Expr::Const(
                                                Datum {
                                                    kind: DatumKind::Int(idx as i64),
                                                    range: range.clone(),
                                                },
                                                range.clone(),
                                            ),
                                        ],
                                        range: range.clone(),
                                    }),
                                    range: range.clone(),
                                }),
                                range: range.clone(),
                            });
                            if let Some(mname) = mut_name {
                                defs.push(Expr::Define {
                                    name: mname.clone(),
                                    val: Box::new(Expr::Lambda {
                                        name: Some(mname),
                                        params: vec!["__r".into(), "__v".into()],
                                        rest_param: None,
                                        body: Box::new(Expr::Call {
                                            callee: Box::new(Expr::Var(
                                                "__record-set!".into(),
                                                range.clone(),
                                            )),
                                            args: vec![
                                                Expr::Var("__r".into(), range.clone()),
                                                Expr::Const(
                                                    Datum {
                                                        kind: DatumKind::Int(idx as i64),
                                                        range: range.clone(),
                                                    },
                                                    range.clone(),
                                                ),
                                                Expr::Var("__v".into(), range.clone()),
                                            ],
                                            range: range.clone(),
                                        }),
                                        range: range.clone(),
                                    }),
                                    range: range.clone(),
                                });
                            }
                        }
                        return Ok(Expr::Begin(defs, range));
                    }
                    "guard" => {
                        // `(guard (var clause...) body...)`
                        if args.len() < 2 {
                            return Err(CompileError {
                                message: "guard expects (var clause...) and body".into(),
                                range: Some(range),
                            });
                        }
                        let Some(g_parts) = args[0].as_list() else {
                            return Err(CompileError {
                                message: "guard header must be (var clause...)".into(),
                                range: Some(args[0].range.clone()),
                            });
                        };
                        let Some(exn_var) = g_parts.first().and_then(|d| d.as_symbol()) else {
                            return Err(CompileError {
                                message: "guard variable must be a symbol".into(),
                                range: Some(args[0].range.clone()),
                            });
                        };
                        let body = desugar_body(&args[1..], &range)?;
                        // Build `cond` over guard clauses, defaulting to `(raise exn_var)` if none match!
                        let mut cond_acc = Expr::Call {
                            callee: Box::new(Expr::Var("raise".into(), range.clone())),
                            args: vec![Expr::Var(exn_var.to_string(), range.clone())],
                            range: range.clone(),
                        };
                        for clause in g_parts[1..].iter().rev() {
                            let Some(parts) = clause.as_list() else {
                                return Err(CompileError {
                                    message: "guard clause must be a list".into(),
                                    range: Some(clause.range.clone()),
                                });
                            };
                            if parts.is_empty() {
                                return Err(CompileError {
                                    message: "empty guard clause".into(),
                                    range: Some(clause.range.clone()),
                                });
                            }
                            if parts[0].as_symbol() == Some("else") {
                                cond_acc = desugar_body(&parts[1..], &clause.range)?;
                            } else if parts.len() == 1 {
                                let t = desugar(parts[0])?;
                                cond_acc = Expr::Or(vec![t, cond_acc], clause.range.clone());
                            } else if parts.len() == 3 && parts[1].as_symbol() == Some("=>") {
                                let tmp = "__guard_tmp".to_string();
                                let test_expr = desugar(parts[0])?;
                                let fn_expr = desugar(parts[2])?;
                                let call_fn = Expr::Call {
                                    callee: Box::new(fn_expr),
                                    args: vec![Expr::Var(tmp.clone(), clause.range.clone())],
                                    range: clause.range.clone(),
                                };
                                cond_acc = Expr::Call {
                                    callee: Box::new(Expr::Lambda {
                                        name: None,
                                        params: vec![tmp.clone()],
                                        rest_param: None,
                                        body: Box::new(Expr::If {
                                            test: Box::new(Expr::Var(tmp, clause.range.clone())),
                                            then_br: Box::new(call_fn),
                                            else_br: Box::new(cond_acc),
                                            range: clause.range.clone(),
                                        }),
                                        range: clause.range.clone(),
                                    }),
                                    args: vec![test_expr],
                                    range: clause.range.clone(),
                                };
                            } else {
                                let test = Box::new(desugar(parts[0])?);
                                let then_br = Box::new(desugar_body(&parts[1..], &clause.range)?);
                                cond_acc = Expr::If {
                                    test,
                                    then_br,
                                    else_br: Box::new(cond_acc),
                                    range: clause.range.clone(),
                                };
                            }
                        }
                        return Ok(Expr::Call {
                            callee: Box::new(Expr::Var("__guard-run".into(), range.clone())),
                            args: vec![
                                Expr::Lambda {
                                    name: None,
                                    params: vec![],
                                    rest_param: None,
                                    body: Box::new(body),
                                    range: range.clone(),
                                },
                                Expr::Lambda {
                                    name: None,
                                    params: vec![exn_var.to_string()],
                                    rest_param: None,
                                    body: Box::new(cond_acc),
                                    range: range.clone(),
                                },
                            ],
                            range,
                        });
                    }
                    _ => {}
                }
            }

            // General procedure application
            let callee = Box::new(desugar(head)?);
            let call_args = args
                .iter()
                .map(|a| desugar(a))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Expr::Call {
                callee,
                args: call_args,
                range,
            })
        }
    }
}

fn parse_let_bindings(datum: &Datum) -> Result<(Vec<String>, Vec<Expr>), CompileError> {
    let Some(pairs) = datum.as_list() else {
        return Err(CompileError {
            message: "let bindings must be a proper list".into(),
            range: Some(datum.range.clone()),
        });
    };
    let mut names = Vec::with_capacity(pairs.len());
    let mut inits = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let Some(kv) = pair.as_list() else {
            return Err(CompileError {
                message: "let binding must be (name expr)".into(),
                range: Some(pair.range.clone()),
            });
        };
        if kv.len() != 2 {
            return Err(CompileError {
                message: "let binding must have 2 elements (name expr)".into(),
                range: Some(pair.range.clone()),
            });
        }
        let Some(name) = kv[0].as_symbol() else {
            return Err(CompileError {
                message: "let binding name must be a symbol".into(),
                range: Some(kv[0].range.clone()),
            });
        };
        names.push(name.to_string());
        inits.push(desugar(kv[1])?);
    }
    Ok((names, inits))
}

// (captured environment, argument list) -> value
fn lambda_signature() -> FunctionSig {
    FunctionSig {
        arg_types: vec![ValueType::I64, ValueType::I64],
        ret_types: vec![ValueType::I64],
    }
}

struct ModuleCompiler {
    builder: ModuleBuilder,
    imports: HostImports,
    all_mappings: Vec<(FuncId, Pc, Range<usize>)>,
    apply_fid: FuncId,
    interned_strings: HashMap<String, execution_tape::module::ConstId>,
}

impl ModuleCompiler {
    fn new(name: &str) -> Self {
        let mut builder = ModuleBuilder::new();
        builder.set_module_name(name);
        let imports = declare_imports(&mut builder);
        // Reserve the dispatcher before lowering expressions. Unquotes can emit lambdas.
        let apply_fid = builder
            .declare_function(lambda_signature())
            .expect("apply signature");
        Self {
            builder,
            imports,
            all_mappings: Vec::new(),
            apply_fid,
            interned_strings: HashMap::new(),
        }
    }

    fn const_str(&mut self, s: &str) -> execution_tape::module::ConstId {
        if let Some(&cid) = self.interned_strings.get(s) {
            return cid;
        }
        let cid = self.builder.const_str(s);
        self.interned_strings.insert(s.to_string(), cid);
        cid
    }

    fn emit_intern(&mut self, asm: &mut Asm, name: &str) -> Reg {
        let cid = self.const_str(name);
        let r_s = asm.alloc_register(ValueType::Str);
        let r_sym = asm.alloc_register(ValueType::I64);
        asm.const_pool(r_s, cid);
        asm.host_call(
            Reg::EFFECT,
            self.imports.intern,
            Reg::EFFECT,
            &[r_s],
            &[r_sym],
        );
        r_sym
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

    fn emit_datum(
        &mut self,
        asm: &mut Asm,
        datum: &Datum,
        r_nil: Reg,
        r_false: Reg,
        r_true: Reg,
    ) -> Reg {
        match &datum.kind {
            DatumKind::Nil => r_nil,
            DatumKind::Bool(false) => r_false,
            DatumKind::Bool(true) => r_true,
            DatumKind::Char(ch) => {
                let raw = asm.alloc_register(ValueType::I64);
                let out = asm.alloc_register(ValueType::I64);
                asm.const_i64(raw, i64::from(u32::from(*ch)));
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.char_val,
                    Reg::EFFECT,
                    &[raw],
                    &[out],
                );
                out
            }
            DatumKind::Bytevector(bytes) => {
                let mut acc = r_nil;
                for &b in bytes.iter().rev() {
                    let rb = asm.alloc_register(ValueType::I64);
                    let r_int = asm.alloc_register(ValueType::I64);
                    asm.const_i64(rb, i64::from(b));
                    asm.host_call(Reg::EFFECT, self.imports.int, Reg::EFFECT, &[rb], &[r_int]);
                    let next = asm.alloc_register(ValueType::I64);
                    asm.host_call(
                        Reg::EFFECT,
                        self.imports.cons,
                        Reg::EFFECT,
                        &[r_int, acc],
                        &[next],
                    );
                    acc = next;
                }
                let out = asm.alloc_register(ValueType::I64);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.bytevec_from_list,
                    Reg::EFFECT,
                    &[acc],
                    &[out],
                );
                out
            }
            DatumKind::Int(n) => {
                let raw = asm.alloc_register(ValueType::I64);
                let out = asm.alloc_register(ValueType::I64);
                asm.const_i64(raw, *n);
                asm.host_call(Reg::EFFECT, self.imports.int, Reg::EFFECT, &[raw], &[out]);
                out
            }
            DatumKind::NumLit(raw_s) => {
                let cid = self.const_str(raw_s);
                let raw = asm.alloc_register(ValueType::Str);
                let out = asm.alloc_register(ValueType::I64);
                asm.const_pool(raw, cid);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.num_lit,
                    Reg::EFFECT,
                    &[raw],
                    &[out],
                );
                out
            }
            DatumKind::Float(f) => {
                let raw = asm.alloc_register(ValueType::F64);
                let out = asm.alloc_register(ValueType::I64);
                asm.const_f64(raw, *f);
                asm.host_call(Reg::EFFECT, self.imports.float, Reg::EFFECT, &[raw], &[out]);
                out
            }
            DatumKind::Str(s) => {
                let cid = self.const_str(s);
                let raw = asm.alloc_register(ValueType::Str);
                let out = asm.alloc_register(ValueType::I64);
                asm.const_pool(raw, cid);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.str_val,
                    Reg::EFFECT,
                    &[raw],
                    &[out],
                );
                out
            }
            DatumKind::Symbol(s) => self.emit_intern(asm, s),
            DatumKind::Cons(a, d) => {
                let ra = self.emit_datum(asm, a, r_nil, r_false, r_true);
                let rd = self.emit_datum(asm, d, r_nil, r_false, r_true);
                let out = asm.alloc_register(ValueType::I64);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.cons,
                    Reg::EFFECT,
                    &[ra, rd],
                    &[out],
                );
                out
            }
            DatumKind::Vector(elems) => {
                let mut acc = r_nil;
                for e in elems.iter().rev() {
                    let re = self.emit_datum(asm, e, r_nil, r_false, r_true);
                    let next = asm.alloc_register(ValueType::I64);
                    asm.host_call(
                        Reg::EFFECT,
                        self.imports.cons,
                        Reg::EFFECT,
                        &[re, acc],
                        &[next],
                    );
                    acc = next;
                }
                let out = asm.alloc_register(ValueType::I64);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.list_to_vec,
                    Reg::EFFECT,
                    &[acc],
                    &[out],
                );
                out
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_quasiquote(
        &mut self,
        asm: &mut Asm,
        ranges: &mut SpanMappings,
        datum: &Datum,
        qq_depth: usize,
        r_env: Reg,
        r_nil: Reg,
        r_false: Reg,
        r_true: Reg,
        r_void: Reg,
    ) -> Result<Reg, CompileError> {
        if let Some(items) = datum.as_list()
            && items.len() == 2
        {
            match items[0].as_symbol() {
                Some("unquote") => {
                    if qq_depth == 1 {
                        let e = desugar(items[1])?;
                        return self
                            .emit_expr(asm, ranges, &e, r_env, r_nil, r_false, r_true, r_void);
                    }
                    let tag = self.emit_datum(asm, items[0], r_nil, r_false, r_true);
                    let inner = self.emit_quasiquote(
                        asm,
                        ranges,
                        items[1],
                        qq_depth - 1,
                        r_env,
                        r_nil,
                        r_false,
                        r_true,
                        r_void,
                    )?;
                    let tail = asm.alloc_register(ValueType::I64);
                    asm.host_call(
                        Reg::EFFECT,
                        self.imports.cons,
                        Reg::EFFECT,
                        &[inner, r_nil],
                        &[tail],
                    );
                    let out = asm.alloc_register(ValueType::I64);
                    asm.host_call(
                        Reg::EFFECT,
                        self.imports.cons,
                        Reg::EFFECT,
                        &[tag, tail],
                        &[out],
                    );
                    return Ok(out);
                }
                Some("quasiquote") => {
                    let tag = self.emit_datum(asm, items[0], r_nil, r_false, r_true);
                    let inner = self.emit_quasiquote(
                        asm,
                        ranges,
                        items[1],
                        qq_depth + 1,
                        r_env,
                        r_nil,
                        r_false,
                        r_true,
                        r_void,
                    )?;
                    let tail = asm.alloc_register(ValueType::I64);
                    asm.host_call(
                        Reg::EFFECT,
                        self.imports.cons,
                        Reg::EFFECT,
                        &[inner, r_nil],
                        &[tail],
                    );
                    let out = asm.alloc_register(ValueType::I64);
                    asm.host_call(
                        Reg::EFFECT,
                        self.imports.cons,
                        Reg::EFFECT,
                        &[tag, tail],
                        &[out],
                    );
                    return Ok(out);
                }
                Some("unquote-splicing") if qq_depth > 1 => {
                    let tag = self.emit_datum(asm, items[0], r_nil, r_false, r_true);
                    let inner = self.emit_quasiquote(
                        asm,
                        ranges,
                        items[1],
                        qq_depth - 1,
                        r_env,
                        r_nil,
                        r_false,
                        r_true,
                        r_void,
                    )?;
                    let tail = asm.alloc_register(ValueType::I64);
                    asm.host_call(
                        Reg::EFFECT,
                        self.imports.cons,
                        Reg::EFFECT,
                        &[inner, r_nil],
                        &[tail],
                    );
                    let out = asm.alloc_register(ValueType::I64);
                    asm.host_call(
                        Reg::EFFECT,
                        self.imports.cons,
                        Reg::EFFECT,
                        &[tag, tail],
                        &[out],
                    );
                    return Ok(out);
                }
                _ => {}
            }
        }
        match &datum.kind {
            DatumKind::Cons(head, tail) => {
                if qq_depth == 1
                    && let Some(hitems) = head.as_list()
                    && hitems.len() == 2
                    && hitems[0].as_symbol() == Some("unquote-splicing")
                {
                    let e = desugar(hitems[1])?;
                    let r_splice =
                        self.emit_expr(asm, ranges, &e, r_env, r_nil, r_false, r_true, r_void)?;
                    let r_tail = self.emit_quasiquote(
                        asm, ranges, tail, qq_depth, r_env, r_nil, r_false, r_true, r_void,
                    )?;
                    let out = asm.alloc_register(ValueType::I64);
                    asm.host_call(
                        Reg::EFFECT,
                        self.imports.append2,
                        Reg::EFFECT,
                        &[r_splice, r_tail],
                        &[out],
                    );
                    return Ok(out);
                }
                let ra = self.emit_quasiquote(
                    asm, ranges, head, qq_depth, r_env, r_nil, r_false, r_true, r_void,
                )?;
                let rd = self.emit_quasiquote(
                    asm, ranges, tail, qq_depth, r_env, r_nil, r_false, r_true, r_void,
                )?;
                let out = asm.alloc_register(ValueType::I64);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.cons,
                    Reg::EFFECT,
                    &[ra, rd],
                    &[out],
                );
                Ok(out)
            }
            DatumKind::Vector(elems) => {
                let mut r_list = r_nil;
                for elem in elems.iter().rev() {
                    if qq_depth == 1
                        && let Some(eitems) = elem.as_list()
                        && eitems.len() == 2
                        && eitems[0].as_symbol() == Some("unquote-splicing")
                    {
                        let e = desugar(eitems[1])?;
                        let r_splice =
                            self.emit_expr(asm, ranges, &e, r_env, r_nil, r_false, r_true, r_void)?;
                        let next = asm.alloc_register(ValueType::I64);
                        asm.host_call(
                            Reg::EFFECT,
                            self.imports.append2,
                            Reg::EFFECT,
                            &[r_splice, r_list],
                            &[next],
                        );
                        r_list = next;
                    } else {
                        let re = self.emit_quasiquote(
                            asm, ranges, elem, qq_depth, r_env, r_nil, r_false, r_true, r_void,
                        )?;
                        let next = asm.alloc_register(ValueType::I64);
                        asm.host_call(
                            Reg::EFFECT,
                            self.imports.cons,
                            Reg::EFFECT,
                            &[re, r_list],
                            &[next],
                        );
                        r_list = next;
                    }
                }
                let out = asm.alloc_register(ValueType::I64);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.list_to_vec,
                    Reg::EFFECT,
                    &[r_list],
                    &[out],
                );
                Ok(out)
            }
            _ => Ok(self.emit_datum(asm, datum, r_nil, r_false, r_true)),
        }
    }

    /// Compile a lambda with the same result signature as `scheme_apply`.
    fn compile_lambda(
        &mut self,
        name: Option<&str>,
        params: &[String],
        rest_param: Option<&str>,
        body: &Expr,
        range: &Range<usize>,
    ) -> Result<FuncId, CompileError> {
        let mut asm = Asm::new();
        asm.set_register_types(vec![ValueType::Unit, ValueType::I64, ValueType::I64]);
        let r_cap_env = Reg(1);
        let r_args = Reg(2);
        let r_nil = asm.alloc_register(ValueType::I64);
        let r_false = asm.alloc_register(ValueType::I64);
        let r_true = asm.alloc_register(ValueType::I64);
        let r_void = asm.alloc_register(ValueType::I64);
        asm.const_i64(r_nil, VAL_NIL);
        asm.const_i64(r_false, VAL_FALSE);
        asm.const_i64(r_true, VAL_TRUE);
        asm.const_i64(r_void, VAL_VOID);

        let mut fn_ranges: SpanMappings = Vec::new();
        note_span(&mut fn_ranges, asm.pc(), range);

        let r_params = self.emit_symbol_list(&mut asm, params, r_nil);
        let r_rest = if let Some(rp) = rest_param {
            self.emit_intern(&mut asm, rp)
        } else {
            r_nil
        };
        let r_env = asm.alloc_register(ValueType::I64);
        asm.host_call(
            Reg::EFFECT,
            self.imports.env_bind_params,
            Reg::EFFECT,
            &[r_cap_env, r_params, r_rest, r_args],
            &[r_env],
        );

        self.emit_tail_expr(
            &mut asm,
            &mut fn_ranges,
            body,
            r_env,
            r_nil,
            r_false,
            r_true,
            r_void,
        )?;

        let fid = self
            .builder
            .push_function_checked(asm, lambda_signature())
            .expect("compiler emits valid function bytecode");
        let label = name
            .map(|n| format!("scm_{n}"))
            .unwrap_or_else(|| format!("scm_lambda_{}", fid.0));
        let _ = self.builder.set_function_name(fid, &label);
        for (pc, r) in fn_ranges {
            self.all_mappings.push((fid, pc, r));
        }
        Ok(fid)
    }

    /// End every path with a return or a tail call.
    #[allow(clippy::too_many_arguments)]
    fn emit_tail_expr(
        &mut self,
        asm: &mut Asm,
        ranges: &mut SpanMappings,
        expr: &Expr,
        r_env: Reg,
        r_nil: Reg,
        r_false: Reg,
        r_true: Reg,
        r_void: Reg,
    ) -> Result<(), CompileError> {
        match expr {
            Expr::If {
                test,
                then_br,
                else_br,
                range,
            } => {
                note_span(ranges, asm.pc(), range);
                let r_test =
                    self.emit_expr(asm, ranges, test, r_env, r_nil, r_false, r_true, r_void)?;
                let is_false = asm.alloc_register(ValueType::Bool);
                let then_lbl = asm.label();
                let else_lbl = asm.label();
                asm.i64_eq(is_false, r_test, r_false);
                asm.br(is_false, else_lbl, then_lbl);

                asm.place(then_lbl)
                    .expect("compiler label placement succeeds");
                self.emit_tail_expr(asm, ranges, then_br, r_env, r_nil, r_false, r_true, r_void)?;

                asm.place(else_lbl)
                    .expect("compiler label placement succeeds");
                self.emit_tail_expr(asm, ranges, else_br, r_env, r_nil, r_false, r_true, r_void)?;
                Ok(())
            }
            Expr::Begin(xs, _) if !xs.is_empty() => {
                for x in &xs[..xs.len() - 1] {
                    self.emit_expr(asm, ranges, x, r_env, r_nil, r_false, r_true, r_void)?;
                }
                self.emit_tail_expr(
                    asm,
                    ranges,
                    &xs[xs.len() - 1],
                    r_env,
                    r_nil,
                    r_false,
                    r_true,
                    r_void,
                )
            }
            Expr::And(xs, range) => {
                note_span(ranges, asm.pc(), range);
                let Some((last, init)) = xs.split_last() else {
                    asm.ret(Reg::EFFECT, &[r_true]);
                    return Ok(());
                };
                for x in init {
                    let v =
                        self.emit_expr(asm, ranges, x, r_env, r_nil, r_false, r_true, r_void)?;
                    let is_false = asm.alloc_register(ValueType::Bool);
                    let short_lbl = asm.label();
                    let next_lbl = asm.label();
                    asm.i64_eq(is_false, v, r_false);
                    asm.br(is_false, short_lbl, next_lbl);
                    asm.place(short_lbl)
                        .expect("compiler label placement succeeds");
                    asm.ret(Reg::EFFECT, &[r_false]);
                    asm.place(next_lbl)
                        .expect("compiler label placement succeeds");
                }
                self.emit_tail_expr(asm, ranges, last, r_env, r_nil, r_false, r_true, r_void)
            }
            Expr::Or(xs, range) => {
                note_span(ranges, asm.pc(), range);
                let Some((last, init)) = xs.split_last() else {
                    asm.ret(Reg::EFFECT, &[r_false]);
                    return Ok(());
                };
                for x in init {
                    let v =
                        self.emit_expr(asm, ranges, x, r_env, r_nil, r_false, r_true, r_void)?;
                    let is_false = asm.alloc_register(ValueType::Bool);
                    let next_lbl = asm.label();
                    let hit_lbl = asm.label();
                    asm.i64_eq(is_false, v, r_false);
                    asm.br(is_false, next_lbl, hit_lbl);
                    asm.place(hit_lbl)
                        .expect("compiler label placement succeeds");
                    asm.ret(Reg::EFFECT, &[v]);
                    asm.place(next_lbl)
                        .expect("compiler label placement succeeds");
                }
                self.emit_tail_expr(asm, ranges, last, r_env, r_nil, r_false, r_true, r_void)
            }
            Expr::Call {
                callee,
                args,
                range,
            } => {
                note_span(ranges, asm.pc(), range);
                let r_fn =
                    self.emit_expr(asm, ranges, callee, r_env, r_nil, r_false, r_true, r_void)?;
                let r_args =
                    self.emit_arg_list(asm, ranges, args, r_env, r_nil, r_false, r_true, r_void)?;
                asm.tail_call(self.apply_fid, Reg::EFFECT, &[r_fn, r_args]);
                Ok(())
            }
            _ => {
                let val =
                    self.emit_expr(asm, ranges, expr, r_env, r_nil, r_false, r_true, r_void)?;
                asm.ret(Reg::EFFECT, &[val]);
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_arg_list(
        &mut self,
        asm: &mut Asm,
        ranges: &mut SpanMappings,
        args: &[Expr],
        r_env: Reg,
        r_nil: Reg,
        r_false: Reg,
        r_true: Reg,
        r_void: Reg,
    ) -> Result<Reg, CompileError> {
        let mut evaluated = Vec::with_capacity(args.len());
        for a in args {
            evaluated.push(self.emit_expr(asm, ranges, a, r_env, r_nil, r_false, r_true, r_void)?);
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

    #[allow(clippy::too_many_arguments)]
    fn emit_expr(
        &mut self,
        asm: &mut Asm,
        ranges: &mut SpanMappings,
        expr: &Expr,
        r_env: Reg,
        r_nil: Reg,
        r_false: Reg,
        r_true: Reg,
        r_void: Reg,
    ) -> Result<Reg, CompileError> {
        match expr {
            Expr::Const(d, range) | Expr::Quote(d, range) => {
                note_span(ranges, asm.pc(), range);
                Ok(self.emit_datum(asm, d, r_nil, r_false, r_true))
            }
            Expr::Quasiquote(d, range) => {
                note_span(ranges, asm.pc(), range);
                self.emit_quasiquote(asm, ranges, d, 1, r_env, r_nil, r_false, r_true, r_void)
            }
            Expr::Var(name, range) => {
                note_span(ranges, asm.pc(), range);
                let sym = self.emit_intern(asm, name);
                let out = asm.alloc_register(ValueType::I64);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.env_lookup,
                    Reg::EFFECT,
                    &[r_env, sym],
                    &[out],
                );
                Ok(out)
            }
            Expr::If {
                test,
                then_br,
                else_br,
                range,
            } => {
                note_span(ranges, asm.pc(), range);
                let r_res = asm.alloc_register(ValueType::I64);
                asm.mov(r_res, r_false);
                let r_test =
                    self.emit_expr(asm, ranges, test, r_env, r_nil, r_false, r_true, r_void)?;
                let is_false = asm.alloc_register(ValueType::Bool);
                let then_lbl = asm.label();
                let else_lbl = asm.label();
                let done_lbl = asm.label();
                asm.i64_eq(is_false, r_test, r_false);
                asm.br(is_false, else_lbl, then_lbl);

                asm.place(then_lbl)
                    .expect("compiler label placement succeeds");
                let v_then =
                    self.emit_expr(asm, ranges, then_br, r_env, r_nil, r_false, r_true, r_void)?;
                asm.mov(r_res, v_then);
                asm.jmp(done_lbl);

                asm.place(else_lbl)
                    .expect("compiler label placement succeeds");
                let v_else =
                    self.emit_expr(asm, ranges, else_br, r_env, r_nil, r_false, r_true, r_void)?;
                asm.mov(r_res, v_else);
                asm.jmp(done_lbl);

                asm.place(done_lbl)
                    .expect("compiler label placement succeeds");
                Ok(r_res)
            }
            Expr::Begin(xs, range) => {
                note_span(ranges, asm.pc(), range);
                if xs.is_empty() {
                    return Ok(r_void);
                }
                let mut last = r_void;
                for x in xs {
                    last = self.emit_expr(asm, ranges, x, r_env, r_nil, r_false, r_true, r_void)?;
                }
                Ok(last)
            }
            Expr::And(xs, range) => {
                note_span(ranges, asm.pc(), range);
                let r_res = asm.alloc_register(ValueType::I64);
                asm.mov(r_res, r_true);
                let done_lbl = asm.label();
                for x in xs {
                    let v =
                        self.emit_expr(asm, ranges, x, r_env, r_nil, r_false, r_true, r_void)?;
                    asm.mov(r_res, v);
                    let is_false = asm.alloc_register(ValueType::Bool);
                    let next_lbl = asm.label();
                    asm.i64_eq(is_false, v, r_false);
                    asm.br(is_false, done_lbl, next_lbl);
                    asm.place(next_lbl)
                        .expect("compiler label placement succeeds");
                }
                asm.jmp(done_lbl);
                asm.place(done_lbl)
                    .expect("compiler label placement succeeds");
                Ok(r_res)
            }
            Expr::Or(xs, range) => {
                note_span(ranges, asm.pc(), range);
                let r_res = asm.alloc_register(ValueType::I64);
                asm.mov(r_res, r_false);
                let done_lbl = asm.label();
                for x in xs {
                    let v =
                        self.emit_expr(asm, ranges, x, r_env, r_nil, r_false, r_true, r_void)?;
                    asm.mov(r_res, v);
                    let is_false = asm.alloc_register(ValueType::Bool);
                    let next_lbl = asm.label();
                    asm.i64_eq(is_false, v, r_false);
                    asm.br(is_false, next_lbl, done_lbl);
                    asm.place(next_lbl)
                        .expect("compiler label placement succeeds");
                }
                asm.jmp(done_lbl);
                asm.place(done_lbl)
                    .expect("compiler label placement succeeds");
                Ok(r_res)
            }
            Expr::Define { name, val, range } => {
                note_span(ranges, asm.pc(), range);
                let sym = self.emit_intern(asm, name);
                let v = self.emit_expr(asm, ranges, val, r_env, r_nil, r_false, r_true, r_void)?;
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.env_define,
                    Reg::EFFECT,
                    &[r_env, sym, v],
                    &[],
                );
                Ok(r_void)
            }
            Expr::Set { name, val, range } => {
                note_span(ranges, asm.pc(), range);
                let sym = self.emit_intern(asm, name);
                let v = self.emit_expr(asm, ranges, val, r_env, r_nil, r_false, r_true, r_void)?;
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.env_set,
                    Reg::EFFECT,
                    &[r_env, sym, v],
                    &[],
                );
                Ok(r_void)
            }
            Expr::Lambda {
                name,
                params,
                rest_param,
                body,
                range,
            } => {
                note_span(ranges, asm.pc(), range);
                let fid = self.compile_lambda(
                    name.as_deref(),
                    params,
                    rest_param.as_deref(),
                    body,
                    range,
                )?;
                let r_fid = asm.alloc_register(ValueType::Func);
                let r_clos = asm.alloc_register(ValueType::I64);
                asm.const_func(r_fid, fid);
                asm.host_call(
                    Reg::EFFECT,
                    self.imports.make_closure,
                    Reg::EFFECT,
                    &[r_fid, r_env],
                    &[r_clos],
                );
                Ok(r_clos)
            }
            Expr::Call {
                callee,
                args,
                range,
            } => {
                note_span(ranges, asm.pc(), range);
                let r_fn =
                    self.emit_expr(asm, ranges, callee, r_env, r_nil, r_false, r_true, r_void)?;
                let r_args =
                    self.emit_arg_list(asm, ranges, args, r_env, r_nil, r_false, r_true, r_void)?;
                let r_out = asm.alloc_register(ValueType::I64);
                asm.call(
                    Reg::EFFECT,
                    self.apply_fid,
                    Reg::EFFECT,
                    &[r_fn, r_args],
                    &[r_out],
                );
                Ok(r_out)
            }
        }
    }

    /// Dispatch a procedure and its arguments. Built-in `apply` unpacks once and redispatches.
    fn emit_apply(&mut self) {
        let mut asm = self
            .builder
            .function_asm(self.apply_fid)
            .expect("declared apply");
        let (r_fn, r_args) = (Reg(1), Reg(2));
        let prim_lbl = asm.label_named("dispatch_prim");
        let apply_builtin_lbl = asm.label_named("dispatch_apply_builtin");
        let closure_lbl = asm.label_named("dispatch_closure");
        let r_kind = asm.alloc_register(ValueType::I64);
        let r_extra = asm.alloc_register(ValueType::I64);
        asm.host_call(
            Reg::EFFECT,
            self.imports.call_dispatch,
            Reg::EFFECT,
            &[r_fn],
            &[r_kind, r_extra],
        );

        // Check if primitive (`r_kind == DISPATCH_PRIMITIVE`)
        let c_prim = asm.alloc_register(ValueType::I64);
        let is_prim = asm.alloc_register(ValueType::Bool);
        let check_apply_lbl = asm.label();
        asm.const_i64(c_prim, DISPATCH_PRIMITIVE);
        asm.i64_eq(is_prim, r_kind, c_prim);
        asm.br(is_prim, prim_lbl, check_apply_lbl);

        asm.place(prim_lbl)
            .expect("compiler label placement succeeds");
        let r_prim_res = asm.alloc_register(ValueType::I64);
        asm.host_call(
            Reg::EFFECT,
            self.imports.prim_apply,
            Reg::EFFECT,
            &[r_extra, r_args],
            &[r_prim_res],
        );
        asm.ret(Reg::EFFECT, &[r_prim_res]);

        // Check if built-in `(apply proc arg1 ... list)` (`r_kind == DISPATCH_APPLY_BUILTIN`)
        asm.place(check_apply_lbl)
            .expect("compiler label placement succeeds");
        let c_app = asm.alloc_register(ValueType::I64);
        let is_app = asm.alloc_register(ValueType::Bool);
        asm.const_i64(c_app, DISPATCH_APPLY_BUILTIN);
        asm.i64_eq(is_app, r_kind, c_app);
        asm.br(is_app, apply_builtin_lbl, closure_lbl);

        asm.place(apply_builtin_lbl)
            .expect("compiler label placement succeeds");
        let r_app_fn = asm.alloc_register(ValueType::I64);
        let r_app_args = asm.alloc_register(ValueType::I64);
        asm.host_call(
            Reg::EFFECT,
            self.imports.unpack_apply,
            Reg::EFFECT,
            &[r_args],
            &[r_app_fn, r_app_args],
        );
        asm.tail_call(self.apply_fid, Reg::EFFECT, &[r_app_fn, r_app_args]);

        // Resolve the stored code only for a closure. Its host environment stays an I64.
        asm.place(closure_lbl).expect("closure dispatch");
        let target = asm.alloc_register(ValueType::Func);
        asm.host_call(
            Reg::EFFECT,
            self.imports.closure_target,
            Reg::EFFECT,
            &[r_fn],
            &[target],
        );
        let sig = self
            .builder
            .call_sig(lambda_signature())
            .expect("lambda signature");
        asm.tail_call_indirect(sig, target, Reg::EFFECT, &[r_extra, r_args]);

        self.builder
            .define_function(self.apply_fid, asm)
            .expect("valid apply body");
        self.builder
            .set_function_name(self.apply_fid, "scheme_apply")
            .expect("declared apply");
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
        float: builder.host_sig_for(
            SYM_FLOAT,
            HostSig {
                args: vec![ValueType::F64],
                rets: vec![ValueType::I64],
            },
        ),
        str_val: builder.host_sig_for(
            SYM_STR,
            HostSig {
                args: vec![ValueType::Str],
                rets: vec![ValueType::I64],
            },
        ),
        char_val: builder.host_sig_for(
            SYM_CHAR,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        num_lit: builder.host_sig_for(
            SYM_NUM_LIT,
            HostSig {
                args: vec![ValueType::Str],
                rets: vec![ValueType::I64],
            },
        ),
        bytevec_from_list: builder.host_sig_for(
            SYM_BYTEVEC_FROM_LIST,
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
        append2: builder.host_sig_for(
            SYM_APPEND2,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        list_to_vec: builder.host_sig_for(
            SYM_LIST_TO_VEC,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        env_new: builder.host_sig_for(
            SYM_ENV_NEW,
            HostSig {
                args: vec![],
                rets: vec![ValueType::I64],
            },
        ),
        env_define: builder.host_sig_for(
            SYM_ENV_DEFINE,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64, ValueType::I64],
                rets: vec![],
            },
        ),
        env_set: builder.host_sig_for(
            SYM_ENV_SET,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64, ValueType::I64],
                rets: vec![],
            },
        ),
        env_lookup: builder.host_sig_for(
            SYM_ENV_LOOKUP,
            HostSig {
                args: vec![ValueType::I64, ValueType::I64],
                rets: vec![ValueType::I64],
            },
        ),
        env_bind_params: builder.host_sig_for(
            SYM_ENV_BIND_PARAMS,
            HostSig {
                args: vec![
                    ValueType::I64,
                    ValueType::I64,
                    ValueType::I64,
                    ValueType::I64,
                ],
                rets: vec![ValueType::I64],
            },
        ),
        make_closure: builder.host_import(MAKE_CLOSURE),
        closure_target: builder.host_import(CLOSURE_TARGET),
        call_dispatch: builder.host_sig_for(
            SYM_CALL_DISPATCH,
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
        unpack_apply: builder.host_sig_for(
            SYM_UNPACK_APPLY,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![ValueType::I64, ValueType::I64],
            },
        ),
    }
}

/// Minimal R7RS-small standard library procedures written in Scheme itself and
/// bound into the root environment of every compiled `tiny_scheme` program.
const R7RS_STDLIB: &str = r#"
(define (make-promise obj)
  (if (promise? obj) obj (__make-promise-box #t obj)))

(define (force p)
  (if (not (promise? p))
      p
      (if (__promise-done? p)
          (__promise-val p)
          (let ((result ((__promise-val p))))
            (if (__promise-done? p)
                (__promise-val p)
                (if (promise? result)
                    (begin
                      (__promise-set! p (__promise-done? result) (__promise-val result))
                      (force p))
                    (begin
                      (__promise-set! p #t result)
                      result)))))))

(define (call-with-values producer consumer)
  (apply consumer (__unpack-values (producer))))

(define (make-parameter init . conv)
  (let ((convert (if (null? conv) (lambda (x) x) (car conv))))
    (let ((val (convert init)))
      (lambda args
        (if (null? args)
            val
            (begin
              (set! val (convert (car args)))
              val))))))

(define (member obj list . cmp)
  (if (null? cmp)
      (__member2 obj list)
      (let ((eq (car cmp)))
        (let loop ((cur list))
          (cond ((null? cur) #f)
                ((eq obj (car cur)) cur)
                (else (loop (cdr cur))))))))

(define (assoc obj alist . cmp)
  (if (null? cmp)
      (__assoc2 obj alist)
      (let ((eq (car cmp)))
        (let loop ((cur alist))
          (cond ((null? cur) #f)
                ((eq obj (car (car cur))) (car cur))
                (else (loop (cdr cur))))))))

(define (__any-null? ls)
  (if (null? ls) #f (if (null? (car ls)) #t (__any-null? (cdr ls)))))

(define (map proc . lists)
  (if (__any-null? lists)
      '()
      (cons (apply proc (let loop ((ls lists))
                          (if (null? ls) '() (cons (car (car ls)) (loop (cdr ls))))))
            (apply map proc (let loop ((ls lists))
                              (if (null? ls) '() (cons (cdr (car ls)) (loop (cdr ls)))))))))

(define (for-each proc . lists)
  (if (__any-null? lists)
      #t
      (begin
        (apply proc (let loop ((ls lists))
                      (if (null? ls) '() (cons (car (car ls)) (loop (cdr ls))))))
        (apply for-each proc (let loop ((ls lists))
                               (if (null? ls) '() (cons (cdr (car ls)) (loop (cdr ls)))))))))

(define (string-map proc . strs)
  (list->string (apply map proc (map string->list strs))))

(define (vector-map proc . vecs)
  (list->vector (apply map proc (map vector->list vecs))))

(define (string-for-each proc . strs)
  (apply for-each proc (map string->list strs)))

(define (vector-for-each proc . vecs)
  (apply for-each proc (map vector->list vecs)))

(define __exn-handlers '())

(define (with-exception-handler handler thunk)
  (set! __exn-handlers (cons handler __exn-handlers))
  (let ((res (thunk)))
    (set! __exn-handlers (cdr __exn-handlers))
    res))

(define (raise-continuable obj)
  (if (null? __exn-handlers)
      (__raise-raw obj)
      (let ((h (car __exn-handlers))
            (saved __exn-handlers))
        (set! __exn-handlers (cdr saved))
        (let ((res (h obj)))
          (set! __exn-handlers saved)
          res))))

(define (raise obj)
  (if (null? __exn-handlers)
      (__raise-raw obj)
      (let ((h (car __exn-handlers))
            (saved __exn-handlers))
        (set! __exn-handlers (cdr saved))
        (let ((hr (h obj)))
          (set! __exn-handlers saved)
          (if (__raised? hr) hr (__raise-raw obj))))))

(define __callcc-marker (cons 'callcc '()))

(define (call-with-current-continuation proc)
  (let ((tag (cons __callcc-marker '())))
    (__exn-enter)
    (let ((res (proc (lambda vals
                       (__raise-raw
                         (cons tag
                           (if (null? vals) #f
                               (if (null? (cdr vals)) (car vals)
                                   (apply values vals)))))))))
      (__exn-leave)
      (if (__raised? res)
          (let ((exn (__take-raised)))
            (if (and (pair? exn) (eq? (car exn) tag))
                (cdr exn)
                (__raise-raw exn)))
          res))))

(define (__guard-run body-thunk handler-fn)
  (let ((saved-handlers __exn-handlers))
    (set! __exn-handlers '())
    (__exn-enter)
    (let ((res (body-thunk)))
      (__exn-leave)
      (if (__raised? res)
          (let ((exn (__take-raised)))
            (set! __exn-handlers saved-handlers)
            (if (and (pair? exn) (pair? (car exn)) (eq? (caar exn) __callcc-marker))
                (__raise-raw exn)
                (handler-fn exn)))
          (begin
            (set! __exn-handlers saved-handlers)
            res)))))

(define call/cc call-with-current-continuation)

(define (floor-quotient a b) (call-with-values (lambda () (floor/ a b)) (lambda (q r) q)))
(define (floor-remainder a b) (call-with-values (lambda () (floor/ a b)) (lambda (q r) r)))
(define (truncate-quotient a b) (call-with-values (lambda () (truncate/ a b)) (lambda (q r) q)))
(define (truncate-remainder a b) (call-with-values (lambda () (truncate/ a b)) (lambda (q r) r)))

(define (__eval-expr expr env)
  (cond
    ((symbol? expr)
     (let ((slot (assq expr env)))
       (if slot (cdr slot) (__eval-compiled expr))))
    ((not (pair? expr)) expr)
    ((eq? (car expr) 'quote) (cadr expr))
    ((eq? (car expr) 'if)
     (if (__eval-expr (cadr expr) env)
         (__eval-expr (caddr expr) env)
         (if (null? (cdddr expr)) #f (__eval-expr (cadddr expr) env))))
    ((eq? (car expr) 'lambda)
     (let ((params (cadr expr))
           (body (cddr expr)))
       (lambda args
         (let ((new-env (let loop ((ps params) (as args) (e env))
                          (cond ((null? ps) e)
                                ((symbol? ps) (cons (cons ps as) e))
                                (else (loop (cdr ps) (cdr as) (cons (cons (car ps) (car as)) e)))))))
           (let bloop ((bs body))
             (if (null? (cdr bs))
                 (__eval-expr (car bs) new-env)
                 (begin (__eval-expr (car bs) new-env) (bloop (cdr bs)))))))))
    (else
     (if (null? env)
         (__eval-compiled expr)
         (let ((fn (__eval-expr (car expr) env))
               (args (map (lambda (a) (__eval-expr a env)) (cdr expr))))
           (apply fn args))))))

(define (eval expr . env)
  (__eval-expr expr '()))
"#;

/// Compile top-level Scheme datums into verified `execution_tape` bytecode.
/// Returns `(CompiledScheme, main_func_id)`.
pub fn compile_program(
    name: impl Into<String>,
    source: impl Into<String>,
    datums: &[Datum],
) -> Result<(CompiledScheme, FuncId), CompileError> {
    let name = name.into();
    let source = source.into();

    let stdlib_datums = crate::parser::parse_program(R7RS_STDLIB).expect("valid R7RS stdlib");
    let stdlib_exprs = stdlib_datums
        .iter()
        .map(desugar)
        .collect::<Result<Vec<_>, _>>()
        .expect("valid R7RS stdlib desugar");
    let expanded = crate::macros::expand_program(datums)?;
    let exprs = expanded
        .iter()
        .map(desugar)
        .collect::<Result<Vec<_>, _>>()?;
    let mut mc = ModuleCompiler::new(&name);
    mc.emit_apply();

    let mut main_asm = Asm::new();
    main_asm.set_register_types(vec![ValueType::Unit]);
    let r_nil = main_asm.alloc_register(ValueType::I64);
    let r_false = main_asm.alloc_register(ValueType::I64);
    let r_true = main_asm.alloc_register(ValueType::I64);
    let r_void = main_asm.alloc_register(ValueType::I64);
    main_asm.const_i64(r_nil, VAL_NIL);
    main_asm.const_i64(r_false, VAL_FALSE);
    main_asm.const_i64(r_true, VAL_TRUE);
    main_asm.const_i64(r_void, VAL_VOID);

    let r_top_env = main_asm.alloc_register(ValueType::I64);
    main_asm.host_call(
        Reg::EFFECT,
        mc.imports.env_new,
        Reg::EFFECT,
        &[],
        &[r_top_env],
    );

    let mut stdlib_ranges: SpanMappings = Vec::new();
    let mut main_ranges: SpanMappings = Vec::new();
    let mut last = r_void;
    for expr in &stdlib_exprs {
        let _ = mc.emit_expr(
            &mut main_asm,
            &mut stdlib_ranges,
            expr,
            r_top_env,
            r_nil,
            r_false,
            r_true,
            r_void,
        )?;
    }
    // Only user expressions have offsets into this source document.
    mc.all_mappings.clear();
    for expr in &exprs {
        last = mc.emit_expr(
            &mut main_asm,
            &mut main_ranges,
            expr,
            r_top_env,
            r_nil,
            r_false,
            r_true,
            r_void,
        )?;
    }
    main_asm.ret(Reg::EFFECT, &[last]);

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
        CompiledScheme {
            program,
            verified,
            source_map,
        },
        main_fid,
    ))
}
