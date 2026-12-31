//! Host heap, symbol table, environment frames, and LISP 1.5 primitive ABI for
//! executing compiled `tiny_lisp` tapes on `execution_tape::vm::Vm`.

use crate::compiler::{
    CompiledLisp, PRIM_ADD1, PRIM_APPEND, PRIM_ATOM, PRIM_CAAR, PRIM_CADAR, PRIM_CADDAR,
    PRIM_CADDR, PRIM_CADR, PRIM_CAR, PRIM_CDAR, PRIM_CDDR, PRIM_CDR, PRIM_CONS, PRIM_DIFFERENCE,
    PRIM_EQ, PRIM_EQUAL, PRIM_GREATERP, PRIM_LENGTH, PRIM_LESSP, PRIM_LIST, PRIM_MEMBER, PRIM_NOT,
    PRIM_NULL, PRIM_NUMBERP, PRIM_PLUS, PRIM_PRINT, PRIM_QUOTIENT, PRIM_REMAINDER, PRIM_REVERSE,
    PRIM_SUB1, PRIM_TERPRI, PRIM_TIMES, PRIM_ZEROP, SYM_ATOM, SYM_CAR, SYM_CDR, SYM_CLOSURE_PARTS,
    SYM_CONS, SYM_ENV_EXTEND, SYM_ENV_LOOKUP, SYM_EQ, SYM_EQUAL, SYM_GLOBAL_DEF, SYM_INT,
    SYM_INTERN, SYM_MAKE_CLOSURE, SYM_NUMBERP, SYM_PRIM_APPLY, SYM_PRINT, SYM_TERPRI, VAL_NIL,
    VAL_T,
};
use execution_tape::host::{HostContext, HostError, HostSig, ValueRef};
use execution_tape::host_binding::HostFunctions;
use execution_tape::module::ValueType;
use execution_tape::trace::TraceMask;
use execution_tape::value::{FuncId, FuncRef, Value};
use execution_tape::vm::{Limits, TrapInfo, Vm};
use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LispVal {
    Nil,
    T,
    Symbol(String),
    Int(i64),
    Cons(i64, i64),
    Closure {
        func_id: i64,
        env: i64,
    },
    /// First-class primitive handle so primitives can also be passed around or referenced by name!
    Primitive(i64),
}

/// Host heap & global environment owned during a LISP 1.5 run.
pub struct LispHostState<W> {
    pub writer: W,
    /// Arena of all allocated Lisp values (`0 = Nil`, `1 = T`).
    heap: Vec<LispVal>,
    /// Interned symbol name -> handle.
    symbols: HashMap<String, i64>,
    /// Global bindings (`DEFUN`, `DEFINE`, `SETQ`, and built-in primitives).
    globals: HashMap<i64, i64>,
}

impl<W> LispHostState<W> {
    pub fn new(writer: W) -> Self {
        let mut s = Self {
            writer,
            heap: vec![LispVal::Nil, LispVal::T],
            symbols: HashMap::new(),
            globals: HashMap::new(),
        };
        s.symbols.insert("NIL".into(), VAL_NIL);
        s.symbols.insert("T".into(), VAL_T);
        s
    }

    pub fn intern(&mut self, name: &str) -> i64 {
        if let Some(&h) = self.symbols.get(name) {
            return h;
        }
        let h = self.alloc(LispVal::Symbol(name.to_string()));
        self.symbols.insert(name.to_string(), h);
        h
    }

    pub fn alloc(&mut self, val: LispVal) -> i64 {
        let id = self.heap.len() as i64;
        self.heap.push(val);
        id
    }

    pub fn get(&self, handle: i64) -> Result<&LispVal, HostError> {
        if handle < 0 {
            unreachable!("arena handles are non-negative");
        }
        self.heap.get(handle as usize).ok_or(HostError::Failed)
    }

    pub fn format_val(&self, handle: i64) -> String {
        match self.heap.get(handle as usize) {
            None => unreachable!("valid arena handle"),
            Some(LispVal::Nil) => "NIL".into(),
            Some(LispVal::T) => "T".into(),
            Some(LispVal::Symbol(s)) => s.clone(),
            Some(LispVal::Int(n)) => n.to_string(),
            Some(LispVal::Closure { func_id, .. }) => format!("#<LAMBDA:{func_id}>"),
            Some(LispVal::Primitive(pid)) => format!("#<PRIM:{pid}>"),
            Some(LispVal::Cons(car, cdr)) => {
                let mut out = format!("({}", self.format_val(*car));
                let mut cur = *cdr;
                loop {
                    match self.heap.get(cur as usize) {
                        Some(LispVal::Nil) => {
                            out.push(')');
                            return out;
                        }
                        Some(LispVal::Cons(a, d)) => {
                            out.push(' ');
                            out.push_str(&self.format_val(*a));
                            cur = *d;
                        }
                        _ => {
                            out.push_str(" . ");
                            out.push_str(&self.format_val(cur));
                            out.push(')');
                            return out;
                        }
                    }
                }
            }
        }
    }

    fn val_equal(&self, a: i64, b: i64) -> bool {
        if a == b {
            return true;
        }
        match (self.heap.get(a as usize), self.heap.get(b as usize)) {
            (Some(LispVal::Int(x)), Some(LispVal::Int(y))) => x == y,
            (Some(LispVal::Cons(a1, d1)), Some(LispVal::Cons(a2, d2))) => {
                self.val_equal(*a1, *a2) && self.val_equal(*d1, *d2)
            }
            _ => false,
        }
    }

    fn unpack_list(&self, mut list: i64) -> Result<Vec<i64>, HostError> {
        let mut out = Vec::new();
        loop {
            match self.get(list)? {
                LispVal::Nil => return Ok(out),
                LispVal::Cons(a, d) => {
                    out.push(*a);
                    list = *d;
                }
                _ => return Err(HostError::Failed),
            }
        }
    }

    fn as_int(&self, handle: i64) -> Result<i64, HostError> {
        match self.get(handle)? {
            LispVal::Int(n) => Ok(*n),
            _ => Err(HostError::Failed),
        }
    }

    fn car_of(&self, h: i64) -> Result<i64, HostError> {
        match self.get(h)? {
            LispVal::Cons(a, _) => Ok(*a),
            // In LISP 1.5, `(CAR NIL)` is NIL
            LispVal::Nil => Ok(VAL_NIL),
            _ => Err(HostError::Failed),
        }
    }

    fn cdr_of(&self, h: i64) -> Result<i64, HostError> {
        match self.get(h)? {
            LispVal::Cons(_, d) => Ok(*d),
            LispVal::Nil => Ok(VAL_NIL),
            _ => Err(HostError::Failed),
        }
    }
}

fn h_intern<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Str(name)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(s.intern(name));
    Ok(0)
}

fn h_int<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(n)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(s.alloc(LispVal::Int(*n)));
    Ok(0)
}

fn h_cons<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(a), ValueRef::I64(d)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(s.alloc(LispVal::Cons(*a, *d)));
    Ok(0)
}

fn h_car<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(h)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(s.car_of(*h)?);
    Ok(0)
}

fn h_cdr<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(h)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(s.cdr_of(*h)?);
    Ok(0)
}

fn h_atom<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(h)] = args else {
        unreachable!("verified HostSig");
    };
    let is_atom = !matches!(s.get(*h)?, LispVal::Cons(_, _));
    rets[0] = Value::I64(if is_atom { VAL_T } else { VAL_NIL });
    Ok(0)
}

fn h_eq<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(a), ValueRef::I64(b)] = args else {
        unreachable!("verified HostSig");
    };
    let same = if a == b {
        true
    } else {
        matches!(
            (s.get(*a)?, s.get(*b)?),
            (LispVal::Int(x), LispVal::Int(y)) if x == y
        )
    };
    rets[0] = Value::I64(if same { VAL_T } else { VAL_NIL });
    Ok(0)
}

fn h_equal<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(a), ValueRef::I64(b)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(if s.val_equal(*a, *b) { VAL_T } else { VAL_NIL });
    Ok(0)
}

fn h_numberp<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(h)] = args else {
        unreachable!("verified HostSig");
    };
    let is_num = matches!(s.get(*h)?, LispVal::Int(_));
    rets[0] = Value::I64(if is_num { VAL_T } else { VAL_NIL });
    Ok(0)
}

/// Look up `sym` in lexical association list `env` (`((sym . val) ...)`),
/// falling back to `globals`.
fn h_env_lookup<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(env), ValueRef::I64(sym)] = args else {
        unreachable!("verified HostSig");
    };
    let mut cur = *env;
    loop {
        match s.get(cur)? {
            LispVal::Nil => break,
            LispVal::Cons(pair, rest) => {
                if let LispVal::Cons(k, v) = s.get(*pair)?
                    && *k == *sym
                {
                    rets[0] = Value::I64(*v);
                    return Ok(0);
                }
                cur = *rest;
            }
            _ => unreachable!("compiler only constructs valid env alists"),
        }
    }
    if let Some(&v) = s.globals.get(sym) {
        rets[0] = Value::I64(v);
        return Ok(0);
    }
    if let LispVal::Symbol(name) = s.get(*sym)?
        && let Some(pid) = crate::compiler::builtin_prim_id(name)
    {
        let h = s.alloc(LispVal::Primitive(pid));
        s.globals.insert(*sym, h);
        rets[0] = Value::I64(h);
        return Ok(0);
    }
    Err(HostError::Failed)
}

/// Extend association list `env` with parallel lists `params` and `arg_vals`.
fn h_env_extend<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [
        ValueRef::I64(env),
        ValueRef::I64(params_list),
        ValueRef::I64(args_list),
    ] = args
    else {
        unreachable!("verified HostSig");
    };
    let params = s.unpack_list(*params_list)?;
    let vals = s.unpack_list(*args_list)?;
    if params.len() != vals.len() {
        return Err(HostError::Failed);
    }
    let mut acc = *env;
    for (k, v) in params.into_iter().zip(vals) {
        let binding = s.alloc(LispVal::Cons(k, v));
        acc = s.alloc(LispVal::Cons(binding, acc));
    }
    rets[0] = Value::I64(acc);
    Ok(0)
}

fn h_global_def<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(sym), ValueRef::I64(val)] = args else {
        unreachable!("verified HostSig");
    };
    s.globals.insert(*sym, *val);
    Ok(0)
}

/// Allocate a closure `(func_id, env)`. If `self_sym != NIL` (for `LABEL` / `DEFUN`),
/// tie the recursive knot so `self_sym` maps to this closure inside its own captured env!
fn h_make_closure<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [
        ValueRef::I64(func_id),
        ValueRef::I64(env),
        ValueRef::I64(self_sym),
    ] = args
    else {
        unreachable!("verified HostSig");
    };
    let clos_id = s.alloc(LispVal::Closure {
        func_id: *func_id,
        env: *env,
    });
    if *self_sym != VAL_NIL {
        let binding = s.alloc(LispVal::Cons(*self_sym, clos_id));
        let rec_env = s.alloc(LispVal::Cons(binding, *env));
        s.heap[clos_id as usize] = LispVal::Closure {
            func_id: *func_id,
            env: rec_env,
        };
    }
    rets[0] = Value::I64(clos_id);
    Ok(0)
}

fn h_closure_parts<W>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(fn_val)] = args else {
        unreachable!("verified HostSig");
    };
    match *s.get(*fn_val)? {
        LispVal::Closure { func_id, env } => {
            rets[0] = Value::I64(func_id);
            rets[1] = Value::I64(env);
            Ok(0)
        }
        LispVal::Primitive(pid) => {
            rets[0] = Value::I64(-1);
            rets[1] = Value::I64(pid);
            Ok(0)
        }
        _ => Err(HostError::Failed),
    }
}

fn h_prim_apply<W: Write>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(pid), ValueRef::I64(arg_list)] = args else {
        unreachable!("verified HostSig");
    };
    let argv = s.unpack_list(*arg_list)?;
    let out = match *pid {
        PRIM_CAR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            s.car_of(*a)?
        }
        PRIM_CDR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            s.cdr_of(*a)?
        }
        PRIM_CAAR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t = s.car_of(*a)?;
            s.car_of(t)?
        }
        PRIM_CADR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t = s.cdr_of(*a)?;
            s.car_of(t)?
        }
        PRIM_CDAR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t = s.car_of(*a)?;
            s.cdr_of(t)?
        }
        PRIM_CDDR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t = s.cdr_of(*a)?;
            s.cdr_of(t)?
        }
        PRIM_CADDR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t1 = s.cdr_of(*a)?;
            let t2 = s.cdr_of(t1)?;
            s.car_of(t2)?
        }
        PRIM_CADAR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t1 = s.car_of(*a)?;
            let t2 = s.cdr_of(t1)?;
            s.car_of(t2)?
        }
        PRIM_CADDAR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t1 = s.car_of(*a)?;
            let t2 = s.cdr_of(t1)?;
            let t3 = s.cdr_of(t2)?;
            s.car_of(t3)?
        }
        PRIM_CONS => {
            let [a, d] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            s.alloc(LispVal::Cons(*a, *d))
        }
        PRIM_ATOM => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            if !matches!(s.get(*a)?, LispVal::Cons(_, _)) {
                VAL_T
            } else {
                VAL_NIL
            }
        }
        PRIM_EQ => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let same = a == b
                || matches!((s.get(*a)?, s.get(*b)?), (LispVal::Int(x), LispVal::Int(y)) if x == y);
            if same { VAL_T } else { VAL_NIL }
        }
        PRIM_NULL | PRIM_NOT => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            if *a == VAL_NIL { VAL_T } else { VAL_NIL }
        }
        PRIM_EQUAL => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            if s.val_equal(*a, *b) { VAL_T } else { VAL_NIL }
        }
        PRIM_NUMBERP => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            if matches!(s.get(*a)?, LispVal::Int(_)) {
                VAL_T
            } else {
                VAL_NIL
            }
        }
        PRIM_LIST => *arg_list,
        PRIM_APPEND => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let xs = s.unpack_list(*a)?;
            let mut acc = *b;
            for x in xs.into_iter().rev() {
                acc = s.alloc(LispVal::Cons(x, acc));
            }
            acc
        }
        PRIM_REVERSE => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let xs = s.unpack_list(*a)?;
            let mut acc = VAL_NIL;
            for x in xs {
                acc = s.alloc(LispVal::Cons(x, acc));
            }
            acc
        }
        PRIM_LENGTH => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let n = s.unpack_list(*a)?.len() as i64;
            s.alloc(LispVal::Int(n))
        }
        PRIM_MEMBER => {
            let [x, lst] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let mut cur = *lst;
            let mut found = VAL_NIL;
            loop {
                match s.get(cur)? {
                    LispVal::Nil => break,
                    LispVal::Cons(a, d) => {
                        if s.val_equal(*x, *a) {
                            found = VAL_T;
                            break;
                        }
                        cur = *d;
                    }
                    _ => return Err(HostError::Failed),
                }
            }
            found
        }
        PRIM_PLUS => {
            let mut sum = 0i64;
            for v in argv {
                sum = sum.wrapping_add(s.as_int(v)?);
            }
            s.alloc(LispVal::Int(sum))
        }
        PRIM_DIFFERENCE => {
            let (first, rest) = argv.split_first().ok_or(HostError::Failed)?;
            let a = s.as_int(*first)?;
            let res = if rest.is_empty() {
                a.wrapping_neg()
            } else {
                let mut acc = a;
                for v in rest {
                    acc = acc.wrapping_sub(s.as_int(*v)?);
                }
                acc
            };
            s.alloc(LispVal::Int(res))
        }
        PRIM_TIMES => {
            let mut prod = 1i64;
            for v in argv {
                prod = prod.wrapping_mul(s.as_int(v)?);
            }
            s.alloc(LispVal::Int(prod))
        }
        PRIM_QUOTIENT => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let x = s.as_int(*a)?;
            let y = s.as_int(*b)?;
            if y == 0 {
                return Err(HostError::Failed);
            }
            s.alloc(LispVal::Int(x.wrapping_div(y)))
        }
        PRIM_REMAINDER => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let x = s.as_int(*a)?;
            let y = s.as_int(*b)?;
            if y == 0 {
                return Err(HostError::Failed);
            }
            s.alloc(LispVal::Int(x.wrapping_rem(y)))
        }
        PRIM_ZEROP => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            if s.as_int(*a)? == 0 { VAL_T } else { VAL_NIL }
        }
        PRIM_LESSP => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            if s.as_int(*a)? < s.as_int(*b)? {
                VAL_T
            } else {
                VAL_NIL
            }
        }
        PRIM_GREATERP => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            if s.as_int(*a)? > s.as_int(*b)? {
                VAL_T
            } else {
                VAL_NIL
            }
        }
        PRIM_ADD1 => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let n = s.as_int(*a)?.wrapping_add(1);
            s.alloc(LispVal::Int(n))
        }
        PRIM_SUB1 => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let n = s.as_int(*a)?.wrapping_sub(1);
            s.alloc(LispVal::Int(n))
        }
        PRIM_PRINT => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let txt = format!("{}\n", s.format_val(*a));
            s.writer
                .write_all(txt.as_bytes())
                .map_err(|_| HostError::Failed)?;
            let _ = s.writer.flush();
            *a
        }
        PRIM_TERPRI => {
            s.writer.write_all(b"\n").map_err(|_| HostError::Failed)?;
            let _ = s.writer.flush();
            VAL_NIL
        }
        _ => unreachable!("compiler only emits known primitive IDs"),
    };
    rets[0] = Value::I64(out);
    Ok(0)
}

fn h_print<W: Write>(
    s: &mut LispHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(h)] = args else {
        unreachable!("verified HostSig");
    };
    let txt = format!("{}\n", s.format_val(*h));
    s.writer
        .write_all(txt.as_bytes())
        .map_err(|_| HostError::Failed)?;
    let _ = s.writer.flush();
    Ok(0)
}

fn h_terpri<W: Write>(
    s: &mut LispHostState<W>,
    _: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    s.writer.write_all(b"\n").map_err(|_| HostError::Failed)?;
    let _ = s.writer.flush();
    Ok(0)
}

pub fn build_host_functions<W: Write + 'static>() -> HostFunctions<LispHostState<W>> {
    let mut f = HostFunctions::new();
    f.register(
        SYM_INTERN,
        HostSig {
            args: vec![ValueType::Str],
            rets: vec![ValueType::I64],
        },
        h_intern,
    )
    .expect("intern");
    f.register(
        SYM_INT,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_int,
    )
    .expect("int");
    f.register(
        SYM_CONS,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_cons,
    )
    .expect("cons");
    f.register(
        SYM_CAR,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_car,
    )
    .expect("car");
    f.register(
        SYM_CDR,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_cdr,
    )
    .expect("cdr");
    f.register(
        SYM_ATOM,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_atom,
    )
    .expect("atom");
    f.register(
        SYM_EQ,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_eq,
    )
    .expect("eq");
    f.register(
        SYM_EQUAL,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_equal,
    )
    .expect("equal");
    f.register(
        SYM_NUMBERP,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_numberp,
    )
    .expect("numberp");
    f.register(
        SYM_ENV_LOOKUP,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_env_lookup,
    )
    .expect("env_lookup");
    f.register(
        SYM_ENV_EXTEND,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64, ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_env_extend,
    )
    .expect("env_extend");
    f.register(
        SYM_GLOBAL_DEF,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64],
            rets: vec![],
        },
        h_global_def,
    )
    .expect("global_def");
    f.register(
        SYM_MAKE_CLOSURE,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64, ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_make_closure,
    )
    .expect("make_closure");
    f.register(
        SYM_CLOSURE_PARTS,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64, ValueType::I64],
        },
        h_closure_parts,
    )
    .expect("closure_parts");
    f.register(
        SYM_PRIM_APPLY,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_prim_apply,
    )
    .expect("prim_apply");
    f.register(
        SYM_PRINT,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![],
        },
        h_print,
    )
    .expect("print");
    f.register(
        SYM_TERPRI,
        HostSig {
            args: vec![],
            rets: vec![],
        },
        h_terpri,
    )
    .expect("terpri");
    f
}

pub type LispVm<W> = Vm<execution_tape::host_binding::BoundHost<LispHostState<W>>>;

/// Run a compiled LISP 1.5 tape and return `(vm, result_handle)`.
pub fn run_compiled<W: Write + 'static>(
    compiled: &CompiledLisp,
    entry: FuncId,
    state: LispHostState<W>,
    limits: Limits,
) -> Result<(LispVm<W>, i64), TrapInfo> {
    run_compiled_traced(compiled, entry, state, limits, TraceMask::NONE, None)
}

/// Execute a compiled LISP program with an optional `execution_tape` `TraceSink`.
pub fn run_compiled_traced<W: Write + 'static>(
    compiled: &CompiledLisp,
    entry: FuncId,
    state: LispHostState<W>,
    limits: Limits,
    mask: TraceMask,
    sink: Option<&mut dyn execution_tape::trace::TraceSink>,
) -> Result<(LispVm<W>, i64), TrapInfo> {
    let funcs = build_host_functions::<W>();
    let verified = Arc::new(compiled.verified.clone());
    let bindings = funcs.bind(&verified).expect("LISP host signatures match");
    let mut vm = Vm::new(bindings.with_state(state), limits);
    let unit = vm.install(verified).expect("install verified LISP unit");
    let rets = vm.run(FuncRef::new(unit, entry), &[], mask, sink)?;
    let handle = match rets.first() {
        Some(Value::I64(h)) => *h,
        _ => unreachable!("verified return sig"),
    };
    Ok((vm, handle))
}

/// Convenience helper: parse, compile, and run LISP 1.5 source, returning
/// `(printed_stdout, formatted_last_value)`.
pub fn run_source_captured(source: &str) -> Result<(String, String), Box<dyn std::error::Error>> {
    let exprs = crate::parser::parse_program(source)?;
    let (compiled, entry) = crate::compiler::compile_program("inline.lisp", source, &exprs)?;
    let state = LispHostState::new(Vec::<u8>::new());
    let limits = Limits {
        fuel: 5_000_000,
        ..Limits::default()
    };
    let (vm, res) = run_compiled(&compiled, entry, state, limits)?;
    let val_str = vm.host().state().format_val(res);
    let out = String::from_utf8(vm.host().state().writer.clone())?;
    Ok((out, val_str))
}
