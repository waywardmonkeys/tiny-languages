//! Compiles an ANSI C89 (ISO C90) subset directly to verified `execution_tape`
//! bytecode with exact `SourceMap` spans.
//!
//! Architecture:
//! - Every C scalar value and pointer is lowered to a 64-bit signed integer
//!   (`ValueType::I64`), while typed loads/stores (`char`, `unsigned char`,
//!   `short`, `unsigned short`, `int`/`long`, pointers) preserve exact C89
//!   widths, sign/zero extension, and pointer arithmetic scaling!
//! - Every C function compiles to its own native `execution_tape` function
//!   (`FuncId`), so recursion and nested calls use real `execution_tape` call
//!   frames.
//! - Linear byte-addressed memory (globals, string literals, stack frames for
//!   address-taken locals, arrays, structs, and `malloc`/`free` heap) lives on
//!   the host behind narrow typed ABI calls (`c.load*`, `c.store*`,
//!   `c.frame_push`/`c.frame_pop`, `c.printf`, `c.putchar`, `c.puts`,
//!   `c.malloc`, `c.free`, `c.strlen`, `c.strcmp`, `c.strcpy`, `c.memcpy`,
//!   `c.memset`), while all arithmetic, bitwise logic, comparisons,
//!   short-circuit `&&`/`||`, ternary `?:`, `if`/`else`, `while`, `do-while`,
//!   `for`, `switch`/`case`, `break`, `continue`, and `return` execute
//!   natively as verified `execution_tape` SSA instructions!

use crate::ast::{
    AssignOp, BaseType, BinOp, Block, BlockItem, CProgram, Expr, ExprKind, ExternalDecl, FuncDef,
    Initializer, Stmt, StmtKind, SwitchClause, TypeSpec, UnaryOp, VarDecl,
};
use execution_tape::asm::{Asm, FunctionSig, Label, ProgramBuilder, Reg};
use execution_tape::host::HostSig;
use execution_tape::program::{HostSigId, Pc, Program, ValueType};
use execution_tape::source::{SourceDocument, SourceId, SourceLimits, SourceMap, SourceMapping};
use execution_tape::trace::CodeLocation;
use execution_tape::value::FuncId;
use execution_tape::verifier::VerifiedProgram;
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;

// Host ABI symbols used by compiled C89 tapes.
/// Load a 16-bit big-endian value from translated Mac RAM.
pub const SYM_LOAD16BE: &str = "m68k.load16be";
/// Load a 32-bit big-endian value from translated Mac RAM.
pub const SYM_LOAD32BE: &str = "m68k.load32be";
/// Store the low 16 bits into translated Mac RAM.
pub const SYM_STORE16BE: &str = "m68k.store16be";
/// Store the low 32 bits into translated Mac RAM.
pub const SYM_STORE32BE: &str = "m68k.store32be";
pub const SYM_LOAD8S: &str = "c.load8s";
pub const SYM_LOAD8U: &str = "c.load8u";
pub const SYM_LOAD16S: &str = "c.load16s";
pub const SYM_LOAD16U: &str = "c.load16u";
pub const SYM_LOAD32S: &str = "c.load32s";
pub const SYM_LOAD32U: &str = "c.load32u";
pub const SYM_LOAD64: &str = "c.load64";

pub const SYM_STORE8: &str = "c.store8";
pub const SYM_STORE16: &str = "c.store16";
pub const SYM_STORE32: &str = "c.store32";
pub const SYM_STORE64: &str = "c.store64";

pub const SYM_FRAME_PUSH: &str = "c.frame_push";
pub const SYM_FRAME_POP: &str = "c.frame_pop";

pub const SYM_PUTCHAR: &str = "c.putchar";
pub const SYM_GETCHAR: &str = "c.getchar";
pub const SYM_PUTS: &str = "c.puts";
pub const SYM_PRINTF_ARG: &str = "c.printf_arg";
pub const SYM_PRINTF_FLUSH: &str = "c.printf_flush";

pub const SYM_MALLOC: &str = "c.malloc";
pub const SYM_CALLOC: &str = "c.calloc";
pub const SYM_FREE: &str = "c.free";
pub const SYM_MEMCPY: &str = "c.memcpy";
pub const SYM_MEMSET: &str = "c.memset";
pub const SYM_STRLEN: &str = "c.strlen";
pub const SYM_STRCMP: &str = "c.strcmp";
pub const SYM_STRCPY: &str = "c.strcpy";
pub const SYM_EXIT: &str = "c.exit";

/// Trap code raised by `exit(code)` or runtime errors (e.g., divide by zero).
pub const TRAP_EXIT: u32 = 1;
pub const TRAP_DIV_ZERO: u32 = 2;

type SpanMappings = Vec<(Pc, Range<usize>)>;
type ParamSlot = (String, i64, CType);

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
            write!(f, "compile error: {}", self.message)
        }
    }
}

impl std::error::Error for CompileError {}

/// Static data segment initialized before `main()` runs (string literals +
/// global variables laid out at deterministic addresses starting at offset 8,
/// reserving address 0 as `NULL`).
#[derive(Debug, Clone)]
pub struct DataSegment {
    pub bytes: Vec<u8>,
}

/// A compiled and statically verified ANSI C89 tape + source map + static data.
/// An external/undefined C symbol lowered to an `execution_tape` `host_call` import.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalImport {
    pub symbol: String,
    pub arg_count: usize,
    pub sig_id: HostSigId,
}

/// A compiled and statically verified ANSI C89 tape + source map + static data.
pub struct CompiledC {
    pub program: Program,
    pub verified: VerifiedProgram,
    pub source_map: SourceMap,
    pub data_segment: DataSegment,
    /// External/undefined C functions lowered to `host_call` imports.
    pub external_imports: Vec<ExternalImport>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CType {
    Void,
    Char { signed: bool },
    Short { signed: bool },
    Int { signed: bool },
    Long { signed: bool },
    Ptr(Box<CType>),
    Array(Box<CType>, usize),
    Struct(String),
}

impl CType {
    fn is_unsigned(&self) -> bool {
        matches!(
            self,
            CType::Char { signed: false }
                | CType::Short { signed: false }
                | CType::Int { signed: false }
                | CType::Long { signed: false }
                | CType::Ptr(_)
        )
    }

    fn deref(&self) -> Option<&CType> {
        match self {
            CType::Ptr(inner) | CType::Array(inner, _) => Some(inner),
            _ => None,
        }
    }

    fn decay(self) -> CType {
        match self {
            CType::Array(elem, _) => CType::Ptr(elem),
            other => other,
        }
    }
}

#[derive(Debug, Clone)]
struct StructLayout {
    size: usize,
    align: usize,
    fields: HashMap<String, (usize, CType)>,
}

#[derive(Debug, Clone)]
struct TypeEnv {
    structs: HashMap<String, StructLayout>,
    enums: HashMap<String, i64>,
    typedefs: HashMap<String, CType>,
}

impl TypeEnv {
    fn new() -> Self {
        Self {
            structs: HashMap::new(),
            enums: HashMap::new(),
            typedefs: HashMap::new(),
        }
    }

    fn resolve_type(&self, ts: &TypeSpec, range: &Range<usize>) -> Result<CType, CompileError> {
        let mut ty = match &ts.base {
            BaseType::Void => CType::Void,
            BaseType::Char { signed } => CType::Char { signed: *signed },
            BaseType::Short { signed } => CType::Short { signed: *signed },
            BaseType::Int { signed } => CType::Int { signed: *signed },
            BaseType::Long { signed } => CType::Long { signed: *signed },
            BaseType::Struct(name) => {
                if !self.structs.contains_key(name) {
                    return Err(CompileError {
                        message: format!("unknown struct `{name}`"),
                        range: Some(range.clone()),
                    });
                }
                CType::Struct(name.clone())
            }
            BaseType::Enum(_) => CType::Int { signed: true },
            BaseType::TypedefName(name) => {
                self.typedefs
                    .get(name)
                    .cloned()
                    .ok_or_else(|| CompileError {
                        message: format!("unknown type name `{name}`"),
                        range: Some(range.clone()),
                    })?
            }
        };
        for _ in 0..ts.pointers {
            ty = CType::Ptr(Box::new(ty));
        }
        Ok(ty)
    }

    fn size_of(&self, ty: &CType) -> usize {
        match ty {
            CType::Void => 1,
            CType::Char { .. } => 1,
            CType::Short { .. } => 2,
            CType::Int { .. } => 4,
            CType::Long { .. } | CType::Ptr(_) => 8,
            CType::Array(elem, n) => self.size_of(elem) * n,
            CType::Struct(name) => self.structs.get(name).map(|s| s.size).unwrap_or(0),
        }
    }

    fn align_of(&self, ty: &CType) -> usize {
        match ty {
            CType::Void | CType::Char { .. } => 1,
            CType::Short { .. } => 2,
            CType::Int { .. } => 4,
            CType::Long { .. } | CType::Ptr(_) => 8,
            CType::Array(elem, _) => self.align_of(elem),
            CType::Struct(name) => self.structs.get(name).map(|s| s.align).unwrap_or(1),
        }
    }

    fn eval_const_expr(&self, expr: &Expr) -> Result<i64, CompileError> {
        match &expr.kind {
            ExprKind::IntLit(v) => Ok(*v),
            ExprKind::Ident(name) => self.enums.get(name).copied().ok_or_else(|| CompileError {
                message: format!("`{name}` is not a compile-time integer constant"),
                range: Some(expr.range.clone()),
            }),
            ExprKind::Unary { op, operand } => {
                let v = self.eval_const_expr(operand)?;
                match op {
                    UnaryOp::Pos => Ok(v),
                    UnaryOp::Neg => Ok(v.wrapping_neg()),
                    UnaryOp::BitNot => Ok(!v),
                    UnaryOp::LogNot => Ok(i64::from(v == 0)),
                    _ => Err(CompileError {
                        message: "unsupported unary operator in constant expression".into(),
                        range: Some(expr.range.clone()),
                    }),
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let a = self.eval_const_expr(lhs)?;
                let b = self.eval_const_expr(rhs)?;
                match op {
                    BinOp::Add => Ok(a.wrapping_add(b)),
                    BinOp::Sub => Ok(a.wrapping_sub(b)),
                    BinOp::Mul => Ok(a.wrapping_mul(b)),
                    BinOp::Div => {
                        if b == 0 {
                            return Err(CompileError {
                                message: "division by zero in constant expression".into(),
                                range: Some(expr.range.clone()),
                            });
                        }
                        Ok(a.wrapping_div(b))
                    }
                    BinOp::Mod => {
                        if b == 0 {
                            return Err(CompileError {
                                message: "modulo by zero in constant expression".into(),
                                range: Some(expr.range.clone()),
                            });
                        }
                        Ok(a.wrapping_rem(b))
                    }
                    BinOp::Shl => Ok(a.wrapping_shl(b as u32)),
                    BinOp::Shr => Ok(a.wrapping_shr(b as u32)),
                    BinOp::BitAnd => Ok(a & b),
                    BinOp::BitXor => Ok(a ^ b),
                    BinOp::BitOr => Ok(a | b),
                    BinOp::Eq => Ok(i64::from(a == b)),
                    BinOp::Ne => Ok(i64::from(a != b)),
                    BinOp::Lt => Ok(i64::from(a < b)),
                    BinOp::Le => Ok(i64::from(a <= b)),
                    BinOp::Gt => Ok(i64::from(a > b)),
                    BinOp::Ge => Ok(i64::from(a >= b)),
                    BinOp::LogAnd => Ok(i64::from(a != 0 && b != 0)),
                    BinOp::LogOr => Ok(i64::from(a != 0 || b != 0)),
                    BinOp::Comma => Ok(b),
                }
            }
            ExprKind::Ternary {
                cond,
                then_e,
                else_e,
            } => {
                if self.eval_const_expr(cond)? != 0 {
                    self.eval_const_expr(then_e)
                } else {
                    self.eval_const_expr(else_e)
                }
            }
            ExprKind::SizeofType(ts) => {
                let ty = self.resolve_type(ts, &expr.range)?;
                Ok(self.size_of(&ty) as i64)
            }
            ExprKind::Cast { value, .. } => self.eval_const_expr(value),
            _ => Err(CompileError {
                message: "expression is not a compile-time constant".into(),
                range: Some(expr.range.clone()),
            }),
        }
    }
}

fn align_up(offset: usize, align: usize) -> usize {
    let a = align.max(1);
    (offset + a - 1) & !(a - 1)
}

#[derive(Clone, Copy)]
struct HostImports {
    load8s: HostSigId,
    load8u: HostSigId,
    load16s: HostSigId,
    load16u: HostSigId,
    load32s: HostSigId,
    load32u: HostSigId,
    load64: HostSigId,
    store8: HostSigId,
    store16: HostSigId,
    store32: HostSigId,
    store64: HostSigId,
    frame_push: HostSigId,
    frame_pop: HostSigId,
    putchar: HostSigId,
    getchar: HostSigId,
    puts: HostSigId,
    printf_arg: HostSigId,
    printf_flush: HostSigId,
    malloc: HostSigId,
    calloc: HostSigId,
    free: HostSigId,
    memcpy: HostSigId,
    memset: HostSigId,
    strlen: HostSigId,
    strcmp: HostSigId,
    strcpy: HostSigId,
    exit: HostSigId,
}

#[derive(Debug, Clone)]
struct GlobalInfo {
    addr: i64,
    ty: CType,
}

#[derive(Debug, Clone)]
struct FuncInfo {
    fid: FuncId,
    ret: CType,
    params: Vec<CType>,
}

#[derive(Debug, Clone)]
struct LocalInfo {
    offset: i64,
    ty: CType,
}

struct StaticDataBuilder {
    bytes: Vec<u8>,
    strings: HashMap<String, i64>,
}

impl StaticDataBuilder {
    fn new() -> Self {
        // Reserve bytes 0..8 so NULL (0) is never a valid object or string address.
        Self {
            bytes: vec![0u8; 8],
            strings: HashMap::new(),
        }
    }

    fn alloc(&mut self, size: usize, align: usize) -> usize {
        let off = align_up(self.bytes.len(), align);
        self.bytes.resize(off + size, 0);
        off
    }

    fn intern_string(&mut self, s: &str) -> i64 {
        if let Some(&addr) = self.strings.get(s) {
            return addr;
        }
        let off = self.bytes.len();
        self.bytes.extend_from_slice(s.as_bytes());
        self.bytes.push(0);
        let addr = off as i64;
        self.strings.insert(s.to_string(), addr);
        addr
    }

    fn write_scalar(&mut self, offset: usize, size: usize, val: i64) {
        match size {
            1 => self.bytes[offset] = val as u8,
            2 => self.bytes[offset..offset + 2].copy_from_slice(&(val as i16).to_le_bytes()),
            4 => self.bytes[offset..offset + 4].copy_from_slice(&(val as i32).to_le_bytes()),
            8 => self.bytes[offset..offset + 8].copy_from_slice(&val.to_le_bytes()),
            _ => unreachable!("scalar size must be 1, 2, 4, or 8"),
        }
    }
}

/// Compile a parsed C89 translation unit into a verified `execution_tape`
/// program, returning `(compiled, entry_func_id)` where `entry` invokes
/// global dynamic initializers (if any) and then `main()`.
pub fn compile_program(
    name: impl Into<String>,
    source: impl Into<String>,
    program: &CProgram,
) -> Result<(CompiledC, FuncId), CompileError> {
    let name = name.into();
    let source = source.into();

    let mut types = TypeEnv::new();
    let mut static_data = StaticDataBuilder::new();
    let mut globals: HashMap<String, GlobalInfo> = HashMap::new();
    let mut func_defs: Vec<&FuncDef> = Vec::new();
    let mut func_sigs: HashMap<String, (CType, Vec<CType>)> = HashMap::new();

    // Pass 1: collect structs, enums, typedefs, global variables, and function signatures.
    for item in &program.items {
        match item {
            ExternalDecl::StructDef(sd) => {
                let mut offset = 0usize;
                let mut max_align = 1usize;
                let mut fields = HashMap::new();
                for f in &sd.fields {
                    let mut fty = types.resolve_type(&f.ty, &f.range)?;
                    for dim in f.array_dims.iter().rev() {
                        let Some(len_expr) = dim else {
                            return Err(CompileError {
                                message: "struct array field requires a constant size".into(),
                                range: Some(f.range.clone()),
                            });
                        };
                        let len = types.eval_const_expr(len_expr)?;
                        if len < 0 {
                            return Err(CompileError {
                                message: "negative array size in struct field".into(),
                                range: Some(f.range.clone()),
                            });
                        }
                        fty = CType::Array(Box::new(fty), len as usize);
                    }
                    let align = types.align_of(&fty);
                    let size = types.size_of(&fty);
                    offset = align_up(offset, align);
                    max_align = max_align.max(align);
                    fields.insert(f.name.clone(), (offset, fty));
                    offset += size;
                }
                let total = align_up(offset, max_align);
                types.structs.insert(
                    sd.name.clone(),
                    StructLayout {
                        size: total,
                        align: max_align,
                        fields,
                    },
                );
            }
            ExternalDecl::EnumDef(ed) => {
                let mut next_val = 0i64;
                for it in &ed.items {
                    if let Some(val_expr) = &it.value {
                        next_val = types.eval_const_expr(val_expr)?;
                    }
                    types.enums.insert(it.name.clone(), next_val);
                    next_val = next_val.wrapping_add(1);
                }
            }
            ExternalDecl::Typedef(td) => {
                let mut ty = types.resolve_type(&td.ty, &td.range)?;
                for len_expr in td.array_dims.iter().rev().flatten() {
                    let len = types.eval_const_expr(len_expr)?;
                    if len < 0 {
                        return Err(CompileError {
                            message: "negative array size in typedef".into(),
                            range: Some(td.range.clone()),
                        });
                    }
                    ty = CType::Array(Box::new(ty), len as usize);
                }
                types.typedefs.insert(td.alias.clone(), ty);
            }
            ExternalDecl::GlobalVar(vd) => {
                let ty = resolve_var_type(&types, vd)?;
                let size = types.size_of(&ty);
                let align = types.align_of(&ty);
                let off = static_data.alloc(size, align);
                if let Some(init) = &vd.init {
                    apply_static_initializer(&types, &mut static_data, off, &ty, init, &vd.range)?;
                }
                globals.insert(
                    vd.name.clone(),
                    GlobalInfo {
                        addr: off as i64,
                        ty,
                    },
                );
            }
            ExternalDecl::FuncProto(fp) => {
                let ret = types.resolve_type(&fp.ret, &fp.range)?;
                let mut params = Vec::with_capacity(fp.params.len());
                for p in &fp.params {
                    params.push(types.resolve_type(&p.ty, &p.range)?.decay());
                }
                func_sigs.insert(fp.name.clone(), (ret, params));
            }
            ExternalDecl::FuncDef(fd) => {
                let ret = types.resolve_type(&fd.ret, &fd.range)?;
                let mut params = Vec::with_capacity(fd.params.len());
                for p in &fd.params {
                    params.push(types.resolve_type(&p.ty, &p.range)?.decay());
                }
                func_sigs.insert(fd.name.clone(), (ret, params));
                func_defs.push(fd);
            }
        }
    }

    if !func_defs.iter().any(|f| f.name == "main") {
        return Err(CompileError {
            message: "program must define a `main` function".into(),
            range: None,
        });
    }

    // Build ProgramBuilder and register Host ABI imports.
    let mut builder = ProgramBuilder::new();
    builder.set_program_name(&name);
    let imports = register_host_imports(&mut builder);

    // Declare all user C functions first so mutual recursion works cleanly.
    // Every C function returns a single I64 (`0` for void functions) so calls are uniform.
    let mut funcs: HashMap<String, FuncInfo> = HashMap::new();
    for fd in &func_defs {
        let (ret, params) = func_sigs[&fd.name].clone();
        let sig = FunctionSig {
            arg_types: vec![ValueType::I64; params.len()],
            ret_types: vec![ValueType::I64],
        };
        let fid = builder
            .declare_function(sig)
            .expect("function declaration succeeds");
        builder
            .set_function_name(fid, &fd.name)
            .expect("function name registration succeeds");
        funcs.insert(fd.name.clone(), FuncInfo { fid, ret, params });
    }

    // Emit each function body (undefined/external symbols are lowered to `host_call`!).
    let mut external_map: HashMap<(String, usize), HostSigId> = HashMap::new();
    let mut external_imports: Vec<ExternalImport> = Vec::new();
    let mut all_mappings: Vec<(FuncId, Pc, Range<usize>)> = Vec::new();
    for fd in &func_defs {
        let info = funcs[&fd.name].clone();
        let (asm, spans) = emit_function(
            fd,
            &info,
            &types,
            &globals,
            &funcs,
            &mut static_data,
            &mut builder,
            &mut external_map,
            &mut external_imports,
            imports,
        )?;
        builder
            .define_function(info.fid, asm)
            .map_err(|e| CompileError {
                message: format!("bytecode assembly error in `{}`: {e}", fd.name),
                range: Some(fd.range.clone()),
            })?;
        for (pc, range) in spans {
            all_mappings.push((info.fid, pc, range));
        }
    }

    let mut data_blob = Vec::with_capacity(8 + static_data.bytes.len());
    data_blob.extend_from_slice(b"TINYC\0\0\0");
    data_blob.extend_from_slice(&static_data.bytes);
    let _ = builder.const_bytes(&data_blob);

    // Embed deterministic global symbol table (`name -> addr`) so pluggable host
    // bundles can look up globals like `LM_ScrnBase` without hardcoding addresses.
    let mut sym_blob = Vec::new();
    sym_blob.extend_from_slice(b"TINYCSYM");
    let mut sorted_globals: Vec<(&String, i64)> =
        globals.iter().map(|(k, v)| (k, v.addr)).collect();
    sorted_globals.sort_by(|a, b| a.0.cmp(b.0));
    sym_blob.extend_from_slice(&(sorted_globals.len() as u32).to_le_bytes());
    for (gname, addr) in sorted_globals {
        let nb = gname.as_bytes();
        sym_blob.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        sym_blob.extend_from_slice(nb);
        sym_blob.extend_from_slice(&addr.to_le_bytes());
    }
    let _ = builder.const_bytes(&sym_blob);

    let main_fid = funcs["main"].fid;
    let verified = builder.build_verified().map_err(|e| CompileError {
        message: format!("execution_tape verification failed: {e}"),
        range: None,
    })?;
    let program_out = verified.program().clone();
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
        CompiledC {
            program: program_out,
            verified,
            source_map,
            data_segment: DataSegment {
                bytes: static_data.bytes,
            },
            external_imports,
        },
        main_fid,
    ))
}

fn resolve_var_type(types: &TypeEnv, vd: &VarDecl) -> Result<CType, CompileError> {
    let mut ty = types.resolve_type(&vd.ty, &vd.range)?;
    if vd.array_dims.is_empty() {
        return Ok(ty);
    }
    for (idx, dim) in vd.array_dims.iter().enumerate().rev() {
        let len = match dim {
            Some(len_expr) => {
                let n = types.eval_const_expr(len_expr)?;
                if n < 0 {
                    return Err(CompileError {
                        message: "negative array size".into(),
                        range: Some(vd.range.clone()),
                    });
                }
                n as usize
            }
            None if idx == 0 => match &vd.init {
                Some(Initializer::List(items)) => items.len(),
                Some(Initializer::Expr(Expr {
                    kind: ExprKind::StringLit(s),
                    ..
                })) if matches!(ty, CType::Char { .. }) => s.len() + 1,
                _ => 1,
            },
            None => {
                return Err(CompileError {
                    message: format!("inner array dimension on `{}` requires a size", vd.name),
                    range: Some(vd.range.clone()),
                });
            }
        };
        ty = CType::Array(Box::new(ty), len);
    }
    Ok(ty)
}

fn apply_static_initializer(
    types: &TypeEnv,
    data: &mut StaticDataBuilder,
    off: usize,
    ty: &CType,
    init: &Initializer,
    range: &Range<usize>,
) -> Result<(), CompileError> {
    match (ty, init) {
        (CType::Array(elem, len), Initializer::List(items)) => {
            let esize = types.size_of(elem);
            for (i, item) in items.iter().take(*len).enumerate() {
                let v = eval_static_expr(types, data, item)?;
                data.write_scalar(off + i * esize, esize, v);
            }
            Ok(())
        }
        (
            CType::Array(elem, len),
            Initializer::Expr(Expr {
                kind: ExprKind::StringLit(s),
                ..
            }),
        ) if matches!(**elem, CType::Char { .. }) => {
            for (i, b) in s.bytes().take(*len).enumerate() {
                data.bytes[off + i] = b;
            }
            Ok(())
        }
        (_, Initializer::Expr(e)) => {
            let size = types.size_of(ty);
            let v = eval_static_expr(types, data, e)?;
            data.write_scalar(off, size, v);
            Ok(())
        }
        _ => Err(CompileError {
            message: "unsupported global initializer".into(),
            range: Some(range.clone()),
        }),
    }
}

fn eval_static_expr(
    types: &TypeEnv,
    data: &mut StaticDataBuilder,
    expr: &Expr,
) -> Result<i64, CompileError> {
    if let ExprKind::StringLit(s) = &expr.kind {
        return Ok(data.intern_string(s));
    }
    types.eval_const_expr(expr)
}

fn register_host_imports(builder: &mut ProgramBuilder) -> HostImports {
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
    HostImports {
        load8s: builder.host_sig_for(SYM_LOAD8S, i1_to_i1()),
        load8u: builder.host_sig_for(SYM_LOAD8U, i1_to_i1()),
        load16s: builder.host_sig_for(SYM_LOAD16S, i1_to_i1()),
        load16u: builder.host_sig_for(SYM_LOAD16U, i1_to_i1()),
        load32s: builder.host_sig_for(SYM_LOAD32S, i1_to_i1()),
        load32u: builder.host_sig_for(SYM_LOAD32U, i1_to_i1()),
        load64: builder.host_sig_for(SYM_LOAD64, i1_to_i1()),
        store8: builder.host_sig_for(SYM_STORE8, i2_to_0()),
        store16: builder.host_sig_for(SYM_STORE16, i2_to_0()),
        store32: builder.host_sig_for(SYM_STORE32, i2_to_0()),
        store64: builder.host_sig_for(SYM_STORE64, i2_to_0()),
        frame_push: builder.host_sig_for(SYM_FRAME_PUSH, i1_to_i1()),
        frame_pop: builder.host_sig_for(
            SYM_FRAME_POP,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![],
            },
        ),
        putchar: builder.host_sig_for(SYM_PUTCHAR, i1_to_i1()),
        getchar: builder.host_sig_for(
            SYM_GETCHAR,
            HostSig {
                args: vec![],
                rets: vec![ValueType::I64],
            },
        ),
        puts: builder.host_sig_for(SYM_PUTS, i1_to_i1()),
        printf_arg: builder.host_sig_for(
            SYM_PRINTF_ARG,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![],
            },
        ),
        printf_flush: builder.host_sig_for(SYM_PRINTF_FLUSH, i1_to_i1()),
        malloc: builder.host_sig_for(SYM_MALLOC, i1_to_i1()),
        calloc: builder.host_sig_for(SYM_CALLOC, i2_to_i1()),
        free: builder.host_sig_for(
            SYM_FREE,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![],
            },
        ),
        memcpy: builder.host_sig_for(SYM_MEMCPY, i3_to_i1()),
        memset: builder.host_sig_for(SYM_MEMSET, i3_to_i1()),
        strlen: builder.host_sig_for(SYM_STRLEN, i1_to_i1()),
        strcmp: builder.host_sig_for(SYM_STRCMP, i2_to_i1()),
        strcpy: builder.host_sig_for(SYM_STRCPY, i2_to_i1()),
        exit: builder.host_sig_for(
            SYM_EXIT,
            HostSig {
                args: vec![ValueType::I64],
                rets: vec![],
            },
        ),
    }
}

/// Pre-compute total stack frame size for all parameters and locals in a function.
fn collect_frame_size(
    fd: &FuncDef,
    types: &TypeEnv,
) -> Result<(usize, Vec<ParamSlot>), CompileError> {
    let mut size = 0usize;
    let mut param_slots = Vec::with_capacity(fd.params.len());
    for p in &fd.params {
        let ty = types.resolve_type(&p.ty, &p.range)?.decay();
        let sz = types.size_of(&ty);
        let align = types.align_of(&ty);
        size = align_up(size, align);
        param_slots.push((p.name.clone(), size as i64, ty));
        size += sz;
    }
    collect_block_size(&fd.body, types, &mut size)?;
    size = align_up(size, 8);
    Ok((size, param_slots))
}

fn collect_block_size(
    block: &Block,
    types: &TypeEnv,
    size: &mut usize,
) -> Result<(), CompileError> {
    for item in &block.items {
        match item {
            BlockItem::Decl(vds) => {
                for vd in vds {
                    let ty = resolve_var_type(types, vd)?;
                    let sz = types.size_of(&ty);
                    let align = types.align_of(&ty);
                    *size = align_up(*size, align);
                    *size += sz;
                }
            }
            BlockItem::Stmt(st) => collect_stmt_size(st, types, size)?,
        }
    }
    Ok(())
}

fn collect_stmt_size(stmt: &Stmt, types: &TypeEnv, size: &mut usize) -> Result<(), CompileError> {
    match &stmt.kind {
        StmtKind::Block(b) => collect_block_size(b, types, size)?,
        StmtKind::If {
            then_branch,
            else_branch,
            ..
        } => {
            collect_stmt_size(then_branch, types, size)?;
            if let Some(eb) = else_branch {
                collect_stmt_size(eb, types, size)?;
            }
        }
        StmtKind::While { body, .. }
        | StmtKind::DoWhile { body, .. }
        | StmtKind::For { body, .. }
        | StmtKind::Label { body, .. } => collect_stmt_size(body, types, size)?,
        StmtKind::Switch { clauses, .. } => {
            for cl in clauses {
                let stmts = match cl {
                    SwitchClause::Case { stmts, .. } | SwitchClause::Default { stmts, .. } => stmts,
                };
                for s in stmts {
                    collect_stmt_size(s, types, size)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

struct FnEmitter<'a> {
    asm: Asm,
    types: &'a TypeEnv,
    globals: &'a HashMap<String, GlobalInfo>,
    funcs: &'a HashMap<String, FuncInfo>,
    static_data: &'a mut StaticDataBuilder,
    builder: &'a mut ProgramBuilder,
    external_map: &'a mut HashMap<(String, usize), HostSigId>,
    external_imports: &'a mut Vec<ExternalImport>,
    imports: HostImports,
    frame_base: Reg,
    frame_size: usize,
    next_local_off: usize,
    scopes: Vec<HashMap<String, LocalInfo>>,
    continue_stack: Vec<Label>,
    break_stack: Vec<Label>,
    goto_labels: HashMap<String, Label>,
    r_zero: Reg,
    r_one: Reg,
    ranges: SpanMappings,
    terminated: bool,
}

impl<'a> FnEmitter<'a> {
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

    fn const_i64(&mut self, v: i64) -> Reg {
        let r = self.asm.alloc_register(ValueType::I64);
        self.asm.const_i64(r, v);
        r
    }

    fn host_i64(&mut self, sig: HostSigId, args: &[Reg]) -> Reg {
        let dst = self.asm.alloc_register(ValueType::I64);
        self.asm
            .host_call_sig_id(Reg::EFFECT, sig, Reg::EFFECT, args, &[dst]);
        dst
    }

    fn intern_external_call(&mut self, symbol: &str, arg_count: usize) -> HostSigId {
        let key = (symbol.to_string(), arg_count);
        if let Some(&id) = self.external_map.get(&key) {
            return id;
        }
        // If the same symbol is called with different arities (e.g. variadic or K&R external),
        // disambiguate the host symbol name only when a collision exists.
        let already_used_name = self.external_imports.iter().any(|e| e.symbol == symbol);
        let host_sym = if already_used_name {
            format!("{symbol}#{arg_count}")
        } else {
            symbol.to_string()
        };
        let sig = HostSig {
            args: vec![ValueType::I64; arg_count],
            rets: vec![ValueType::I64],
        };
        let sig_id = self.builder.host_sig_for(&host_sym, sig);
        self.external_map.insert(key, sig_id);
        self.external_imports.push(ExternalImport {
            symbol: host_sym,
            arg_count,
            sig_id,
        });
        sig_id
    }

    fn host_void(&mut self, sig: HostSigId, args: &[Reg]) {
        self.asm
            .host_call_sig_id(Reg::EFFECT, sig, Reg::EFFECT, args, &[]);
    }

    fn alloc_local(&mut self, name: String, ty: CType) -> LocalInfo {
        let sz = self.types.size_of(&ty);
        let align = self.types.align_of(&ty);
        let off = align_up(self.next_local_off, align);
        self.next_local_off = off + sz;
        let info = LocalInfo {
            offset: off as i64,
            ty,
        };
        self.scopes
            .last_mut()
            .expect("at least one scope")
            .insert(name, info.clone());
        info
    }

    fn lookup_var(&self, name: &str) -> Option<(bool, i64, CType)> {
        for scope in self.scopes.iter().rev() {
            if let Some(loc) = scope.get(name) {
                return Some((true, loc.offset, loc.ty.clone()));
            }
        }
        if let Some(g) = self.globals.get(name) {
            return Some((false, g.addr, g.ty.clone()));
        }
        None
    }

    fn addr_of_local(&mut self, offset: i64) -> Reg {
        if offset == 0 {
            self.frame_base
        } else {
            let r_off = self.const_i64(offset);
            let dst = self.asm.alloc_register(ValueType::I64);
            self.asm.i64_add(dst, self.frame_base, r_off);
            dst
        }
    }

    fn load_typed(&mut self, addr: Reg, ty: &CType) -> Reg {
        let sig = match ty {
            CType::Char { signed: true } => self.imports.load8s,
            CType::Char { signed: false } => self.imports.load8u,
            CType::Short { signed: true } => self.imports.load16s,
            CType::Short { signed: false } => self.imports.load16u,
            CType::Int { signed: true } => self.imports.load32s,
            CType::Int { signed: false } => self.imports.load32u,
            CType::Long { .. } | CType::Ptr(_) => self.imports.load64,
            CType::Array(_, _) | CType::Struct(_) | CType::Void => return addr,
        };
        self.host_i64(sig, &[addr])
    }

    fn store_typed(&mut self, addr: Reg, val: Reg, ty: &CType) {
        let sig = match ty {
            CType::Char { .. } => self.imports.store8,
            CType::Short { .. } => self.imports.store16,
            CType::Int { .. } => self.imports.store32,
            CType::Long { .. } | CType::Ptr(_) => self.imports.store64,
            CType::Struct(name) => {
                let sz = self.types.structs[name].size as i64;
                let r_sz = self.const_i64(sz);
                let _ = self.host_i64(self.imports.memcpy, &[addr, val, r_sz]);
                return;
            }
            CType::Array(_, _) | CType::Void => return,
        };
        self.host_void(sig, &[addr, val]);
    }

    fn truncate_for_type(&mut self, val: Reg, ty: &CType) -> Reg {
        match ty {
            CType::Char { signed: true } => self.sign_extend(val, 56),
            CType::Char { signed: false } => {
                let mask = self.const_i64(0xFF);
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_and(dst, val, mask);
                dst
            }
            CType::Short { signed: true } => self.sign_extend(val, 48),
            CType::Short { signed: false } => {
                let mask = self.const_i64(0xFFFF);
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_and(dst, val, mask);
                dst
            }
            CType::Int { signed: true } => self.sign_extend(val, 32),
            CType::Int { signed: false } => {
                let mask = self.const_i64(0xFFFF_FFFF);
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_and(dst, val, mask);
                dst
            }
            _ => val,
        }
    }

    fn sign_extend(&mut self, val: Reg, shift: i64) -> Reg {
        let r_sh = self.const_i64(shift);
        let shl = self.asm.alloc_register(ValueType::I64);
        let dst = self.asm.alloc_register(ValueType::I64);
        self.asm.i64_shl(shl, val, r_sh);
        self.asm.i64_shr(dst, shl, r_sh);
        dst
    }

    fn emit_to_bool(&mut self, val: Reg) -> Reg {
        let is_zero = self.asm.alloc_register(ValueType::Bool);
        let dst = self.asm.alloc_register(ValueType::Bool);
        self.asm.i64_eq(is_zero, val, self.r_zero);
        self.asm.bool_not(dst, is_zero);
        dst
    }

    fn bool_to_i64(&mut self, cond: Reg) -> Reg {
        let dst = self.asm.alloc_register(ValueType::I64);
        self.asm.select(dst, cond, self.r_one, self.r_zero);
        dst
    }

    fn emit_return(&mut self, val: Reg) {
        if self.frame_size > 0 {
            let r_sz = self.const_i64(self.frame_size as i64);
            self.host_void(self.imports.frame_pop, &[r_sz]);
        }
        self.asm.ret(Reg::EFFECT, &[val]);
        self.terminated = true;
    }

    fn emit_block(&mut self, block: &Block) -> Result<(), CompileError> {
        self.scopes.push(HashMap::new());
        for item in &block.items {
            if self.terminated
                && !matches!(item, BlockItem::Stmt(st) if matches!(st.kind, StmtKind::Label { .. }))
            {
                continue;
            }
            match item {
                BlockItem::Decl(vds) => {
                    for vd in vds {
                        self.note_span(&vd.range);
                        let ty = resolve_var_type(self.types, vd)?;
                        let loc = self.alloc_local(vd.name.clone(), ty.clone());
                        let base_addr = self.addr_of_local(loc.offset);
                        if let Some(init) = &vd.init {
                            match (&ty, init) {
                                (CType::Array(elem, len), Initializer::List(items)) => {
                                    let esize = self.types.size_of(elem) as i64;
                                    // Zero-initialize entire array first (C89 §3.5.7)
                                    let total = self.const_i64(esize * (*len as i64));
                                    let _ = self.host_i64(
                                        self.imports.memset,
                                        &[base_addr, self.r_zero, total],
                                    );
                                    for (i, item_e) in items.iter().take(*len).enumerate() {
                                        let (v, _) = self.emit_expr(item_e)?;
                                        let off = self.const_i64((i as i64) * esize);
                                        let ea = self.asm.alloc_register(ValueType::I64);
                                        self.asm.i64_add(ea, base_addr, off);
                                        self.store_typed(ea, v, elem);
                                    }
                                }
                                (
                                    CType::Array(elem, len),
                                    Initializer::Expr(Expr {
                                        kind: ExprKind::StringLit(s),
                                        ..
                                    }),
                                ) if matches!(**elem, CType::Char { .. }) => {
                                    let total = self.const_i64(*len as i64);
                                    let _ = self.host_i64(
                                        self.imports.memset,
                                        &[base_addr, self.r_zero, total],
                                    );
                                    let src_addr = self.static_data.intern_string(s);
                                    let r_src = self.const_i64(src_addr);
                                    let copy_len = self.const_i64(s.len().min(*len) as i64);
                                    let _ = self.host_i64(
                                        self.imports.memcpy,
                                        &[base_addr, r_src, copy_len],
                                    );
                                }
                                (_, Initializer::Expr(e)) => {
                                    let (v, _) = self.emit_expr(e)?;
                                    self.store_typed(base_addr, v, &ty);
                                }
                                _ => {
                                    return Err(CompileError {
                                        message: "unsupported local initializer".into(),
                                        range: Some(vd.range.clone()),
                                    });
                                }
                            }
                        }
                    }
                }
                BlockItem::Stmt(st) => self.emit_stmt(st)?,
            }
        }
        self.scopes.pop();
        Ok(())
    }

    fn get_or_create_goto_label(&mut self, name: &str) -> Label {
        if let Some(&lbl) = self.goto_labels.get(name) {
            lbl
        } else {
            let lbl = self.asm.label();
            self.goto_labels.insert(name.to_string(), lbl);
            lbl
        }
    }

    fn emit_stmt(&mut self, stmt: &Stmt) -> Result<(), CompileError> {
        if self.terminated && !matches!(stmt.kind, StmtKind::Label { .. }) {
            return Ok(());
        }
        self.note_span(&stmt.range);
        match &stmt.kind {
            StmtKind::Empty => Ok(()),
            StmtKind::Block(b) => self.emit_block(b),
            StmtKind::Expr(e) => {
                let _ = self.emit_expr(e)?;
                Ok(())
            }
            StmtKind::Return(opt) => {
                let val = match opt {
                    Some(e) => self.emit_expr(e)?.0,
                    None => self.r_zero,
                };
                self.emit_return(val);
                Ok(())
            }
            StmtKind::Break => {
                let target = self
                    .break_stack
                    .last()
                    .copied()
                    .ok_or_else(|| CompileError {
                        message: "`break` outside of loop or switch".into(),
                        range: Some(stmt.range.clone()),
                    })?;
                self.asm.jmp(target);
                self.terminated = true;
                Ok(())
            }
            StmtKind::Continue => {
                let target = self
                    .continue_stack
                    .last()
                    .copied()
                    .ok_or_else(|| CompileError {
                        message: "`continue` outside of loop".into(),
                        range: Some(stmt.range.clone()),
                    })?;
                self.asm.jmp(target);
                self.terminated = true;
                Ok(())
            }
            StmtKind::Goto(name) => {
                let lbl = self.get_or_create_goto_label(name);
                self.asm.jmp(lbl);
                self.terminated = true;
                Ok(())
            }
            StmtKind::Label { name, body } => {
                let lbl = self.get_or_create_goto_label(name);
                if !self.terminated {
                    self.asm.jmp(lbl);
                }
                self.asm.place(lbl).expect("place goto label");
                self.terminated = false;
                self.emit_stmt(body)
            }
            StmtKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let (cval, _) = self.emit_expr(cond)?;
                let cbool = self.emit_to_bool(cval);
                let then_lbl = self.asm.label();
                let end_lbl = self.asm.label();

                if let Some(eb) = else_branch {
                    let else_lbl = self.asm.label();
                    self.asm.br(cbool, then_lbl, else_lbl);

                    self.asm.place(then_lbl).expect("place then");
                    self.terminated = false;
                    self.emit_stmt(then_branch)?;
                    let then_term = self.terminated;
                    if !then_term {
                        self.asm.jmp(end_lbl);
                    }

                    self.asm.place(else_lbl).expect("place else");
                    self.terminated = false;
                    self.emit_stmt(eb)?;
                    let else_term = self.terminated;
                    if !else_term {
                        self.asm.jmp(end_lbl);
                    }

                    if !then_term || !else_term {
                        self.asm.place(end_lbl).expect("place end");
                        self.terminated = false;
                    } else {
                        self.terminated = true;
                    }
                } else {
                    self.asm.br(cbool, then_lbl, end_lbl);
                    self.asm.place(then_lbl).expect("place then");
                    self.terminated = false;
                    self.emit_stmt(then_branch)?;
                    if !self.terminated {
                        self.asm.jmp(end_lbl);
                    }
                    self.asm.place(end_lbl).expect("place end");
                    self.terminated = false;
                }
                Ok(())
            }
            StmtKind::While { cond, body } => {
                let cond_lbl = self.asm.label();
                let body_lbl = self.asm.label();
                let end_lbl = self.asm.label();

                self.asm.jmp(cond_lbl);
                self.asm.place(cond_lbl).expect("place while cond");
                self.terminated = false;
                let (cval, _) = self.emit_expr(cond)?;
                let cbool = self.emit_to_bool(cval);
                self.asm.br(cbool, body_lbl, end_lbl);

                self.asm.place(body_lbl).expect("place while body");
                self.terminated = false;
                self.continue_stack.push(cond_lbl);
                self.break_stack.push(end_lbl);
                self.emit_stmt(body)?;
                self.break_stack.pop();
                self.continue_stack.pop();
                if !self.terminated {
                    self.asm.jmp(cond_lbl);
                }

                self.asm.place(end_lbl).expect("place while end");
                self.terminated = false;
                Ok(())
            }
            StmtKind::DoWhile { body, cond } => {
                let body_lbl = self.asm.label();
                let cond_lbl = self.asm.label();
                let end_lbl = self.asm.label();

                self.asm.jmp(body_lbl);
                self.asm.place(body_lbl).expect("place do body");
                self.terminated = false;
                self.continue_stack.push(cond_lbl);
                self.break_stack.push(end_lbl);
                self.emit_stmt(body)?;
                self.break_stack.pop();
                self.continue_stack.pop();
                if !self.terminated {
                    self.asm.jmp(cond_lbl);
                }

                self.asm.place(cond_lbl).expect("place do cond");
                self.terminated = false;
                let (cval, _) = self.emit_expr(cond)?;
                let cbool = self.emit_to_bool(cval);
                self.asm.br(cbool, body_lbl, end_lbl);

                self.asm.place(end_lbl).expect("place do end");
                self.terminated = false;
                Ok(())
            }
            StmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(init_e) = init {
                    let _ = self.emit_expr(init_e)?;
                }
                let cond_lbl = self.asm.label();
                let body_lbl = self.asm.label();
                let step_lbl = self.asm.label();
                let end_lbl = self.asm.label();

                self.asm.jmp(cond_lbl);
                self.asm.place(cond_lbl).expect("place for cond");
                self.terminated = false;
                if let Some(c) = cond {
                    let (cval, _) = self.emit_expr(c)?;
                    let cbool = self.emit_to_bool(cval);
                    self.asm.br(cbool, body_lbl, end_lbl);
                } else {
                    self.asm.jmp(body_lbl);
                }

                self.asm.place(body_lbl).expect("place for body");
                self.terminated = false;
                self.continue_stack.push(step_lbl);
                self.break_stack.push(end_lbl);
                self.emit_stmt(body)?;
                self.break_stack.pop();
                self.continue_stack.pop();
                if !self.terminated {
                    self.asm.jmp(step_lbl);
                }

                self.asm.place(step_lbl).expect("place for step");
                self.terminated = false;
                if let Some(s) = step {
                    let _ = self.emit_expr(s)?;
                }
                self.asm.jmp(cond_lbl);

                self.asm.place(end_lbl).expect("place for end");
                self.terminated = false;
                Ok(())
            }
            StmtKind::Switch { cond, clauses } => {
                let (cval, _) = self.emit_expr(cond)?;
                let end_lbl = self.asm.label();
                let mut clause_labels = Vec::with_capacity(clauses.len());
                let mut default_lbl = None;

                // Evaluate all case labels and emit dispatch chain.
                for cl in clauses {
                    let lbl = self.asm.label();
                    clause_labels.push(lbl);
                    if matches!(cl, SwitchClause::Default { .. }) {
                        default_lbl = Some(lbl);
                    }
                }

                for (cl, &lbl) in clauses.iter().zip(clause_labels.iter()) {
                    if let SwitchClause::Case { value, .. } = cl {
                        let case_val = self.types.eval_const_expr(value)?;
                        let r_case = self.const_i64(case_val);
                        let matched = self.asm.alloc_register(ValueType::Bool);
                        let next_chk = self.asm.label();
                        self.asm.i64_eq(matched, cval, r_case);
                        self.asm.br(matched, lbl, next_chk);
                        self.asm.place(next_chk).expect("place next case check");
                    }
                }
                self.asm.jmp(default_lbl.unwrap_or(end_lbl));

                // Emit clause bodies with standard C fall-through semantics!
                self.break_stack.push(end_lbl);
                for (i, (cl, &lbl)) in clauses.iter().zip(clause_labels.iter()).enumerate() {
                    self.asm.place(lbl).expect("place switch clause");
                    self.terminated = false;
                    let stmts = match cl {
                        SwitchClause::Case { stmts, .. } | SwitchClause::Default { stmts, .. } => {
                            stmts
                        }
                    };
                    for s in stmts {
                        self.emit_stmt(s)?;
                    }
                    if !self.terminated {
                        let next = clause_labels.get(i + 1).copied().unwrap_or(end_lbl);
                        self.asm.jmp(next);
                    }
                }
                self.break_stack.pop();

                self.asm.place(end_lbl).expect("place switch end");
                self.terminated = false;
                Ok(())
            }
        }
    }

    /// Compute the memory address and C type of an lvalue expression.
    fn emit_lvalue(&mut self, expr: &Expr) -> Result<(Reg, CType), CompileError> {
        self.note_span(&expr.range);
        match &expr.kind {
            ExprKind::Ident(name) => {
                let (is_local, off_or_addr, ty) =
                    self.lookup_var(name).ok_or_else(|| CompileError {
                        message: format!("undeclared identifier `{name}`"),
                        range: Some(expr.range.clone()),
                    })?;
                let addr = if is_local {
                    self.addr_of_local(off_or_addr)
                } else {
                    self.const_i64(off_or_addr)
                };
                Ok((addr, ty))
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let (ptr_val, ptr_ty) = self.emit_expr(operand)?;
                let elem_ty = ptr_ty.deref().cloned().ok_or_else(|| CompileError {
                    message: "cannot dereference non-pointer expression".into(),
                    range: Some(expr.range.clone()),
                })?;
                Ok((ptr_val, elem_ty))
            }
            ExprKind::Index { base, index } => {
                let (bval, bty) = self.emit_expr(base)?;
                let (ival, ity) = self.emit_expr(index)?;
                // Support both `arr[i]` and commutative C `i[arr]`!
                let (ptr_reg, idx_reg, elem_ty) = if let Some(elem) = bty.deref() {
                    (bval, ival, elem.clone())
                } else if let Some(elem) = ity.deref() {
                    (ival, bval, elem.clone())
                } else {
                    return Err(CompileError {
                        message: "subscripted value is neither array nor pointer".into(),
                        range: Some(expr.range.clone()),
                    });
                };
                let esize = self.types.size_of(&elem_ty) as i64;
                let scaled = if esize == 1 {
                    idx_reg
                } else {
                    let r_sz = self.const_i64(esize);
                    let dst = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_mul(dst, idx_reg, r_sz);
                    dst
                };
                let addr = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(addr, ptr_reg, scaled);
                Ok((addr, elem_ty))
            }
            ExprKind::Member {
                base,
                field,
                via_ptr,
            } => {
                let (base_addr, struct_name) = if *via_ptr {
                    let (pval, pty) = self.emit_expr(base)?;
                    let Some(CType::Struct(sname)) = pty.deref() else {
                        return Err(CompileError {
                            message: "member access `->` requires pointer to struct".into(),
                            range: Some(expr.range.clone()),
                        });
                    };
                    (pval, sname.clone())
                } else {
                    let (addr, bty) = self.emit_lvalue(base)?;
                    let CType::Struct(sname) = bty else {
                        return Err(CompileError {
                            message: "member access `.` requires struct lvalue".into(),
                            range: Some(expr.range.clone()),
                        });
                    };
                    (addr, sname)
                };
                let layout = self
                    .types
                    .structs
                    .get(&struct_name)
                    .ok_or_else(|| CompileError {
                        message: format!("unknown struct `{struct_name}`"),
                        range: Some(expr.range.clone()),
                    })?;
                let (foff, fty) = layout.fields.get(field).ok_or_else(|| CompileError {
                    message: format!("struct `{struct_name}` has no field `{field}`"),
                    range: Some(expr.range.clone()),
                })?;
                let faddr = if *foff == 0 {
                    base_addr
                } else {
                    let r_off = self.const_i64(*foff as i64);
                    let dst = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_add(dst, base_addr, r_off);
                    dst
                };
                Ok((faddr, fty.clone()))
            }
            _ => Err(CompileError {
                message: "expression is not an assignable lvalue".into(),
                range: Some(expr.range.clone()),
            }),
        }
    }

    /// Infer the static type of an expression without emitting code (for `sizeof(expr)`).
    fn typeof_expr(&self, expr: &Expr) -> Result<CType, CompileError> {
        match &expr.kind {
            ExprKind::IntLit(_) => Ok(CType::Int { signed: true }),
            ExprKind::StringLit(s) => Ok(CType::Array(
                Box::new(CType::Char { signed: true }),
                s.len() + 1,
            )),
            ExprKind::Ident(name) => {
                if self.types.enums.contains_key(name) {
                    return Ok(CType::Int { signed: true });
                }
                self.lookup_var(name)
                    .map(|(_, _, ty)| ty)
                    .ok_or_else(|| CompileError {
                        message: format!("undeclared identifier `{name}`"),
                        range: Some(expr.range.clone()),
                    })
            }
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => {
                let ty = self.typeof_expr(operand)?;
                ty.deref().cloned().ok_or_else(|| CompileError {
                    message: "cannot dereference non-pointer".into(),
                    range: Some(expr.range.clone()),
                })
            }
            ExprKind::Unary {
                op: UnaryOp::Addr,
                operand,
            } => Ok(CType::Ptr(Box::new(self.typeof_expr(operand)?))),
            ExprKind::Index { base, .. } => {
                let bty = self.typeof_expr(base)?;
                bty.deref().cloned().ok_or_else(|| CompileError {
                    message: "cannot index non-array/non-pointer".into(),
                    range: Some(expr.range.clone()),
                })
            }
            ExprKind::Member {
                base,
                field,
                via_ptr,
            } => {
                let bty = self.typeof_expr(base)?;
                let sname = if *via_ptr {
                    match bty.deref() {
                        Some(CType::Struct(n)) => n.clone(),
                        _ => {
                            return Err(CompileError {
                                message: "`->` requires pointer to struct".into(),
                                range: Some(expr.range.clone()),
                            });
                        }
                    }
                } else {
                    match bty {
                        CType::Struct(n) => n,
                        _ => {
                            return Err(CompileError {
                                message: "`.` requires struct".into(),
                                range: Some(expr.range.clone()),
                            });
                        }
                    }
                };
                self.types.structs[&sname]
                    .fields
                    .get(field)
                    .map(|(_, t)| t.clone())
                    .ok_or_else(|| CompileError {
                        message: format!("struct `{sname}` has no field `{field}`"),
                        range: Some(expr.range.clone()),
                    })
            }
            ExprKind::Cast { ty, .. } => self.types.resolve_type(ty, &expr.range),
            _ => Ok(CType::Int { signed: true }),
        }
    }

    fn emit_expr(&mut self, expr: &Expr) -> Result<(Reg, CType), CompileError> {
        self.note_span(&expr.range);
        match &expr.kind {
            ExprKind::IntLit(v) => Ok((self.const_i64(*v), CType::Int { signed: true })),
            ExprKind::StringLit(s) => {
                let addr = self.static_data.intern_string(s);
                Ok((
                    self.const_i64(addr),
                    CType::Ptr(Box::new(CType::Char { signed: true })),
                ))
            }
            ExprKind::Ident(name) => {
                if let Some(&ev) = self.types.enums.get(name) {
                    return Ok((self.const_i64(ev), CType::Int { signed: true }));
                }
                if let Some(finfo) = self.funcs.get(name) {
                    return Ok((
                        self.const_i64(i64::from(finfo.fid.0)),
                        CType::Ptr(Box::new(CType::Void)),
                    ));
                }
                let (addr, ty) = self.emit_lvalue(expr)?;
                match ty {
                    CType::Array(elem, _) => Ok((addr, CType::Ptr(elem))),
                    CType::Struct(_) => Ok((addr, ty)),
                    _ => {
                        let v = self.load_typed(addr, &ty);
                        Ok((v, ty))
                    }
                }
            }
            ExprKind::SizeofType(ts) => {
                let ty = self.types.resolve_type(ts, &expr.range)?;
                let sz = self.types.size_of(&ty) as i64;
                Ok((self.const_i64(sz), CType::Long { signed: false }))
            }
            ExprKind::SizeofExpr(inner) => {
                let ty = self.typeof_expr(inner)?;
                let sz = self.types.size_of(&ty) as i64;
                Ok((self.const_i64(sz), CType::Long { signed: false }))
            }
            ExprKind::Cast { ty, value } => {
                let target = self.types.resolve_type(ty, &expr.range)?;
                let (val, _) = self.emit_expr(value)?;
                let conv = self.truncate_for_type(val, &target);
                Ok((conv, target))
            }
            ExprKind::Index { .. } | ExprKind::Member { .. } => {
                let (addr, ty) = self.emit_lvalue(expr)?;
                match ty {
                    CType::Array(elem, _) => Ok((addr, CType::Ptr(elem))),
                    CType::Struct(_) => Ok((addr, ty)),
                    _ => {
                        let v = self.load_typed(addr, &ty);
                        Ok((v, ty))
                    }
                }
            }
            ExprKind::Unary { op, operand } => match op {
                UnaryOp::Addr => {
                    let (addr, ty) = self.emit_lvalue(operand)?;
                    Ok((addr, CType::Ptr(Box::new(ty))))
                }
                UnaryOp::Deref => {
                    let (addr, ty) = self.emit_lvalue(expr)?;
                    match ty {
                        CType::Array(elem, _) => Ok((addr, CType::Ptr(elem))),
                        CType::Struct(_) => Ok((addr, ty)),
                        _ => {
                            let v = self.load_typed(addr, &ty);
                            Ok((v, ty))
                        }
                    }
                }
                UnaryOp::Pos => self.emit_expr(operand),
                UnaryOp::Neg => {
                    let (v, ty) = self.emit_expr(operand)?;
                    let dst = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_sub(dst, self.r_zero, v);
                    Ok((dst, ty))
                }
                UnaryOp::BitNot => {
                    let (v, ty) = self.emit_expr(operand)?;
                    let all_ones = self.const_i64(-1);
                    let dst = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_xor(dst, v, all_ones);
                    Ok((dst, ty))
                }
                UnaryOp::LogNot => {
                    let (v, _) = self.emit_expr(operand)?;
                    let is_zero = self.asm.alloc_register(ValueType::Bool);
                    self.asm.i64_eq(is_zero, v, self.r_zero);
                    let res = self.bool_to_i64(is_zero);
                    Ok((res, CType::Int { signed: true }))
                }
                UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec => {
                    let (addr, ty) = self.emit_lvalue(operand)?;
                    let old_val = self.load_typed(addr, &ty);
                    let step = match &ty {
                        CType::Ptr(inner) => self.types.size_of(inner) as i64,
                        _ => 1,
                    };
                    let r_step = self.const_i64(step);
                    let new_val = self.asm.alloc_register(ValueType::I64);
                    if matches!(op, UnaryOp::PreInc | UnaryOp::PostInc) {
                        self.asm.i64_add(new_val, old_val, r_step);
                    } else {
                        self.asm.i64_sub(new_val, old_val, r_step);
                    }
                    let trunc = self.truncate_for_type(new_val, &ty);
                    self.store_typed(addr, trunc, &ty);
                    let ret = if matches!(op, UnaryOp::PreInc | UnaryOp::PreDec) {
                        trunc
                    } else {
                        old_val
                    };
                    Ok((ret, ty))
                }
            },
            ExprKind::Assign { op, lhs, rhs } => {
                let (addr, lty) = self.emit_lvalue(lhs)?;
                let (rval, rty) = self.emit_expr(rhs)?;
                let result = if *op == AssignOp::Eq {
                    self.truncate_for_type(rval, &lty)
                } else {
                    let cur = self.load_typed(addr, &lty);
                    let bin = match op {
                        AssignOp::AddEq => BinOp::Add,
                        AssignOp::SubEq => BinOp::Sub,
                        AssignOp::MulEq => BinOp::Mul,
                        AssignOp::DivEq => BinOp::Div,
                        AssignOp::ModEq => BinOp::Mod,
                        AssignOp::ShlEq => BinOp::Shl,
                        AssignOp::ShrEq => BinOp::Shr,
                        AssignOp::AndEq => BinOp::BitAnd,
                        AssignOp::XorEq => BinOp::BitXor,
                        AssignOp::OrEq => BinOp::BitOr,
                        AssignOp::Eq => unreachable!(),
                    };
                    let (v, _) = self.emit_binary_op(bin, cur, &lty, rval, &rty)?;
                    self.truncate_for_type(v, &lty)
                };
                self.store_typed(addr, result, &lty);
                Ok((result, lty))
            }
            ExprKind::Ternary {
                cond,
                then_e,
                else_e,
            } => {
                let (cval, _) = self.emit_expr(cond)?;
                let cbool = self.emit_to_bool(cval);
                let then_lbl = self.asm.label();
                let else_lbl = self.asm.label();
                let res_reg = self.asm.alloc_register(ValueType::I64);
                let join_lbl = self.asm.block(&[res_reg]);

                self.asm.br(cbool, then_lbl, else_lbl);

                self.asm.place(then_lbl).expect("place ternary then");
                let (tv, tty) = self.emit_expr(then_e)?;
                self.asm.jmp(join_lbl.with_args(&[tv]));

                self.asm.place(else_lbl).expect("place ternary else");
                let (ev, _) = self.emit_expr(else_e)?;
                self.asm.jmp(join_lbl.with_args(&[ev]));

                self.asm.place(join_lbl).expect("place ternary join");
                Ok((res_reg, tty))
            }
            ExprKind::Binary {
                op: BinOp::Comma,
                lhs,
                rhs,
            } => {
                let _ = self.emit_expr(lhs)?;
                self.emit_expr(rhs)
            }
            ExprKind::Binary {
                op: BinOp::LogAnd,
                lhs,
                rhs,
            } => {
                let (lv, _) = self.emit_expr(lhs)?;
                let lb = self.emit_to_bool(lv);
                let rhs_lbl = self.asm.label();
                let false_lbl = self.asm.label();
                let res_reg = self.asm.alloc_register(ValueType::I64);
                let join_lbl = self.asm.block(&[res_reg]);

                self.asm.br(lb, rhs_lbl, false_lbl);

                self.asm.place(rhs_lbl).expect("place && rhs");
                let (rv, _) = self.emit_expr(rhs)?;
                let rb = self.emit_to_bool(rv);
                let r_i64 = self.bool_to_i64(rb);
                self.asm.jmp(join_lbl.with_args(&[r_i64]));

                self.asm.place(false_lbl).expect("place && false");
                self.asm.jmp(join_lbl.with_args(&[self.r_zero]));

                self.asm.place(join_lbl).expect("place && join");
                Ok((res_reg, CType::Int { signed: true }))
            }
            ExprKind::Binary {
                op: BinOp::LogOr,
                lhs,
                rhs,
            } => {
                let (lv, _) = self.emit_expr(lhs)?;
                let lb = self.emit_to_bool(lv);
                let true_lbl = self.asm.label();
                let rhs_lbl = self.asm.label();
                let res_reg = self.asm.alloc_register(ValueType::I64);
                let join_lbl = self.asm.block(&[res_reg]);

                self.asm.br(lb, true_lbl, rhs_lbl);

                self.asm.place(true_lbl).expect("place || true");
                self.asm.jmp(join_lbl.with_args(&[self.r_one]));

                self.asm.place(rhs_lbl).expect("place || rhs");
                let (rv, _) = self.emit_expr(rhs)?;
                let rb = self.emit_to_bool(rv);
                let r_i64 = self.bool_to_i64(rb);
                self.asm.jmp(join_lbl.with_args(&[r_i64]));

                self.asm.place(join_lbl).expect("place || join");
                Ok((res_reg, CType::Int { signed: true }))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let (lv, lty) = self.emit_expr(lhs)?;
                let (rv, rty) = self.emit_expr(rhs)?;
                self.emit_binary_op(*op, lv, &lty, rv, &rty)
            }
            ExprKind::Call { callee, args } => self.emit_call(callee, args, &expr.range),
            ExprKind::IndirectCall { callee, args } => {
                let sym = match &callee.kind {
                    ExprKind::Unary {
                        op: UnaryOp::Deref,
                        operand,
                    } => match &operand.kind {
                        ExprKind::Ident(name) => name.clone(),
                        _ => "c.indirect_call".to_string(),
                    },
                    ExprKind::Ident(name) => name.clone(),
                    _ => "c.indirect_call".to_string(),
                };
                let mut arg_regs = Vec::with_capacity(args.len());
                for a in args {
                    let (r, _) = self.emit_expr(a)?;
                    arg_regs.push(r);
                }
                let sig_id = self.intern_external_call(&sym, arg_regs.len());
                let res = self.host_i64(sig_id, &arg_regs);
                Ok((res, CType::Int { signed: true }))
            }
        }
    }

    fn emit_binary_op(
        &mut self,
        op: BinOp,
        lv: Reg,
        lty: &CType,
        rv: Reg,
        rty: &CType,
    ) -> Result<(Reg, CType), CompileError> {
        // Pointer arithmetic scaling (ANSI C89 §3.3.6)
        match op {
            BinOp::Add => {
                if let Some(elem) = lty.deref() {
                    let sz = self.types.size_of(elem) as i64;
                    let scaled = self.scale_i64(rv, sz);
                    let dst = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_add(dst, lv, scaled);
                    return Ok((dst, lty.clone()));
                }
                if let Some(elem) = rty.deref() {
                    let sz = self.types.size_of(elem) as i64;
                    let scaled = self.scale_i64(lv, sz);
                    let dst = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_add(dst, scaled, rv);
                    return Ok((dst, rty.clone()));
                }
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_add(dst, lv, rv);
                return Ok((dst, common_int_type(lty, rty)));
            }
            BinOp::Sub => {
                if let (Some(le), Some(_)) = (lty.deref(), rty.deref()) {
                    let diff = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_sub(diff, lv, rv);
                    let sz = self.types.size_of(le) as i64;
                    if sz > 1 {
                        let r_sz = self.const_i64(sz);
                        let dst = self.asm.alloc_register(ValueType::I64);
                        self.asm.i64_div(dst, diff, r_sz);
                        return Ok((dst, CType::Long { signed: true }));
                    }
                    return Ok((diff, CType::Long { signed: true }));
                }
                if let Some(elem) = lty.deref() {
                    let sz = self.types.size_of(elem) as i64;
                    let scaled = self.scale_i64(rv, sz);
                    let dst = self.asm.alloc_register(ValueType::I64);
                    self.asm.i64_sub(dst, lv, scaled);
                    return Ok((dst, lty.clone()));
                }
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(dst, lv, rv);
                return Ok((dst, common_int_type(lty, rty)));
            }
            _ => {}
        }

        let unsigned = lty.is_unsigned() || rty.is_unsigned();
        let res_ty = common_int_type(lty, rty);

        match op {
            BinOp::Mul => {
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_mul(dst, lv, rv);
                Ok((dst, res_ty))
            }
            BinOp::Div | BinOp::Mod => {
                // Guard against division by zero with a clean VM trap.
                let is_zero = self.asm.alloc_register(ValueType::Bool);
                let trap_lbl = self.asm.label();
                let ok_lbl = self.asm.label();
                self.asm.i64_eq(is_zero, rv, self.r_zero);
                self.asm.br(is_zero, trap_lbl, ok_lbl);
                self.asm.place(trap_lbl).expect("place div0 trap");
                self.asm.trap(TRAP_DIV_ZERO);
                self.asm.place(ok_lbl).expect("place div ok");

                let dst = self.asm.alloc_register(ValueType::I64);
                if unsigned {
                    let ul = self.asm.alloc_register(ValueType::U64);
                    let ur = self.asm.alloc_register(ValueType::U64);
                    let ures = self.asm.alloc_register(ValueType::U64);
                    self.asm.i64_to_u64(ul, lv);
                    self.asm.i64_to_u64(ur, rv);
                    if op == BinOp::Div {
                        self.asm.u64_div(ures, ul, ur);
                    } else {
                        self.asm.u64_rem(ures, ul, ur);
                    }
                    self.asm.u64_to_i64(dst, ures);
                } else if op == BinOp::Div {
                    self.asm.i64_div(dst, lv, rv);
                } else {
                    self.asm.i64_rem(dst, lv, rv);
                }
                Ok((dst, res_ty))
            }
            BinOp::Shl => {
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_shl(dst, lv, rv);
                Ok((dst, res_ty))
            }
            BinOp::Shr => {
                let dst = self.asm.alloc_register(ValueType::I64);
                if unsigned {
                    let ul = self.asm.alloc_register(ValueType::U64);
                    let ur = self.asm.alloc_register(ValueType::U64);
                    let ures = self.asm.alloc_register(ValueType::U64);
                    self.asm.i64_to_u64(ul, lv);
                    self.asm.i64_to_u64(ur, rv);
                    self.asm.u64_shr(ures, ul, ur);
                    self.asm.u64_to_i64(dst, ures);
                } else {
                    self.asm.i64_shr(dst, lv, rv);
                }
                Ok((dst, res_ty))
            }
            BinOp::BitAnd => {
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_and(dst, lv, rv);
                Ok((dst, res_ty))
            }
            BinOp::BitXor => {
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_xor(dst, lv, rv);
                Ok((dst, res_ty))
            }
            BinOp::BitOr => {
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_or(dst, lv, rv);
                Ok((dst, res_ty))
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let b = self.asm.alloc_register(ValueType::Bool);
                if unsigned && !matches!(op, BinOp::Eq | BinOp::Ne) {
                    let ul = self.asm.alloc_register(ValueType::U64);
                    let ur = self.asm.alloc_register(ValueType::U64);
                    self.asm.i64_to_u64(ul, lv);
                    self.asm.i64_to_u64(ur, rv);
                    match op {
                        BinOp::Lt => {
                            self.asm.u64_lt(b, ul, ur);
                        }
                        BinOp::Le => {
                            self.asm.u64_le(b, ul, ur);
                        }
                        BinOp::Gt => {
                            self.asm.u64_gt(b, ul, ur);
                        }
                        BinOp::Ge => {
                            self.asm.u64_ge(b, ul, ur);
                        }
                        _ => unreachable!(),
                    }
                } else {
                    match op {
                        BinOp::Eq => {
                            self.asm.i64_eq(b, lv, rv);
                        }
                        BinOp::Ne => {
                            let eq = self.asm.alloc_register(ValueType::Bool);
                            self.asm.i64_eq(eq, lv, rv);
                            self.asm.bool_not(b, eq);
                        }
                        BinOp::Lt => {
                            self.asm.i64_lt(b, lv, rv);
                        }
                        BinOp::Le => {
                            self.asm.i64_le(b, lv, rv);
                        }
                        BinOp::Gt => {
                            self.asm.i64_gt(b, lv, rv);
                        }
                        BinOp::Ge => {
                            self.asm.i64_ge(b, lv, rv);
                        }
                        _ => unreachable!(),
                    }
                }
                let res = self.bool_to_i64(b);
                Ok((res, CType::Int { signed: true }))
            }
            _ => unreachable!("handled above"),
        }
    }

    fn scale_i64(&mut self, val: Reg, scale: i64) -> Reg {
        if scale == 1 {
            val
        } else {
            let r_sc = self.const_i64(scale);
            let dst = self.asm.alloc_register(ValueType::I64);
            self.asm.i64_mul(dst, val, r_sc);
            dst
        }
    }

    fn emit_call(
        &mut self,
        callee: &str,
        args: &[Expr],
        range: &Range<usize>,
    ) -> Result<(Reg, CType), CompileError> {
        let mut arg_regs = Vec::with_capacity(args.len());
        for a in args {
            let (r, _) = self.emit_expr(a)?;
            arg_regs.push(r);
        }

        // User-defined function takes precedence over standard library builtins.
        // Always emits a direct bytecode `call fN`; if a K&R-style call passes fewer
        // or more arguments than declared, pad with 0 or drop extras after evaluation.
        if let Some(info) = self.funcs.get(callee).cloned() {
            let mut call_args = arg_regs;
            call_args.resize(info.params.len(), self.r_zero);
            let dst = self.asm.alloc_register(ValueType::I64);
            self.asm
                .call(Reg::EFFECT, info.fid, Reg::EFFECT, &call_args, &[dst]);
            return Ok((dst, info.ret));
        }

        // Built-in ANSI C89 standard library functions (<stdio.h>, <stdlib.h>, <string.h>)
        match callee {
            "printf" => {
                if arg_regs.is_empty() {
                    let sig_id = self.intern_external_call("printf", 0);
                    let res = self.host_i64(sig_id, &[]);
                    return Ok((res, CType::Int { signed: true }));
                }
                for &r in &arg_regs[1..] {
                    self.host_void(self.imports.printf_arg, &[r]);
                }
                let res = self.host_i64(self.imports.printf_flush, &[arg_regs[0]]);
                Ok((res, CType::Int { signed: true }))
            }
            "putchar" => {
                expect_arity(callee, &arg_regs, 1, range)?;
                let res = self.host_i64(self.imports.putchar, &[arg_regs[0]]);
                Ok((res, CType::Int { signed: true }))
            }
            "getchar" => {
                expect_arity(callee, &arg_regs, 0, range)?;
                let res = self.host_i64(self.imports.getchar, &[]);
                Ok((res, CType::Int { signed: true }))
            }
            "puts" => {
                expect_arity(callee, &arg_regs, 1, range)?;
                let res = self.host_i64(self.imports.puts, &[arg_regs[0]]);
                Ok((res, CType::Int { signed: true }))
            }
            "malloc" => {
                expect_arity(callee, &arg_regs, 1, range)?;
                let res = self.host_i64(self.imports.malloc, &[arg_regs[0]]);
                Ok((res, CType::Ptr(Box::new(CType::Void))))
            }
            "calloc" => {
                expect_arity(callee, &arg_regs, 2, range)?;
                let res = self.host_i64(self.imports.calloc, &[arg_regs[0], arg_regs[1]]);
                Ok((res, CType::Ptr(Box::new(CType::Void))))
            }
            "free" => {
                expect_arity(callee, &arg_regs, 1, range)?;
                self.host_void(self.imports.free, &[arg_regs[0]]);
                Ok((self.r_zero, CType::Void))
            }
            "memcpy" => {
                expect_arity(callee, &arg_regs, 3, range)?;
                let res = self.host_i64(
                    self.imports.memcpy,
                    &[arg_regs[0], arg_regs[1], arg_regs[2]],
                );
                Ok((res, CType::Ptr(Box::new(CType::Void))))
            }
            "memset" => {
                expect_arity(callee, &arg_regs, 3, range)?;
                let res = self.host_i64(
                    self.imports.memset,
                    &[arg_regs[0], arg_regs[1], arg_regs[2]],
                );
                Ok((res, CType::Ptr(Box::new(CType::Void))))
            }
            "strlen" => {
                expect_arity(callee, &arg_regs, 1, range)?;
                let res = self.host_i64(self.imports.strlen, &[arg_regs[0]]);
                Ok((res, CType::Long { signed: false }))
            }
            "strcmp" => {
                expect_arity(callee, &arg_regs, 2, range)?;
                let res = self.host_i64(self.imports.strcmp, &[arg_regs[0], arg_regs[1]]);
                Ok((res, CType::Int { signed: true }))
            }
            "strcpy" => {
                expect_arity(callee, &arg_regs, 2, range)?;
                let res = self.host_i64(self.imports.strcpy, &[arg_regs[0], arg_regs[1]]);
                Ok((res, CType::Ptr(Box::new(CType::Char { signed: true }))))
            }
            "abs" => {
                expect_arity(callee, &arg_regs, 1, range)?;
                let neg = self.asm.alloc_register(ValueType::I64);
                let is_neg = self.asm.alloc_register(ValueType::Bool);
                let dst = self.asm.alloc_register(ValueType::I64);
                self.asm.i64_sub(neg, self.r_zero, arg_regs[0]);
                self.asm.i64_lt(is_neg, arg_regs[0], self.r_zero);
                self.asm.select(dst, is_neg, neg, arg_regs[0]);
                Ok((dst, CType::Int { signed: true }))
            }
            "exit" => {
                expect_arity(callee, &arg_regs, 1, range)?;
                self.host_void(self.imports.exit, &[arg_regs[0]]);
                self.asm.trap(TRAP_EXIT);
                self.terminated = true;
                Ok((self.r_zero, CType::Void))
            }
            _ => {
                let sig_id = self.intern_external_call(callee, arg_regs.len());
                let res = self.host_i64(sig_id, &arg_regs);
                Ok((res, CType::Int { signed: true }))
            }
        }
    }
}

fn expect_arity(
    name: &str,
    args: &[Reg],
    expected: usize,
    range: &Range<usize>,
) -> Result<(), CompileError> {
    if args.len() != expected {
        return Err(CompileError {
            message: format!(
                "`{name}` expects {expected} argument(s), got {}",
                args.len()
            ),
            range: Some(range.clone()),
        });
    }
    Ok(())
}

fn common_int_type(a: &CType, b: &CType) -> CType {
    if a.is_unsigned() || b.is_unsigned() {
        CType::Long { signed: false }
    } else if matches!(a, CType::Long { .. }) || matches!(b, CType::Long { .. }) {
        CType::Long { signed: true }
    } else {
        CType::Int { signed: true }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_function(
    fd: &FuncDef,
    info: &FuncInfo,
    types: &TypeEnv,
    globals: &HashMap<String, GlobalInfo>,
    funcs: &HashMap<String, FuncInfo>,
    static_data: &mut StaticDataBuilder,
    builder: &mut ProgramBuilder,
    external_map: &mut HashMap<(String, usize), HostSigId>,
    external_imports: &mut Vec<ExternalImport>,
    imports: HostImports,
) -> Result<(Asm, SpanMappings), CompileError> {
    let (frame_size, param_slots) = collect_frame_size(fd, types)?;

    let mut asm = Asm::new();
    let mut reg_types = vec![ValueType::Unit];
    for _ in 0..info.params.len() {
        reg_types.push(ValueType::I64);
    }
    asm.set_register_types(reg_types);

    let r_zero = asm.alloc_register(ValueType::I64);
    let r_one = asm.alloc_register(ValueType::I64);
    asm.const_i64(r_zero, 0);
    asm.const_i64(r_one, 1);

    let frame_base = if frame_size > 0 {
        let r_sz = asm.alloc_register(ValueType::I64);
        asm.const_i64(r_sz, frame_size as i64);
        let fb = asm.alloc_register(ValueType::I64);
        asm.host_call_sig_id(Reg::EFFECT, imports.frame_push, Reg::EFFECT, &[r_sz], &[fb]);
        fb
    } else {
        r_zero
    };

    let mut next_local_off = 0usize;
    let mut param_scope = HashMap::new();
    for (i, (pname, off, pty)) in param_slots.iter().enumerate() {
        let sz = types.size_of(pty);
        next_local_off = (*off as usize) + sz;
        param_scope.insert(
            pname.clone(),
            LocalInfo {
                offset: *off,
                ty: pty.clone(),
            },
        );
        // Spill incoming register parameter into its stack slot so `&param` and assignments work uniformly.
        let param_reg = Reg((i + 1) as u32);
        let slot_addr = if *off == 0 {
            frame_base
        } else {
            let r_off = asm.alloc_register(ValueType::I64);
            asm.const_i64(r_off, *off);
            let a = asm.alloc_register(ValueType::I64);
            asm.i64_add(a, frame_base, r_off);
            a
        };
        let store_sig = match pty {
            CType::Char { .. } => imports.store8,
            CType::Short { .. } => imports.store16,
            CType::Int { .. } => imports.store32,
            _ => imports.store64,
        };
        asm.host_call_sig_id(
            Reg::EFFECT,
            store_sig,
            Reg::EFFECT,
            &[slot_addr, param_reg],
            &[],
        );
    }

    let mut em = FnEmitter {
        asm,
        types,
        globals,
        funcs,
        static_data,
        builder,
        external_map,
        external_imports,
        imports,
        frame_base,
        frame_size,
        next_local_off,
        scopes: vec![param_scope],
        continue_stack: Vec::new(),
        break_stack: Vec::new(),
        goto_labels: HashMap::new(),
        r_zero,
        r_one,
        ranges: Vec::new(),
        terminated: false,
    };

    em.emit_block(&fd.body)?;
    if !em.terminated {
        em.emit_return(em.r_zero);
    }

    Ok((em.asm, em.ranges))
}
