//! Host heap, lexical environment frames, and R7RS-small standard primitives for
//! executing compiled `tiny_scheme` tapes on `execution_tape::vm::Vm`.

use crate::compiler::{
    CLOSURE_TARGET, CompiledScheme, DISPATCH_APPLY_BUILTIN, DISPATCH_PRIMITIVE, MAKE_CLOSURE,
    SYM_APPEND2, SYM_BYTEVEC_FROM_LIST, SYM_CALL_DISPATCH, SYM_CHAR, SYM_CONS, SYM_ENV_BIND_PARAMS,
    SYM_ENV_DEFINE, SYM_ENV_LOOKUP, SYM_ENV_NEW, SYM_ENV_SET, SYM_FLOAT, SYM_INT, SYM_INTERN,
    SYM_LIST_TO_VEC, SYM_NUM_LIT, SYM_PRIM_APPLY, SYM_STR, SYM_UNPACK_APPLY, VAL_FALSE, VAL_NIL,
    VAL_TRUE, VAL_VOID,
};
use crate::num::{BigInt, BigRat, Real, SchemeNum, format_f64_r7rs, parse_number};
use execution_tape::host::{HostContext, HostError, HostSig, ValueRef};
use execution_tape::host_binding::HostFunctions;
use execution_tape::module::ValueType;
use execution_tape::trace::TraceMask;
use execution_tape::value::{FuncId, FuncRef, Value};
use execution_tape::vm::{Limits, TrapInfo, Vm};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub enum PortData {
    TextInput {
        buf: String,
        pos: usize,
        fold_case: bool,
    },
    TextOutput {
        buf: String,
        is_stdout: bool,
    },
    BinInput {
        buf: Vec<u8>,
        pos: usize,
    },
    BinOutput {
        buf: Vec<u8>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    General,
    Read,
    File,
}

#[derive(Debug, Clone)]
pub enum SchemeVal {
    Nil,
    Bool(bool),
    Char(char),
    Void,
    Int(i64),
    Float(f64),
    Num(SchemeNum),
    Str(String),
    Symbol(String),
    Pair(i64, i64),
    Vector(Vec<i64>),
    Bytevector(Vec<u8>),
    Values(Vec<i64>),
    Promise {
        done: bool,
        val: i64,
    },
    Record {
        tag: i64,
        fields: Vec<i64>,
    },
    Eof,
    Port {
        open: bool,
        data: PortData,
    },
    ErrorObj {
        kind: ErrorKind,
        message: String,
        irritants: i64,
    },
    Raised,
    Closure {
        /// Code in the VM that owns this heap. Use target.func for the local function id.
        target: FuncRef,
        env: i64,
    },
    Primitive(i64),
    ApplyBuiltin,
}

#[derive(Debug, Clone)]
struct EnvFrame {
    parent: Option<usize>,
    bindings: HashMap<i64, i64>,
}

const VAL_RAISED: i64 = 8;
const P_ADD: i64 = 1;
const P_SUB: i64 = 2;
const P_MUL: i64 = 3;
const P_DIV: i64 = 4;
const P_QUOTIENT: i64 = 5;
const P_REMAINDER: i64 = 6;
const P_MODULO: i64 = 7;
const P_NUM_EQ: i64 = 8;
const P_LT: i64 = 9;
const P_GT: i64 = 10;
const P_LE: i64 = 11;
const P_GE: i64 = 12;
const P_ZERO: i64 = 13;
const P_POS: i64 = 14;
const P_NEG: i64 = 15;
const P_EVEN: i64 = 16;
const P_ODD: i64 = 17;
const P_ABS: i64 = 18;
const P_MIN: i64 = 19;
const P_MAX: i64 = 20;
const P_NOT: i64 = 21;
const P_BOOL_P: i64 = 22;
const P_NULL_P: i64 = 23;
const P_PAIR_P: i64 = 24;
const P_LIST_P: i64 = 25;
const P_NUM_P: i64 = 26;
const P_INT_P: i64 = 27;
const P_REAL_P: i64 = 28;
const P_STR_P: i64 = 29;
const P_SYM_P: i64 = 30;
const P_VEC_P: i64 = 31;
const P_PROC_P: i64 = 32;
const P_EQ: i64 = 33;
const P_EQV: i64 = 34;
const P_EQUAL: i64 = 35;
const P_CONS: i64 = 36;
const P_CAR: i64 = 37;
const P_CDR: i64 = 38;
const P_SET_CAR: i64 = 39;
const P_SET_CDR: i64 = 40;
const P_CAAR: i64 = 41;
const P_CADR: i64 = 42;
const P_CDAR: i64 = 43;
const P_CDDR: i64 = 44;
const P_CADDR: i64 = 45;
const P_LIST: i64 = 46;
const P_LENGTH: i64 = 47;
const P_APPEND: i64 = 48;
const P_REVERSE: i64 = 49;
const P_LIST_REF: i64 = 50;
const P_LIST_TAIL: i64 = 51;
const P_ASSOC: i64 = 52;
const P_MEMBER: i64 = 53;
const P_VECTOR: i64 = 54;
const P_MAKE_VECTOR: i64 = 55;
const P_VEC_LEN: i64 = 56;
const P_VEC_REF: i64 = 57;
const P_VEC_SET: i64 = 58;
const P_VEC_TO_LIST: i64 = 59;
const P_LIST_TO_VEC: i64 = 60;
const P_STR_LEN: i64 = 61;
const P_STR_APPEND: i64 = 62;
const P_NUM_TO_STR: i64 = 63;
const P_STR_TO_NUM: i64 = 64;
const P_SYM_TO_STR: i64 = 65;
const P_STR_TO_SYM: i64 = 66;
const P_DISPLAY: i64 = 67;
const P_WRITE: i64 = 68;
const P_NEWLINE: i64 = 69;
const P_BOOL_EQ: i64 = 70;
const P_SYM_EQ: i64 = 71;
const P_STR_EQ: i64 = 72;
const P_STR_CI_EQ: i64 = 73;
const P_MEMQ: i64 = 74;
const P_MEMV: i64 = 75;
const P_ASSQ: i64 = 76;
const P_ASSV: i64 = 77;
const P_MAKE_LIST: i64 = 78;
const P_LIST_SET: i64 = 79;
const P_LIST_COPY: i64 = 80;
const P_EXACT_P: i64 = 81;
const P_INEXACT_P: i64 = 82;
const P_EXACT: i64 = 83;
const P_INEXACT: i64 = 84;
const P_FLOOR: i64 = 85;
const P_CEILING: i64 = 86;
const P_TRUNCATE: i64 = 87;
const P_ROUND: i64 = 88;
const P_SQRT: i64 = 89;
const P_EXPT: i64 = 90;
const P_GCD: i64 = 91;
const P_LCM: i64 = 92;
const P_VEC_COPY: i64 = 93;
const P_VEC_COPY_BANG: i64 = 94;
const P_VEC_FILL: i64 = 95;
const P_VEC_APPEND: i64 = 96;
const P_VALUES: i64 = 97;
const P_STRING_COPY: i64 = 98;
const P_SUBSTRING: i64 = 99;
// 6.6 Characters
const P_CHAR_P: i64 = 100;
const P_CHAR_EQ: i64 = 101;
const P_CHAR_LT: i64 = 102;
const P_CHAR_GT: i64 = 103;
const P_CHAR_LE: i64 = 104;
const P_CHAR_GE: i64 = 105;
const P_CHAR_CI_EQ: i64 = 106;
const P_CHAR_CI_LT: i64 = 107;
const P_CHAR_CI_GT: i64 = 108;
const P_CHAR_CI_LE: i64 = 109;
const P_CHAR_CI_GE: i64 = 110;
const P_CHAR_ALPHA_P: i64 = 111;
const P_CHAR_NUM_P: i64 = 112;
const P_CHAR_WS_P: i64 = 113;
const P_CHAR_UPPER_P: i64 = 114;
const P_CHAR_LOWER_P: i64 = 115;
const P_DIGIT_VALUE: i64 = 116;
const P_CHAR_TO_INT: i64 = 117;
const P_INT_TO_CHAR: i64 = 118;
const P_CHAR_UPCASE: i64 = 119;
const P_CHAR_DOWNCASE: i64 = 120;
const P_CHAR_FOLDCASE: i64 = 121;
// 6.7 Strings (remaining)
const P_MAKE_STRING: i64 = 122;
const P_STRING: i64 = 123;
const P_STRING_REF: i64 = 124;
const P_STRING_SET: i64 = 125;
const P_STR_LT: i64 = 126;
const P_STR_GT: i64 = 127;
const P_STR_LE: i64 = 128;
const P_STR_GE: i64 = 129;
const P_STR_CI_LT: i64 = 130;
const P_STR_CI_GT: i64 = 131;
const P_STR_CI_LE: i64 = 132;
const P_STR_CI_GE: i64 = 133;
const P_STR_UPCASE: i64 = 134;
const P_STR_DOWNCASE: i64 = 135;
const P_STR_FOLDCASE: i64 = 136;
const P_STR_TO_LIST: i64 = 137;
const P_LIST_TO_STR: i64 = 138;
const P_STR_FILL: i64 = 139;
const P_STR_COPY_BANG: i64 = 140;
const P_STR_TO_VEC: i64 = 141;
const P_VEC_TO_STR: i64 = 142;
// 6.9 Bytevectors
const P_BV_P: i64 = 143;
const P_MAKE_BV: i64 = 144;
const P_BV: i64 = 145;
const P_BV_LEN: i64 = 146;
const P_BV_REF: i64 = 147;
const P_BV_SET: i64 = 148;
const P_BV_COPY: i64 = 149;
const P_BV_COPY_BANG: i64 = 150;
const P_BV_APPEND: i64 = 151;
const P_UTF8_TO_STR: i64 = 152;
const P_STR_TO_UTF8: i64 = 153;
// 6.2 Extra math
const P_SQUARE: i64 = 154;
const P_EXP: i64 = 155;
const P_LOG: i64 = 156;
const P_SIN: i64 = 157;
const P_COS: i64 = 158;
const P_TAN: i64 = 159;
const P_ASIN: i64 = 160;
const P_ACOS: i64 = 161;
const P_ATAN: i64 = 162;
const P_UNPACK_VALUES: i64 = 163;
const P_MAKE_PROMISE_BOX: i64 = 164;
const P_PROMISE_P: i64 = 165;
const P_PROMISE_DONE_P: i64 = 166;
const P_PROMISE_VAL: i64 = 167;
const P_PROMISE_SET: i64 = 168;
const P_MAKE_RECORD: i64 = 169;
const P_RECORD_P: i64 = 170;
const P_RECORD_REF: i64 = 171;
const P_RECORD_SET: i64 = 172;
const P_ERROR: i64 = 173;
const P_WRITE_SIMPLE: i64 = 174;
const P_WRITE_SHARED: i64 = 175;
const P_PORT_P: i64 = 176;
const P_INPUT_PORT_P: i64 = 177;
const P_OUTPUT_PORT_P: i64 = 178;
const P_TEXTUAL_PORT_P: i64 = 179;
const P_BINARY_PORT_P: i64 = 180;
const P_INPUT_PORT_OPEN_P: i64 = 181;
const P_OUTPUT_PORT_OPEN_P: i64 = 182;
const P_CUR_IN_PORT: i64 = 183;
const P_CUR_OUT_PORT: i64 = 184;
const P_CUR_ERR_PORT: i64 = 185;
const P_OPEN_IN_STR: i64 = 186;
const P_OPEN_OUT_STR: i64 = 187;
const P_GET_OUT_STR: i64 = 188;
const P_OPEN_IN_BV: i64 = 189;
const P_OPEN_OUT_BV: i64 = 190;
const P_GET_OUT_BV: i64 = 191;
const P_CLOSE_PORT: i64 = 192;
const P_EOF_OBJ: i64 = 193;
const P_EOF_OBJ_P: i64 = 194;
const P_CHAR_READY_P: i64 = 195;
const P_U8_READY_P: i64 = 196;
const P_READ: i64 = 197;
const P_READ_CHAR: i64 = 198;
const P_PEEK_CHAR: i64 = 199;
const P_READ_LINE: i64 = 200;
const P_READ_STRING: i64 = 201;
const P_WRITE_CHAR: i64 = 202;
const P_WRITE_STRING: i64 = 203;
const P_FLUSH_OUT: i64 = 204;
const P_READ_U8: i64 = 205;
const P_PEEK_U8: i64 = 206;
const P_READ_BV: i64 = 207;
const P_READ_BV_BANG: i64 = 208;
const P_WRITE_U8: i64 = 209;
const P_WRITE_BV: i64 = 210;
const P_GET_ENV_VAR: i64 = 211;
const P_GET_ENV_VARS: i64 = 212;
const P_COMMAND_LINE: i64 = 213;
const P_CURRENT_SECOND: i64 = 214;
const P_CURRENT_JIFFY: i64 = 215;
const P_JIFFIES_PER_SEC: i64 = 216;
const P_FEATURES: i64 = 217;
const P_FILE_EXISTS_P: i64 = 218;
const P_DELETE_FILE: i64 = 219;
const P_OPEN_IN_FILE: i64 = 220;
const P_ERROR_OBJ_P: i64 = 221;
const P_ERROR_OBJ_MSG: i64 = 222;
const P_ERROR_OBJ_IRR: i64 = 223;
const P_READ_ERR_P: i64 = 224;
const P_FILE_ERR_P: i64 = 225;
const P_EXN_ENTER: i64 = 226;
const P_EXN_LEAVE: i64 = 227;
const P_IS_RAISED: i64 = 228;
const P_TAKE_RAISED: i64 = 229;
const P_RAISE_RAW: i64 = 230;
// 6.2 Numeric Tower extras
const P_COMPLEX_P: i64 = 231;
const P_RATIONAL_P: i64 = 232;
const P_EXACT_INT_P: i64 = 233;
const P_FINITE_P: i64 = 234;
const P_INFINITE_P: i64 = 235;
const P_NAN_P: i64 = 236;
const P_NUMERATOR: i64 = 237;
const P_DENOMINATOR: i64 = 238;
const P_RATIONALIZE: i64 = 239;
const P_EXACT_ISQRT: i64 = 240;
const P_MAKE_RECT: i64 = 241;
const P_MAKE_POLAR: i64 = 242;
const P_REAL_PART: i64 = 243;
const P_IMAG_PART: i64 = 244;
const P_MAGNITUDE: i64 = 245;
const P_ANGLE: i64 = 246;
const P_FLOOR_DIV: i64 = 247;
const P_TRUNC_DIV: i64 = 248;
// 6.12 Environments & eval
const P_EVAL: i64 = 249;
const P_ENVIRONMENT: i64 = 250;

const STANDARD_PRIMITIVES: &[(&str, i64)] = &[
    ("+", P_ADD),
    ("-", P_SUB),
    ("*", P_MUL),
    ("/", P_DIV),
    ("quotient", P_QUOTIENT),
    ("remainder", P_REMAINDER),
    ("modulo", P_MODULO),
    ("=", P_NUM_EQ),
    ("<", P_LT),
    (">", P_GT),
    ("<=", P_LE),
    (">=", P_GE),
    ("zero?", P_ZERO),
    ("positive?", P_POS),
    ("negative?", P_NEG),
    ("even?", P_EVEN),
    ("odd?", P_ODD),
    ("abs", P_ABS),
    ("min", P_MIN),
    ("max", P_MAX),
    ("not", P_NOT),
    ("boolean?", P_BOOL_P),
    ("null?", P_NULL_P),
    ("pair?", P_PAIR_P),
    ("list?", P_LIST_P),
    ("number?", P_NUM_P),
    ("integer?", P_INT_P),
    ("real?", P_REAL_P),
    ("string?", P_STR_P),
    ("symbol?", P_SYM_P),
    ("vector?", P_VEC_P),
    ("procedure?", P_PROC_P),
    ("eq?", P_EQ),
    ("eqv?", P_EQV),
    ("equal?", P_EQUAL),
    ("cons", P_CONS),
    ("car", P_CAR),
    ("cdr", P_CDR),
    ("set-car!", P_SET_CAR),
    ("set-cdr!", P_SET_CDR),
    ("caar", P_CAAR),
    ("cadr", P_CADR),
    ("cdar", P_CDAR),
    ("cddr", P_CDDR),
    ("caddr", P_CADDR),
    ("list", P_LIST),
    ("length", P_LENGTH),
    ("append", P_APPEND),
    ("reverse", P_REVERSE),
    ("list-ref", P_LIST_REF),
    ("list-tail", P_LIST_TAIL),
    ("__assoc2", P_ASSOC),
    ("__member2", P_MEMBER),
    ("vector", P_VECTOR),
    ("make-vector", P_MAKE_VECTOR),
    ("vector-length", P_VEC_LEN),
    ("vector-ref", P_VEC_REF),
    ("vector-set!", P_VEC_SET),
    ("vector->list", P_VEC_TO_LIST),
    ("list->vector", P_LIST_TO_VEC),
    ("string-length", P_STR_LEN),
    ("string-append", P_STR_APPEND),
    ("number->string", P_NUM_TO_STR),
    ("string->number", P_STR_TO_NUM),
    ("symbol->string", P_SYM_TO_STR),
    ("string->symbol", P_STR_TO_SYM),
    ("display", P_DISPLAY),
    ("write", P_WRITE),
    ("newline", P_NEWLINE),
    ("boolean=?", P_BOOL_EQ),
    ("symbol=?", P_SYM_EQ),
    ("string=?", P_STR_EQ),
    ("string-ci=?", P_STR_CI_EQ),
    ("memq", P_MEMQ),
    ("memv", P_MEMV),
    ("assq", P_ASSQ),
    ("assv", P_ASSV),
    ("make-list", P_MAKE_LIST),
    ("list-set!", P_LIST_SET),
    ("list-copy", P_LIST_COPY),
    ("exact?", P_EXACT_P),
    ("inexact?", P_INEXACT_P),
    ("exact", P_EXACT),
    ("inexact", P_INEXACT),
    ("floor", P_FLOOR),
    ("ceiling", P_CEILING),
    ("truncate", P_TRUNCATE),
    ("round", P_ROUND),
    ("sqrt", P_SQRT),
    ("expt", P_EXPT),
    ("gcd", P_GCD),
    ("lcm", P_LCM),
    ("vector-copy", P_VEC_COPY),
    ("vector-copy!", P_VEC_COPY_BANG),
    ("vector-fill!", P_VEC_FILL),
    ("vector-append", P_VEC_APPEND),
    ("values", P_VALUES),
    ("string-copy", P_STRING_COPY),
    ("substring", P_SUBSTRING),
    ("char?", P_CHAR_P),
    ("char=?", P_CHAR_EQ),
    ("char<?", P_CHAR_LT),
    ("char>?", P_CHAR_GT),
    ("char<=?", P_CHAR_LE),
    ("char>=?", P_CHAR_GE),
    ("char-ci=?", P_CHAR_CI_EQ),
    ("char-ci<?", P_CHAR_CI_LT),
    ("char-ci>?", P_CHAR_CI_GT),
    ("char-ci<=?", P_CHAR_CI_LE),
    ("char-ci>=?", P_CHAR_CI_GE),
    ("char-alphabetic?", P_CHAR_ALPHA_P),
    ("char-numeric?", P_CHAR_NUM_P),
    ("char-whitespace?", P_CHAR_WS_P),
    ("char-upper-case?", P_CHAR_UPPER_P),
    ("char-lower-case?", P_CHAR_LOWER_P),
    ("digit-value", P_DIGIT_VALUE),
    ("char->integer", P_CHAR_TO_INT),
    ("integer->char", P_INT_TO_CHAR),
    ("char-upcase", P_CHAR_UPCASE),
    ("char-downcase", P_CHAR_DOWNCASE),
    ("char-foldcase", P_CHAR_FOLDCASE),
    ("make-string", P_MAKE_STRING),
    ("string", P_STRING),
    ("string-ref", P_STRING_REF),
    ("string-set!", P_STRING_SET),
    ("string<?", P_STR_LT),
    ("string>?", P_STR_GT),
    ("string<=?", P_STR_LE),
    ("string>=?", P_STR_GE),
    ("string-ci<?", P_STR_CI_LT),
    ("string-ci>?", P_STR_CI_GT),
    ("string-ci<=?", P_STR_CI_LE),
    ("string-ci>=?", P_STR_CI_GE),
    ("string-upcase", P_STR_UPCASE),
    ("string-downcase", P_STR_DOWNCASE),
    ("string-foldcase", P_STR_FOLDCASE),
    ("string->list", P_STR_TO_LIST),
    ("list->string", P_LIST_TO_STR),
    ("string-fill!", P_STR_FILL),
    ("string-copy!", P_STR_COPY_BANG),
    ("string->vector", P_STR_TO_VEC),
    ("vector->string", P_VEC_TO_STR),
    ("bytevector?", P_BV_P),
    ("make-bytevector", P_MAKE_BV),
    ("bytevector", P_BV),
    ("bytevector-length", P_BV_LEN),
    ("bytevector-u8-ref", P_BV_REF),
    ("bytevector-u8-set!", P_BV_SET),
    ("bytevector-copy", P_BV_COPY),
    ("bytevector-copy!", P_BV_COPY_BANG),
    ("bytevector-append", P_BV_APPEND),
    ("utf8->string", P_UTF8_TO_STR),
    ("string->utf8", P_STR_TO_UTF8),
    ("square", P_SQUARE),
    ("exp", P_EXP),
    ("log", P_LOG),
    ("sin", P_SIN),
    ("cos", P_COS),
    ("tan", P_TAN),
    ("asin", P_ASIN),
    ("acos", P_ACOS),
    ("atan", P_ATAN),
    ("__unpack-values", P_UNPACK_VALUES),
    ("__make-promise-box", P_MAKE_PROMISE_BOX),
    ("promise?", P_PROMISE_P),
    ("__promise-done?", P_PROMISE_DONE_P),
    ("__promise-val", P_PROMISE_VAL),
    ("__promise-set!", P_PROMISE_SET),
    ("__make-record", P_MAKE_RECORD),
    ("__record-is?", P_RECORD_P),
    ("__record-ref", P_RECORD_REF),
    ("__record-set!", P_RECORD_SET),
    ("error", P_ERROR),
    ("write-simple", P_WRITE_SIMPLE),
    ("write-shared", P_WRITE_SHARED),
    ("port?", P_PORT_P),
    ("input-port?", P_INPUT_PORT_P),
    ("output-port?", P_OUTPUT_PORT_P),
    ("textual-port?", P_TEXTUAL_PORT_P),
    ("binary-port?", P_BINARY_PORT_P),
    ("input-port-open?", P_INPUT_PORT_OPEN_P),
    ("output-port-open?", P_OUTPUT_PORT_OPEN_P),
    ("current-input-port", P_CUR_IN_PORT),
    ("current-output-port", P_CUR_OUT_PORT),
    ("current-error-port", P_CUR_ERR_PORT),
    ("open-input-string", P_OPEN_IN_STR),
    ("open-output-string", P_OPEN_OUT_STR),
    ("get-output-string", P_GET_OUT_STR),
    ("open-input-bytevector", P_OPEN_IN_BV),
    ("open-output-bytevector", P_OPEN_OUT_BV),
    ("get-output-bytevector", P_GET_OUT_BV),
    ("close-port", P_CLOSE_PORT),
    ("close-input-port", P_CLOSE_PORT),
    ("close-output-port", P_CLOSE_PORT),
    ("eof-object", P_EOF_OBJ),
    ("eof-object?", P_EOF_OBJ_P),
    ("char-ready?", P_CHAR_READY_P),
    ("u8-ready?", P_U8_READY_P),
    ("read", P_READ),
    ("read-char", P_READ_CHAR),
    ("peek-char", P_PEEK_CHAR),
    ("read-line", P_READ_LINE),
    ("read-string", P_READ_STRING),
    ("write-char", P_WRITE_CHAR),
    ("write-string", P_WRITE_STRING),
    ("flush-output-port", P_FLUSH_OUT),
    ("read-u8", P_READ_U8),
    ("peek-u8", P_PEEK_U8),
    ("read-bytevector", P_READ_BV),
    ("read-bytevector!", P_READ_BV_BANG),
    ("write-u8", P_WRITE_U8),
    ("write-bytevector", P_WRITE_BV),
    ("get-environment-variable", P_GET_ENV_VAR),
    ("get-environment-variables", P_GET_ENV_VARS),
    ("command-line", P_COMMAND_LINE),
    ("current-second", P_CURRENT_SECOND),
    ("current-jiffy", P_CURRENT_JIFFY),
    ("jiffies-per-second", P_JIFFIES_PER_SEC),
    ("features", P_FEATURES),
    ("file-exists?", P_FILE_EXISTS_P),
    ("delete-file", P_DELETE_FILE),
    ("open-input-file", P_OPEN_IN_FILE),
    ("error-object?", P_ERROR_OBJ_P),
    ("error-object-message", P_ERROR_OBJ_MSG),
    ("error-object-irritants", P_ERROR_OBJ_IRR),
    ("read-error?", P_READ_ERR_P),
    ("file-error?", P_FILE_ERR_P),
    ("__exn-enter", P_EXN_ENTER),
    ("__exn-leave", P_EXN_LEAVE),
    ("__raised?", P_IS_RAISED),
    ("__take-raised", P_TAKE_RAISED),
    ("__raise-raw", P_RAISE_RAW),
    ("complex?", P_COMPLEX_P),
    ("rational?", P_RATIONAL_P),
    ("exact-integer?", P_EXACT_INT_P),
    ("finite?", P_FINITE_P),
    ("infinite?", P_INFINITE_P),
    ("nan?", P_NAN_P),
    ("numerator", P_NUMERATOR),
    ("denominator", P_DENOMINATOR),
    ("rationalize", P_RATIONALIZE),
    ("exact-integer-sqrt", P_EXACT_ISQRT),
    ("make-rectangular", P_MAKE_RECT),
    ("make-polar", P_MAKE_POLAR),
    ("real-part", P_REAL_PART),
    ("imag-part", P_IMAG_PART),
    ("magnitude", P_MAGNITUDE),
    ("angle", P_ANGLE),
    ("floor/", P_FLOOR_DIV),
    ("truncate/", P_TRUNC_DIV),
    ("__eval-compiled", P_EVAL),
    ("environment", P_ENVIRONMENT),
    ("null-environment", P_ENVIRONMENT),
    ("scheme-report-environment", P_ENVIRONMENT),
];

/// Mutable heap, lexical environment arena, and output stream for a Scheme run.
pub struct SchemeHostState<W> {
    pub writer: W,
    heap: Vec<SchemeVal>,
    symbols: HashMap<String, i64>,
    envs: Vec<EnvFrame>,
    eof_handle: i64,
    stdin_port: i64,
    stdout_port: i64,
    stderr_port: i64,
    #[cfg(not(target_arch = "wasm32"))]
    start_instant: std::time::Instant,
    exn_depth: usize,
    raised_exn: Option<i64>,
}

impl<W> SchemeHostState<W> {
    pub fn new(writer: W) -> Self {
        let heap = vec![
            SchemeVal::Nil,
            SchemeVal::Bool(false),
            SchemeVal::Bool(true),
            SchemeVal::Void,
            SchemeVal::Eof,
            SchemeVal::Port {
                open: true,
                data: PortData::TextInput {
                    buf: String::new(),
                    pos: 0,
                    fold_case: false,
                },
            },
            SchemeVal::Port {
                open: true,
                data: PortData::TextOutput {
                    buf: String::new(),
                    is_stdout: true,
                },
            },
            SchemeVal::Port {
                open: true,
                data: PortData::TextOutput {
                    buf: String::new(),
                    is_stdout: true,
                },
            },
            SchemeVal::Raised,
        ];
        Self {
            writer,
            heap,
            symbols: HashMap::new(),
            envs: Vec::new(),
            eof_handle: 4,
            stdin_port: 5,
            stdout_port: 6,
            stderr_port: 7,
            #[cfg(not(target_arch = "wasm32"))]
            start_instant: std::time::Instant::now(),
            exn_depth: 0,
            raised_exn: None,
        }
    }

    pub fn alloc(&mut self, val: SchemeVal) -> i64 {
        let id = self.heap.len() as i64;
        self.heap.push(val);
        id
    }

    pub fn intern(&mut self, name: &str) -> i64 {
        if let Some(&h) = self.symbols.get(name) {
            return h;
        }
        let h = self.alloc(SchemeVal::Symbol(name.to_string()));
        self.symbols.insert(name.to_string(), h);
        h
    }

    pub fn get(&self, h: i64) -> Result<&SchemeVal, HostError> {
        if h < 0 {
            unreachable!("arena handles are non-negative");
        }
        self.heap.get(h as usize).ok_or(HostError::Failed)
    }

    fn new_root_env(&mut self) -> i64 {
        let mut bindings = HashMap::new();
        for &(name, pid) in STANDARD_PRIMITIVES {
            let sym = self.intern(name);
            let pval = self.alloc(SchemeVal::Primitive(pid));
            bindings.insert(sym, pval);
        }
        let apply_sym = self.intern("apply");
        let apply_val = self.alloc(SchemeVal::ApplyBuiltin);
        bindings.insert(apply_sym, apply_val);

        let idx = self.envs.len();
        self.envs.push(EnvFrame {
            parent: None,
            bindings,
        });
        idx as i64
    }

    pub fn format_val(&self, h: i64, quoted: bool) -> String {
        match self.heap.get(h as usize) {
            None => unreachable!("valid arena handle"),
            Some(SchemeVal::Nil) => "()".into(),
            Some(SchemeVal::Bool(true)) => "#t".into(),
            Some(SchemeVal::Bool(false)) => "#f".into(),
            Some(SchemeVal::Char(ch)) => {
                if quoted {
                    format!("#\\{ch}")
                } else {
                    ch.to_string()
                }
            }
            Some(SchemeVal::Bytevector(bytes)) => {
                let parts: Vec<String> = bytes.iter().map(u8::to_string).collect();
                format!("#u8({})", parts.join(" "))
            }
            Some(SchemeVal::Values(vals)) => {
                let parts: Vec<String> = vals.iter().map(|&v| self.format_val(v, quoted)).collect();
                format!("#<values:{}>", parts.join(" "))
            }
            Some(SchemeVal::Promise { .. }) => "#<promise>".into(),
            Some(SchemeVal::Record { tag, .. }) => format!("#<record:{tag}>"),
            Some(SchemeVal::Eof) => "#<eof>".into(),
            Some(SchemeVal::Port { .. }) => "#<port>".into(),
            Some(SchemeVal::ErrorObj { message, .. }) => format!("#<error:{message}>"),
            Some(SchemeVal::Raised) => "#<raised>".into(),
            Some(SchemeVal::Void) => "#<void>".into(),
            Some(SchemeVal::Int(n)) => n.to_string(),
            Some(SchemeVal::Float(f)) => format_f64_r7rs(*f),
            Some(SchemeVal::Num(n)) => format!("{n}"),
            Some(SchemeVal::Str(s)) => {
                if quoted {
                    format!("{s:?}")
                } else {
                    s.clone()
                }
            }
            Some(SchemeVal::Symbol(s)) => s.clone(),
            Some(SchemeVal::Closure { target, .. }) => format!("#<procedure:{}>", target.func.0),
            Some(SchemeVal::Primitive(pid)) => format!("#<primitive:{pid}>"),
            Some(SchemeVal::ApplyBuiltin) => "#<primitive:apply>".into(),
            Some(SchemeVal::Vector(elems)) => {
                let parts: Vec<String> = elems.iter().map(|&e| self.format_val(e, true)).collect();
                format!("#({})", parts.join(" "))
            }
            Some(SchemeVal::Pair(car, cdr)) => {
                let mut out = format!("({}", self.format_val(*car, quoted));
                let mut cur = *cdr;
                loop {
                    match self.heap.get(cur as usize) {
                        Some(SchemeVal::Nil) => {
                            out.push(')');
                            return out;
                        }
                        Some(SchemeVal::Pair(a, d)) => {
                            out.push(' ');
                            out.push_str(&self.format_val(*a, quoted));
                            cur = *d;
                        }
                        _ => {
                            out.push_str(" . ");
                            out.push_str(&self.format_val(cur, quoted));
                            out.push(')');
                            return out;
                        }
                    }
                }
            }
        }
    }

    /// R7RS-compliant `write` / `write-shared` / `write-simple` serializer:
    /// detects cycles (and shared pairs/vectors when `always_shared == true`)
    /// using `#0=...` / `#0#` datum labels and formats special symbols with `|...|`.
    pub fn format_write(&self, root: i64, always_shared: bool) -> String {
        use std::collections::{HashMap, HashSet};
        let mut counts: HashMap<i64, usize> = HashMap::new();
        let mut cyclic: HashSet<i64> = HashSet::new();
        let mut stack: HashSet<i64> = HashSet::new();
        fn scan<W>(
            s: &SchemeHostState<W>,
            h: i64,
            counts: &mut HashMap<i64, usize>,
            cyclic: &mut HashSet<i64>,
            stack: &mut HashSet<i64>,
        ) {
            if !matches!(
                s.heap.get(h as usize),
                Some(SchemeVal::Pair(_, _) | SchemeVal::Vector(_))
            ) {
                return;
            }
            let c = counts.entry(h).or_insert(0);
            *c += 1;
            if *c > 1 {
                if stack.contains(&h) {
                    cyclic.insert(h);
                }
                return;
            }
            stack.insert(h);
            match s.heap.get(h as usize) {
                Some(SchemeVal::Pair(a, d)) => {
                    scan(s, *a, counts, cyclic, stack);
                    scan(s, *d, counts, cyclic, stack);
                }
                Some(SchemeVal::Vector(elems)) => {
                    for &e in elems {
                        scan(s, e, counts, cyclic, stack);
                    }
                }
                _ => {}
            }
            stack.remove(&h);
        }
        scan(self, root, &mut counts, &mut cyclic, &mut stack);

        let mut labels: HashMap<i64, usize> = HashMap::new();
        let mut next_label = 0usize;
        let mut out = String::new();

        #[allow(clippy::too_many_arguments)]
        fn emit<W>(
            s: &SchemeHostState<W>,
            h: i64,
            always_shared: bool,
            counts: &HashMap<i64, usize>,
            cyclic: &HashSet<i64>,
            labels: &mut HashMap<i64, usize>,
            next_label: &mut usize,
            out: &mut String,
        ) {
            let needs_label = if always_shared {
                counts.get(&h).copied().unwrap_or(0) > 1
            } else {
                cyclic.contains(&h)
            };
            if needs_label {
                if let Some(&id) = labels.get(&h) {
                    out.push_str(&format!("#{id}#"));
                    return;
                }
                let id = *next_label;
                *next_label += 1;
                labels.insert(h, id);
                out.push_str(&format!("#{id}="));
            }
            match s.heap.get(h as usize) {
                Some(SchemeVal::Symbol(sym)) => out.push_str(&format_r7rs_symbol(sym)),
                Some(SchemeVal::Pair(a, d)) => {
                    out.push('(');
                    emit(
                        s,
                        *a,
                        always_shared,
                        counts,
                        cyclic,
                        labels,
                        next_label,
                        out,
                    );
                    let mut cur = *d;
                    loop {
                        let tail_labeled = if always_shared {
                            counts.get(&cur).copied().unwrap_or(0) > 1
                        } else {
                            cyclic.contains(&cur)
                        };
                        if tail_labeled {
                            out.push_str(" . ");
                            emit(
                                s,
                                cur,
                                always_shared,
                                counts,
                                cyclic,
                                labels,
                                next_label,
                                out,
                            );
                            out.push(')');
                            return;
                        }
                        match s.heap.get(cur as usize) {
                            Some(SchemeVal::Nil) => {
                                out.push(')');
                                return;
                            }
                            Some(SchemeVal::Pair(na, nd)) => {
                                out.push(' ');
                                emit(
                                    s,
                                    *na,
                                    always_shared,
                                    counts,
                                    cyclic,
                                    labels,
                                    next_label,
                                    out,
                                );
                                cur = *nd;
                            }
                            _ => {
                                out.push_str(" . ");
                                emit(
                                    s,
                                    cur,
                                    always_shared,
                                    counts,
                                    cyclic,
                                    labels,
                                    next_label,
                                    out,
                                );
                                out.push(')');
                                return;
                            }
                        }
                    }
                }
                Some(SchemeVal::Vector(elems)) => {
                    out.push_str("#(");
                    for (i, &e) in elems.iter().enumerate() {
                        if i > 0 {
                            out.push(' ');
                        }
                        emit(s, e, always_shared, counts, cyclic, labels, next_label, out);
                    }
                    out.push(')');
                }
                _ => out.push_str(&s.format_val(h, true)),
            }
        }
        emit(
            self,
            root,
            always_shared,
            &counts,
            &cyclic,
            &mut labels,
            &mut next_label,
            &mut out,
        );
        out
    }

    fn materialize_read_datum(
        &mut self,
        d: &crate::reader::ReadDatum,
        labels: &mut HashMap<u32, i64>,
    ) -> Result<i64, HostError> {
        use crate::reader::ReadDatum;
        match d {
            ReadDatum::Eof => Ok(self.eof_handle),
            ReadDatum::Nil => Ok(VAL_NIL),
            ReadDatum::Bool(b) => Ok(bval(*b)),
            ReadDatum::Char(c) => Ok(self.alloc(SchemeVal::Char(*c))),
            ReadDatum::Int(n) => Ok(self.alloc(SchemeVal::Int(*n))),
            ReadDatum::Float(f) => Ok(self.alloc(SchemeVal::Float(*f))),
            ReadDatum::Num(n) => Ok(self.alloc_num(n.clone())),
            ReadDatum::Str(s) => Ok(self.alloc(SchemeVal::Str(s.clone()))),
            ReadDatum::Symbol(s) => Ok(self.intern(s)),
            ReadDatum::Bytevector(b) => Ok(self.alloc(SchemeVal::Bytevector(b.clone()))),
            ReadDatum::Pair(a, d) => {
                let ha = self.materialize_read_datum(a, labels)?;
                let hd = self.materialize_read_datum(d, labels)?;
                Ok(self.alloc(SchemeVal::Pair(ha, hd)))
            }
            ReadDatum::Vector(elems) => {
                let mut hs = Vec::with_capacity(elems.len());
                for e in elems {
                    hs.push(self.materialize_read_datum(e, labels)?);
                }
                Ok(self.alloc(SchemeVal::Vector(hs)))
            }
            ReadDatum::LabelRef(id) => labels.get(id).copied().ok_or(HostError::Failed),
            ReadDatum::LabelDef(id, inner) => match inner.as_ref() {
                ReadDatum::Pair(a, d) => {
                    let placeholder = self.alloc(SchemeVal::Pair(VAL_NIL, VAL_NIL));
                    labels.insert(*id, placeholder);
                    let ha = self.materialize_read_datum(a, labels)?;
                    let hd = self.materialize_read_datum(d, labels)?;
                    if let Some(SchemeVal::Pair(ca, cd)) = self.heap.get_mut(placeholder as usize) {
                        *ca = ha;
                        *cd = hd;
                    }
                    Ok(placeholder)
                }
                ReadDatum::Vector(elems) => {
                    let placeholder = self.alloc(SchemeVal::Vector(Vec::new()));
                    labels.insert(*id, placeholder);
                    let mut hs = Vec::with_capacity(elems.len());
                    for e in elems {
                        hs.push(self.materialize_read_datum(e, labels)?);
                    }
                    if let Some(SchemeVal::Vector(slot)) = self.heap.get_mut(placeholder as usize) {
                        *slot = hs;
                    }
                    Ok(placeholder)
                }
                other => {
                    let h = self.materialize_read_datum(other, labels)?;
                    labels.insert(*id, h);
                    Ok(h)
                }
            },
        }
    }

    fn raise_value(&mut self, val: i64) -> Result<i64, HostError> {
        if self.exn_depth > 0 {
            self.raised_exn = Some(val);
            Ok(VAL_RAISED)
        } else {
            Err(HostError::Failed)
        }
    }

    fn raise_error(
        &mut self,
        kind: ErrorKind,
        message: String,
        irritants: i64,
    ) -> Result<i64, HostError> {
        let obj = self.alloc(SchemeVal::ErrorObj {
            kind,
            message,
            irritants,
        });
        self.raise_value(obj)
    }

    fn alloc_num(&mut self, n: SchemeNum) -> i64 {
        match n {
            SchemeNum::Real(Real::Exact(ref r)) if r.is_int() => {
                if let Some(i) = r.num.to_i64() {
                    return self.alloc(SchemeVal::Int(i));
                }
                self.alloc(SchemeVal::Num(n))
            }
            SchemeNum::Real(Real::Inexact(f)) => self.alloc(SchemeVal::Float(f)),
            other => self.alloc(SchemeVal::Num(other)),
        }
    }

    fn try_scheme_num(&self, h: i64) -> Option<SchemeNum> {
        match self.heap.get(h as usize)? {
            SchemeVal::Int(i) => Some(SchemeNum::from_i64(*i)),
            SchemeVal::Float(f) => Some(SchemeNum::from_f64(*f)),
            SchemeVal::Num(n) => Some(n.clone()),
            _ => None,
        }
    }

    fn as_scheme_num(&self, h: i64) -> Result<SchemeNum, HostError> {
        self.try_scheme_num(h).ok_or(HostError::Failed)
    }

    fn as_real_num(&self, h: i64) -> Result<Real, HostError> {
        match self.as_scheme_num(h)? {
            SchemeNum::Real(r) => Ok(r),
            SchemeNum::Complex(_, _) => Err(HostError::Failed),
        }
    }

    fn unpack_list(&self, mut list: i64) -> Result<Vec<i64>, HostError> {
        let mut out = Vec::new();
        loop {
            match self.get(list)? {
                SchemeVal::Nil => return Ok(out),
                SchemeVal::Pair(a, d) => {
                    out.push(*a);
                    list = *d;
                }
                _ => return Err(HostError::Failed),
            }
        }
    }

    fn pack_list(&mut self, items: &[i64], tail: i64) -> i64 {
        let mut acc = tail;
        for &it in items.iter().rev() {
            acc = self.alloc(SchemeVal::Pair(it, acc));
        }
        acc
    }

    fn as_int(&self, h: i64) -> Result<i64, HostError> {
        match self.get(h)? {
            SchemeVal::Int(n) => Ok(*n),
            _ => Err(HostError::Failed),
        }
    }

    fn eqv(&self, a: i64, b: i64) -> bool {
        if a == b {
            return true;
        }
        if let (Some(na), Some(nb)) = (self.try_scheme_num(a), self.try_scheme_num(b)) {
            return na.eqv(&nb);
        }
        match (self.heap.get(a as usize), self.heap.get(b as usize)) {
            (Some(SchemeVal::Char(x)), Some(SchemeVal::Char(y))) => x == y,
            _ => false,
        }
    }

    fn equal(&self, a: i64, b: i64) -> bool {
        if self.eqv(a, b) {
            return true;
        }
        match (self.heap.get(a as usize), self.heap.get(b as usize)) {
            (Some(SchemeVal::Str(x)), Some(SchemeVal::Str(y))) => x == y,
            (Some(SchemeVal::Bytevector(x)), Some(SchemeVal::Bytevector(y))) => x == y,
            (Some(SchemeVal::Pair(a1, d1)), Some(SchemeVal::Pair(a2, d2))) => {
                self.equal(*a1, *a2) && self.equal(*d1, *d2)
            }
            (Some(SchemeVal::Vector(v1)), Some(SchemeVal::Vector(v2))) => {
                v1.len() == v2.len() && v1.iter().zip(v2).all(|(&x, &y)| self.equal(x, y))
            }
            _ => false,
        }
    }

    fn car_of(&self, h: i64) -> Result<i64, HostError> {
        match self.get(h)? {
            SchemeVal::Pair(a, _) => Ok(*a),
            _ => Err(HostError::Failed),
        }
    }

    fn cdr_of(&self, h: i64) -> Result<i64, HostError> {
        match self.get(h)? {
            SchemeVal::Pair(_, d) => Ok(*d),
            _ => Err(HostError::Failed),
        }
    }
}

fn format_r7rs_symbol(sym: &str) -> String {
    let lower = sym.to_ascii_lowercase();
    let starts_numeric_or_peculiar = (sym.starts_with('+') || sym.starts_with('-'))
        && sym.len() > 1
        && (lower[1..].starts_with("inf.0")
            || lower[1..].starts_with("nan.0")
            || lower == "+i"
            || lower == "-i"
            || sym.as_bytes()[1].is_ascii_digit()
            || sym.as_bytes()[1] == b'.');
    let needs_pipes = sym.is_empty()
        || sym == "."
        || sym.starts_with('@')
        || starts_numeric_or_peculiar
        || sym.parse::<i64>().is_ok()
        || sym.parse::<f64>().is_ok()
        || sym.chars().any(|c| {
            c.is_whitespace()
                || matches!(
                    c,
                    '(' | ')' | '"' | ';' | '|' | '\\' | ',' | '\'' | '`' | '#'
                )
        });
    if !needs_pipes {
        return sym.to_string();
    }
    let mut out = String::with_capacity(sym.len() + 2);
    out.push('|');
    for ch in sym.chars() {
        match ch {
            '|' => out.push_str("\\|"),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
    out.push('|');
    out
}

fn bval(b: bool) -> i64 {
    if b { VAL_TRUE } else { VAL_FALSE }
}

fn h_num_lit<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Str(raw)] = args else {
        unreachable!("verified HostSig");
    };
    let num = parse_number(raw, 10).ok_or(HostError::Failed)?;
    rets[0] = Value::I64(s.alloc_num(num));
    Ok(0)
}

fn h_char<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(cp)] = args else {
        unreachable!("verified HostSig");
    };
    let ch = char::from_u32(*cp as u32).ok_or(HostError::Failed)?;
    rets[0] = Value::I64(s.alloc(SchemeVal::Char(ch)));
    Ok(0)
}

fn h_bytevec_from_list<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(lst)] = args else {
        unreachable!("verified HostSig");
    };
    let elems = s.unpack_list(*lst)?;
    let mut bytes = Vec::with_capacity(elems.len());
    for e in elems {
        let n = s.as_int(e)?;
        if !(0..=255).contains(&n) {
            return Err(HostError::Failed);
        }
        bytes.push(n as u8);
    }
    rets[0] = Value::I64(s.alloc(SchemeVal::Bytevector(bytes)));
    Ok(0)
}

fn h_intern<W>(
    s: &mut SchemeHostState<W>,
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
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(n)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(s.alloc(SchemeVal::Int(*n)));
    Ok(0)
}

fn h_float<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::F64(f)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(s.alloc(SchemeVal::Float(*f)));
    Ok(0)
}

fn h_str<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Str(txt)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(s.alloc(SchemeVal::Str((*txt).to_string())));
    Ok(0)
}

fn h_cons<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(a), ValueRef::I64(d)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(s.alloc(SchemeVal::Pair(*a, *d)));
    Ok(0)
}

fn h_append2<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(a), ValueRef::I64(b)] = args else {
        unreachable!("verified HostSig");
    };
    let xs = s.unpack_list(*a)?;
    rets[0] = Value::I64(s.pack_list(&xs, *b));
    Ok(0)
}

fn h_list_to_vec<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(lst)] = args else {
        unreachable!("verified HostSig");
    };
    let xs = s.unpack_list(*lst)?;
    rets[0] = Value::I64(s.alloc(SchemeVal::Vector(xs)));
    Ok(0)
}

fn h_env_new<W>(
    s: &mut SchemeHostState<W>,
    _: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    rets[0] = Value::I64(s.new_root_env());
    Ok(0)
}

fn h_env_define<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(env), ValueRef::I64(sym), ValueRef::I64(val)] = args else {
        unreachable!("verified HostSig");
    };
    let frame = s.envs.get_mut(*env as usize).ok_or(HostError::Failed)?;
    frame.bindings.insert(*sym, *val);
    Ok(0)
}

fn h_env_set<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    _: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(env), ValueRef::I64(sym), ValueRef::I64(val)] = args else {
        unreachable!("verified HostSig");
    };
    if *val == VAL_RAISED || s.raised_exn.is_some() {
        return Ok(0);
    }
    let mut cur = Some(*env as usize);
    while let Some(idx) = cur {
        let frame = s.envs.get_mut(idx).ok_or(HostError::Failed)?;
        if let Some(slot) = frame.bindings.get_mut(sym) {
            *slot = *val;
            return Ok(0);
        }
        cur = frame.parent;
    }
    Err(HostError::Failed)
}

fn h_env_lookup<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(env), ValueRef::I64(sym)] = args else {
        unreachable!("verified HostSig");
    };
    let mut cur = Some(*env as usize);
    while let Some(idx) = cur {
        let frame = s.envs.get(idx).ok_or(HostError::Failed)?;
        if let Some(&val) = frame.bindings.get(sym) {
            rets[0] = Value::I64(val);
            return Ok(0);
        }
        cur = frame.parent;
    }
    Err(HostError::Failed)
}

fn h_env_bind_params<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [
        ValueRef::I64(parent),
        ValueRef::I64(params_list),
        ValueRef::I64(rest_sym),
        ValueRef::I64(args_list),
    ] = args
    else {
        unreachable!("verified HostSig");
    };
    let params = s.unpack_list(*params_list)?;
    let vals = s.unpack_list(*args_list)?;
    let mut bindings = HashMap::new();
    if *rest_sym == VAL_NIL {
        if params.len() != vals.len() {
            return Err(HostError::Failed);
        }
        for (p, v) in params.into_iter().zip(vals) {
            bindings.insert(p, v);
        }
    } else {
        if vals.len() < params.len() {
            return Err(HostError::Failed);
        }
        for (p, &v) in params.iter().zip(vals.iter()) {
            bindings.insert(*p, v);
        }
        let rest_list = s.pack_list(&vals[params.len()..], VAL_NIL);
        bindings.insert(*rest_sym, rest_list);
    }
    let idx = s.envs.len();
    s.envs.push(EnvFrame {
        parent: Some(*parent as usize),
        bindings,
    });
    rets[0] = Value::I64(idx as i64);
    Ok(0)
}

fn h_make_closure<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::Func(fid), ValueRef::I64(env)] = args else {
        unreachable!("verified HostSig");
    };
    rets[0] = Value::I64(s.alloc(SchemeVal::Closure {
        target: *fid,
        env: *env,
    }));
    Ok(0)
}

fn h_closure_target<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(handle)] = args else {
        return Err(HostError::Failed);
    };
    let SchemeVal::Closure { target, .. } = *s.get(*handle)? else {
        return Err(HostError::Failed);
    };
    rets[0] = Value::Func(target);
    Ok(0)
}

fn h_call_dispatch<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(fn_val)] = args else {
        unreachable!("verified HostSig");
    };
    if *fn_val == VAL_RAISED {
        rets[0] = Value::I64(DISPATCH_PRIMITIVE);
        rets[1] = Value::I64(P_RAISE_RAW);
        return Ok(0);
    }
    match *s.get(*fn_val)? {
        SchemeVal::Closure { env, .. } => {
            rets[0] = Value::I64(0);
            rets[1] = Value::I64(env);
            Ok(0)
        }
        SchemeVal::Primitive(pid) => {
            rets[0] = Value::I64(DISPATCH_PRIMITIVE);
            rets[1] = Value::I64(pid);
            Ok(0)
        }
        SchemeVal::ApplyBuiltin => {
            rets[0] = Value::I64(DISPATCH_APPLY_BUILTIN);
            rets[1] = Value::I64(0);
            Ok(0)
        }
        _ => Err(HostError::Failed),
    }
}

/// Unpack `(apply proc arg1 ... argN tail-list)` into `(proc, flattened_args_list)`.
fn h_unpack_apply<W>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(arg_list)] = args else {
        unreachable!("verified HostSig");
    };
    if *arg_list == VAL_RAISED || s.raised_exn.is_some() {
        rets[0] = Value::I64(VAL_RAISED);
        rets[1] = Value::I64(VAL_NIL);
        return Ok(0);
    }
    let argv = s.unpack_list(*arg_list)?;
    if argv.len() < 2 {
        return Err(HostError::Failed);
    }
    let proc_val = argv[0];
    let tail_list = *argv.last().unwrap();
    // Validate tail_list is a proper list
    let _ = s.unpack_list(tail_list)?;
    let middle = &argv[1..argv.len() - 1];
    let flat = s.pack_list(middle, tail_list);
    rets[0] = Value::I64(proc_val);
    rets[1] = Value::I64(flat);
    Ok(0)
}

fn h_prim_apply<W: Write>(
    s: &mut SchemeHostState<W>,
    args: &[ValueRef<'_>],
    rets: &mut [Value],
    _: HostContext<'_, '_>,
) -> Result<u64, HostError> {
    let [ValueRef::I64(pid), ValueRef::I64(arg_list)] = args else {
        unreachable!("verified HostSig");
    };
    let argv = s.unpack_list(*arg_list)?;
    if !matches!(
        *pid,
        P_EXN_ENTER | P_EXN_LEAVE | P_IS_RAISED | P_TAKE_RAISED
    ) && (argv.contains(&VAL_RAISED) || s.raised_exn.is_some())
    {
        rets[0] = Value::I64(VAL_RAISED);
        return Ok(0);
    }
    let out = match *pid {
        P_ADD => {
            let mut acc = SchemeNum::from_i64(0);
            for &a in &argv {
                acc = acc.add(&s.as_scheme_num(a)?);
            }
            s.alloc_num(acc)
        }
        P_SUB => {
            if argv.is_empty() {
                return Err(HostError::Failed);
            }
            let first = s.as_scheme_num(argv[0])?;
            let res = if argv.len() == 1 {
                first.negate()
            } else {
                let mut acc = first;
                for &a in &argv[1..] {
                    acc = acc.sub(&s.as_scheme_num(a)?);
                }
                acc
            };
            s.alloc_num(res)
        }
        P_MUL => {
            let mut acc = SchemeNum::from_i64(1);
            for &a in &argv {
                acc = acc.mul(&s.as_scheme_num(a)?);
            }
            s.alloc_num(acc)
        }
        P_DIV => {
            if argv.is_empty() {
                return Err(HostError::Failed);
            }
            let first = s.as_scheme_num(argv[0])?;
            let res = if argv.len() == 1 {
                SchemeNum::from_i64(1)
                    .div(&first)
                    .ok_or(HostError::Failed)?
            } else {
                let mut acc = first;
                for &a in &argv[1..] {
                    let d = s.as_scheme_num(a)?;
                    acc = acc.div(&d).ok_or(HostError::Failed)?;
                }
                acc
            };
            s.alloc_num(res)
        }
        P_QUOTIENT | P_REMAINDER | P_MODULO => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let ra = s.as_real_num(*a)?;
            let rb = s.as_real_num(*b)?;
            if !ra.is_integer() || !rb.is_integer() || rb.is_zero() {
                return Err(HostError::Failed);
            }
            let inexact = ra.is_inexact() || rb.is_inexact();
            let ia = ra.to_exact().ok_or(HostError::Failed)?.num;
            let ib = rb.to_exact().ok_or(HostError::Failed)?.num;
            let (q, r) = ia.div_rem(&ib).ok_or(HostError::Failed)?;
            let ans = match *pid {
                P_QUOTIENT => q,
                P_REMAINDER => r,
                P_MODULO => {
                    if !r.is_zero() && (r.is_neg() != ib.is_neg()) {
                        r.add(&ib)
                    } else {
                        r
                    }
                }
                _ => unreachable!(),
            };
            if inexact {
                s.alloc(SchemeVal::Float(ans.to_f64()))
            } else {
                s.alloc_num(SchemeNum::from_rat(BigRat::from_int(ans)))
            }
        }
        P_NUM_EQ => {
            if argv.len() < 2 {
                return Err(HostError::Failed);
            }
            let mut prev = s.as_scheme_num(argv[0])?;
            let mut ok = true;
            for &a in &argv[1..] {
                let cur = s.as_scheme_num(a)?;
                if !prev.num_eq(&cur) {
                    ok = false;
                    break;
                }
                prev = cur;
            }
            bval(ok)
        }
        P_LT | P_GT | P_LE | P_GE => {
            if argv.len() < 2 {
                return Err(HostError::Failed);
            }
            let mut prev = s.as_real_num(argv[0])?;
            let mut ok = true;
            for &a in &argv[1..] {
                let cur = s.as_real_num(a)?;
                let step = match prev.cmp_real(&cur) {
                    None => false,
                    Some(ord) => match *pid {
                        P_LT => ord == Ordering::Less,
                        P_GT => ord == Ordering::Greater,
                        P_LE => ord != Ordering::Greater,
                        P_GE => ord != Ordering::Less,
                        _ => unreachable!(),
                    },
                };
                if !step {
                    ok = false;
                    break;
                }
                prev = cur;
            }
            bval(ok)
        }
        P_ZERO => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.as_scheme_num(*a)?.is_zero())
        }
        P_POS | P_NEG => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let r = s.as_real_num(*a)?;
            let ord = r.cmp_real(&Real::zero_exact());
            bval(match *pid {
                P_POS => ord == Some(Ordering::Greater),
                P_NEG => ord == Some(Ordering::Less),
                _ => unreachable!(),
            })
        }
        P_EVEN | P_ODD => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let r = s.as_real_num(*a)?;
            if !r.is_integer() {
                return Err(HostError::Failed);
            }
            let even = r.to_exact().ok_or(HostError::Failed)?.num.is_even();
            bval(if *pid == P_EVEN { even } else { !even })
        }
        P_ABS => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let r = s.as_real_num(*a)?;
            s.alloc_num(SchemeNum::Real(r.abs()))
        }
        P_MIN | P_MAX => {
            if argv.is_empty() {
                return Err(HostError::Failed);
            }
            let mut best = s.as_real_num(argv[0])?;
            let mut any_inexact = best.is_inexact();
            for &a in &argv[1..] {
                let cur = s.as_real_num(a)?;
                if cur.is_inexact() {
                    any_inexact = true;
                }
                if best.is_nan() || cur.is_nan() {
                    best = Real::Inexact(f64::NAN);
                    continue;
                }
                let take = match cur.cmp_real(&best) {
                    Some(Ordering::Less) => *pid == P_MIN,
                    Some(Ordering::Greater) => *pid == P_MAX,
                    _ => false,
                };
                if take {
                    best = cur;
                }
            }
            if any_inexact {
                best = best.to_inexact();
            }
            s.alloc_num(SchemeNum::Real(best))
        }
        P_NOT => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(*a == VAL_FALSE)
        }
        P_BOOL_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::Bool(_)))
        }
        P_NULL_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(*a == VAL_NIL)
        }
        P_PAIR_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::Pair(_, _)))
        }
        P_LIST_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let mut slow = *a;
            let mut fast = *a;
            let mut is_list = false;
            loop {
                match s.get(fast)? {
                    SchemeVal::Nil => {
                        is_list = true;
                        break;
                    }
                    SchemeVal::Pair(_, d1) => match s.get(*d1)? {
                        SchemeVal::Nil => {
                            is_list = true;
                            break;
                        }
                        SchemeVal::Pair(_, d2) => {
                            fast = *d2;
                            if let SchemeVal::Pair(_, sd) = s.get(slow)? {
                                slow = *sd;
                            }
                            if slow == fast {
                                break;
                            }
                        }
                        _ => break,
                    },
                    _ => break,
                }
            }
            bval(is_list)
        }
        P_NUM_P | P_COMPLEX_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.try_scheme_num(*a).is_some())
        }
        P_REAL_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.try_scheme_num(*a).is_some_and(|n| n.is_real()))
        }
        P_RATIONAL_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.try_scheme_num(*a).is_some_and(|n| n.is_rational()))
        }
        P_INT_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.try_scheme_num(*a).is_some_and(|n| n.is_integer()))
        }
        P_EXACT_INT_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.try_scheme_num(*a).is_some_and(|n| n.is_exact_integer()))
        }
        P_FINITE_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.as_scheme_num(*a)?.is_finite())
        }
        P_INFINITE_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.as_scheme_num(*a)?.is_infinite())
        }
        P_NAN_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.as_scheme_num(*a)?.is_nan())
        }
        P_STR_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::Str(_)))
        }
        P_SYM_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::Symbol(_)))
        }
        P_VEC_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::Vector(_)))
        }
        P_PROC_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(
                s.get(*a)?,
                SchemeVal::Closure { .. } | SchemeVal::Primitive(_) | SchemeVal::ApplyBuiltin
            ))
        }
        P_EQ | P_EQV => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.eqv(*a, *b))
        }
        P_EQUAL => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.equal(*a, *b))
        }
        P_CONS => {
            let [a, d] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            s.alloc(SchemeVal::Pair(*a, *d))
        }
        P_CAR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            s.car_of(*a)?
        }
        P_CDR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            s.cdr_of(*a)?
        }
        P_SET_CAR => {
            let [p, v] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            match s.heap.get_mut(*p as usize) {
                Some(SchemeVal::Pair(car, _)) => {
                    *car = *v;
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        P_SET_CDR => {
            let [p, v] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            match s.heap.get_mut(*p as usize) {
                Some(SchemeVal::Pair(_, cdr)) => {
                    *cdr = *v;
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        P_CAAR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t = s.car_of(*a)?;
            s.car_of(t)?
        }
        P_CADR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t = s.cdr_of(*a)?;
            s.car_of(t)?
        }
        P_CDAR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t = s.car_of(*a)?;
            s.cdr_of(t)?
        }
        P_CDDR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t = s.cdr_of(*a)?;
            s.cdr_of(t)?
        }
        P_CADDR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let t1 = s.cdr_of(*a)?;
            let t2 = s.cdr_of(t1)?;
            s.car_of(t2)?
        }
        P_LIST => *arg_list,
        P_LENGTH => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let n = s.unpack_list(*a)?.len() as i64;
            s.alloc(SchemeVal::Int(n))
        }
        P_APPEND => {
            if argv.is_empty() {
                VAL_NIL
            } else {
                let mut acc = *argv.last().unwrap();
                for &lst in argv[..argv.len() - 1].iter().rev() {
                    let xs = s.unpack_list(lst)?;
                    acc = s.pack_list(&xs, acc);
                }
                acc
            }
        }
        P_REVERSE => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let mut xs = s.unpack_list(*a)?;
            xs.reverse();
            s.pack_list(&xs, VAL_NIL)
        }
        P_LIST_REF => {
            let [lst, k] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = s.as_int(*k)?;
            let xs = s.unpack_list(*lst)?;
            if idx < 0 || (idx as usize) >= xs.len() {
                return Err(HostError::Failed);
            }
            xs[idx as usize]
        }
        P_LIST_TAIL => {
            let [lst, k] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = s.as_int(*k)?;
            if idx < 0 {
                return Err(HostError::Failed);
            }
            let mut cur = *lst;
            for _ in 0..idx {
                cur = s.cdr_of(cur)?;
            }
            cur
        }
        P_ASSOC => {
            let [key, alist] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let pairs = s.unpack_list(*alist)?;
            let mut found = VAL_FALSE;
            for p in pairs {
                let k = s.car_of(p)?;
                if s.equal(*key, k) {
                    found = p;
                    break;
                }
            }
            found
        }
        P_MEMBER => {
            let [key, lst] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let mut cur = *lst;
            let mut found = VAL_FALSE;
            loop {
                match s.get(cur)? {
                    SchemeVal::Nil => break,
                    SchemeVal::Pair(a, d) => {
                        if s.equal(*key, *a) {
                            found = cur;
                            break;
                        }
                        cur = *d;
                    }
                    _ => return Err(HostError::Failed),
                }
            }
            found
        }
        P_VECTOR => s.alloc(SchemeVal::Vector(argv)),
        P_MAKE_VECTOR => {
            let k = s.as_int(*argv.first().ok_or(HostError::Failed)?)?;
            if k < 0 {
                return Err(HostError::Failed);
            }
            let fill = argv.get(1).copied().unwrap_or(VAL_FALSE);
            s.alloc(SchemeVal::Vector(vec![fill; k as usize]))
        }
        P_VEC_LEN => {
            let [v] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Vector(elems) = s.get(*v)? else {
                return Err(HostError::Failed);
            };
            let len = elems.len() as i64;
            s.alloc(SchemeVal::Int(len))
        }
        P_VEC_REF => {
            let [v, k] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = s.as_int(*k)?;
            let SchemeVal::Vector(elems) = s.get(*v)? else {
                return Err(HostError::Failed);
            };
            if idx < 0 || (idx as usize) >= elems.len() {
                return Err(HostError::Failed);
            }
            elems[idx as usize]
        }
        P_VEC_SET => {
            let [v, k, val] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = s.as_int(*k)?;
            let Some(SchemeVal::Vector(elems)) = s.heap.get_mut(*v as usize) else {
                return Err(HostError::Failed);
            };
            if idx < 0 || (idx as usize) >= elems.len() {
                return Err(HostError::Failed);
            }
            elems[idx as usize] = *val;
            VAL_VOID
        }
        P_VEC_TO_LIST => {
            if argv.is_empty() || argv.len() > 3 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Vector(elems) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let len = elems.len();
            let start = if argv.len() >= 2 {
                s.as_int(argv[1])? as usize
            } else {
                0
            };
            let end = if argv.len() == 3 {
                s.as_int(argv[2])? as usize
            } else {
                len
            };
            if start > end || end > len {
                return Err(HostError::Failed);
            }
            let slice = elems[start..end].to_vec();
            s.pack_list(&slice, VAL_NIL)
        }
        P_LIST_TO_VEC => {
            let [lst] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let xs = s.unpack_list(*lst)?;
            s.alloc(SchemeVal::Vector(xs))
        }
        P_STR_LEN => {
            let [st] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Str(txt) = s.get(*st)? else {
                return Err(HostError::Failed);
            };
            let len = txt.chars().count() as i64;
            s.alloc(SchemeVal::Int(len))
        }
        P_STR_APPEND => {
            let mut buf = String::new();
            for a in argv {
                let SchemeVal::Str(txt) = s.get(a)? else {
                    return Err(HostError::Failed);
                };
                buf.push_str(txt);
            }
            s.alloc(SchemeVal::Str(buf))
        }
        P_NUM_TO_STR => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let radix = if argv.len() == 2 {
                let r = s.as_int(argv[1])?;
                if !matches!(r, 2 | 8 | 10 | 16) {
                    return Err(HostError::Failed);
                }
                r as u32
            } else {
                10
            };
            let n = s.as_scheme_num(argv[0])?;
            let txt = if radix == 10 {
                format!("{n}")
            } else {
                match n {
                    SchemeNum::Real(Real::Exact(rat)) if rat.is_int() => {
                        rat.num.to_str_radix(radix)
                    }
                    SchemeNum::Real(Real::Exact(rat)) => format!(
                        "{}/{}",
                        rat.num.to_str_radix(radix),
                        rat.den.to_str_radix(radix)
                    ),
                    _ => return Err(HostError::Failed),
                }
            };
            s.alloc(SchemeVal::Str(txt))
        }
        P_STR_TO_NUM => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let radix = if argv.len() == 2 {
                let r = s.as_int(argv[1])?;
                if !(2..=36).contains(&r) {
                    return Err(HostError::Failed);
                }
                r as u32
            } else {
                10
            };
            let SchemeVal::Str(txt) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            if let Some(num) = parse_number(txt, radix) {
                s.alloc_num(num)
            } else {
                VAL_FALSE
            }
        }
        P_SYM_TO_STR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Symbol(sym) = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let cloned = sym.clone();
            s.alloc(SchemeVal::Str(cloned))
        }
        P_STR_TO_SYM => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Str(txt) = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let cloned = txt.clone();
            s.intern(&cloned)
        }
        P_DISPLAY | P_WRITE | P_WRITE_SIMPLE | P_WRITE_SHARED => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let txt = match *pid {
                P_DISPLAY => s.format_val(argv[0], false),
                P_WRITE_SIMPLE => s.format_val(argv[0], true),
                P_WRITE_SHARED => s.format_write(argv[0], true),
                _ => s.format_write(argv[0], false),
            };
            if argv.len() == 2 {
                match s.heap.get_mut(argv[1] as usize) {
                    Some(SchemeVal::Port {
                        open: true,
                        data: PortData::TextOutput { buf, is_stdout },
                    }) => {
                        if *is_stdout {
                            s.writer
                                .write_all(txt.as_bytes())
                                .map_err(|_| HostError::Failed)?;
                            let _ = s.writer.flush();
                        } else {
                            buf.push_str(&txt);
                        }
                    }
                    _ => return Err(HostError::Failed),
                }
            } else {
                s.writer
                    .write_all(txt.as_bytes())
                    .map_err(|_| HostError::Failed)?;
                let _ = s.writer.flush();
            }
            VAL_VOID
        }
        P_NEWLINE => {
            if argv.len() > 1 {
                return Err(HostError::Failed);
            }
            if argv.len() == 1 {
                match s.heap.get_mut(argv[0] as usize) {
                    Some(SchemeVal::Port {
                        open: true,
                        data: PortData::TextOutput { buf, is_stdout },
                    }) => {
                        if *is_stdout {
                            s.writer.write_all(b"\n").map_err(|_| HostError::Failed)?;
                            let _ = s.writer.flush();
                        } else {
                            buf.push('\n');
                        }
                    }
                    _ => return Err(HostError::Failed),
                }
            } else {
                s.writer.write_all(b"\n").map_err(|_| HostError::Failed)?;
                let _ = s.writer.flush();
            }
            VAL_VOID
        }
        P_BOOL_EQ => {
            if argv.len() < 2 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Bool(first) = *s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let mut ok = true;
            for &a in &argv[1..] {
                let SchemeVal::Bool(b) = *s.get(a)? else {
                    return Err(HostError::Failed);
                };
                if b != first {
                    ok = false;
                }
            }
            bval(ok)
        }
        P_SYM_EQ => {
            if argv.len() < 2 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Symbol(_) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let first = argv[0];
            let mut ok = true;
            for &a in &argv[1..] {
                let SchemeVal::Symbol(_) = s.get(a)? else {
                    return Err(HostError::Failed);
                };
                if a != first {
                    ok = false;
                }
            }
            bval(ok)
        }
        P_STR_EQ | P_STR_CI_EQ => {
            if argv.len() < 2 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Str(first) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let first = first.clone();
            let mut ok = true;
            for &a in &argv[1..] {
                let SchemeVal::Str(other) = s.get(a)? else {
                    return Err(HostError::Failed);
                };
                let eq = if *pid == P_STR_EQ {
                    first == *other
                } else {
                    first.to_lowercase() == other.to_lowercase()
                };
                if !eq {
                    ok = false;
                }
            }
            bval(ok)
        }
        P_MEMQ | P_MEMV => {
            let [key, lst] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let mut cur = *lst;
            let mut found = VAL_FALSE;
            loop {
                match s.get(cur)? {
                    SchemeVal::Nil => break,
                    SchemeVal::Pair(a, d) => {
                        if s.eqv(*key, *a) {
                            found = cur;
                            break;
                        }
                        cur = *d;
                    }
                    _ => return Err(HostError::Failed),
                }
            }
            found
        }
        P_ASSQ | P_ASSV => {
            let [key, alist] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let pairs = s.unpack_list(*alist)?;
            let mut found = VAL_FALSE;
            for p in pairs {
                let k = s.car_of(p)?;
                if s.eqv(*key, k) {
                    found = p;
                    break;
                }
            }
            found
        }
        P_MAKE_LIST => {
            let k = s.as_int(*argv.first().ok_or(HostError::Failed)?)?;
            if k < 0 {
                return Err(HostError::Failed);
            }
            let fill = argv.get(1).copied().unwrap_or(VAL_FALSE);
            let items = vec![fill; k as usize];
            s.pack_list(&items, VAL_NIL)
        }
        P_LIST_SET => {
            let [lst, k, val] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = s.as_int(*k)?;
            if idx < 0 {
                return Err(HostError::Failed);
            }
            let mut cur = *lst;
            for _ in 0..idx {
                cur = s.cdr_of(cur)?;
            }
            match s.heap.get_mut(cur as usize) {
                Some(SchemeVal::Pair(car, _)) => {
                    *car = *val;
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        P_LIST_COPY => {
            let [obj] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let mut elems = Vec::new();
            let mut cur = *obj;
            let tail = loop {
                match s.get(cur)? {
                    SchemeVal::Pair(a, d) => {
                        elems.push(*a);
                        cur = *d;
                    }
                    _ => break cur,
                }
            };
            if elems.is_empty() {
                *obj
            } else {
                s.pack_list(&elems, tail)
            }
        }
        P_EXACT_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.as_scheme_num(*a)?.is_exact())
        }
        P_INEXACT_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(s.as_scheme_num(*a)?.is_inexact())
        }
        P_EXACT => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let exact = s.as_scheme_num(*a)?.to_exact().ok_or(HostError::Failed)?;
            s.alloc_num(exact)
        }
        P_INEXACT => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let inexact = s.as_scheme_num(*a)?.to_inexact();
            s.alloc_num(inexact)
        }
        P_FLOOR | P_CEILING | P_TRUNCATE | P_ROUND => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            match s.as_real_num(*a)? {
                Real::Exact(rat) => {
                    let n = match *pid {
                        P_FLOOR => rat.floor(),
                        P_CEILING => rat.ceiling(),
                        P_TRUNCATE => rat.truncate(),
                        P_ROUND => rat.round(),
                        _ => unreachable!(),
                    };
                    s.alloc_num(SchemeNum::from_rat(BigRat::from_int(n)))
                }
                Real::Inexact(f) => {
                    let r = match *pid {
                        P_FLOOR => f.floor(),
                        P_CEILING => f.ceil(),
                        P_TRUNCATE => f.trunc(),
                        P_ROUND => f.round_ties_even(),
                        _ => unreachable!(),
                    };
                    s.alloc(SchemeVal::Float(r))
                }
            }
        }
        P_SQRT => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let res = s.as_scheme_num(*a)?.sqrt();
            s.alloc_num(res)
        }
        P_EXPT => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let na = s.as_scheme_num(*a)?;
            let nb = s.as_scheme_num(*b)?;
            if let (SchemeNum::Real(Real::Exact(ra)), SchemeNum::Real(Real::Exact(rb))) = (&na, &nb)
                && rb.is_int()
            {
                let res = ra.pow_int(&rb.num).ok_or(HostError::Failed)?;
                s.alloc_num(SchemeNum::from_rat(res))
            } else {
                let fa = na.as_real().ok_or(HostError::Failed)?.to_f64();
                let fb = nb.as_real().ok_or(HostError::Failed)?.to_f64();
                s.alloc(SchemeVal::Float(fa.powf(fb)))
            }
        }
        P_GCD => {
            let mut acc = BigInt::zero();
            let mut any_inexact = false;
            for &a in &argv {
                let r = s.as_real_num(a)?;
                if !r.is_integer() {
                    return Err(HostError::Failed);
                }
                if r.is_inexact() {
                    any_inexact = true;
                }
                let n = r.to_exact().ok_or(HostError::Failed)?.num;
                acc = acc.gcd(&n);
            }
            if any_inexact {
                s.alloc(SchemeVal::Float(acc.to_f64()))
            } else {
                s.alloc_num(SchemeNum::from_rat(BigRat::from_int(acc)))
            }
        }
        P_LCM => {
            let mut acc = BigInt::one();
            let mut any_inexact = false;
            for &a in &argv {
                let r = s.as_real_num(a)?;
                if !r.is_integer() {
                    return Err(HostError::Failed);
                }
                if r.is_inexact() {
                    any_inexact = true;
                }
                let n = r.to_exact().ok_or(HostError::Failed)?.num.abs();
                if n.is_zero() || acc.is_zero() {
                    acc = BigInt::zero();
                } else {
                    let g = acc.gcd(&n);
                    acc = acc.div_rem(&g).expect("g > 0").0.mul(&n);
                }
            }
            if any_inexact {
                s.alloc(SchemeVal::Float(acc.to_f64()))
            } else {
                s.alloc_num(SchemeNum::from_rat(BigRat::from_int(acc)))
            }
        }
        P_VEC_COPY => {
            if argv.is_empty() || argv.len() > 3 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Vector(elems) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let len = elems.len();
            let start = if argv.len() >= 2 {
                s.as_int(argv[1])? as usize
            } else {
                0
            };
            let end = if argv.len() == 3 {
                s.as_int(argv[2])? as usize
            } else {
                len
            };
            if start > end || end > len {
                return Err(HostError::Failed);
            }
            let copied = elems[start..end].to_vec();
            s.alloc(SchemeVal::Vector(copied))
        }
        P_VEC_COPY_BANG => {
            // (vector-copy! to at from [start [end]])
            if argv.len() < 3 || argv.len() > 5 {
                return Err(HostError::Failed);
            }
            let to_h = argv[0];
            let at = s.as_int(argv[1])? as usize;
            let from_h = argv[2];
            let src_elems = match s.get(from_h)? {
                SchemeVal::Vector(v) => v.clone(),
                _ => return Err(HostError::Failed),
            };
            let start = if argv.len() >= 4 {
                s.as_int(argv[3])? as usize
            } else {
                0
            };
            let end = if argv.len() == 5 {
                s.as_int(argv[4])? as usize
            } else {
                src_elems.len()
            };
            if start > end || end > src_elems.len() {
                return Err(HostError::Failed);
            }
            let count = end - start;
            let Some(SchemeVal::Vector(dst_elems)) = s.heap.get_mut(to_h as usize) else {
                return Err(HostError::Failed);
            };
            if at + count > dst_elems.len() {
                return Err(HostError::Failed);
            }
            dst_elems[at..at + count].copy_from_slice(&src_elems[start..end]);
            VAL_VOID
        }
        P_VEC_FILL => {
            // (vector-fill! vec fill [start [end]])
            if argv.len() < 2 || argv.len() > 4 {
                return Err(HostError::Failed);
            }
            let v_h = argv[0];
            let fill = argv[1];
            let start = if argv.len() >= 3 {
                Some(s.as_int(argv[2])? as usize)
            } else {
                None
            };
            let end = if argv.len() == 4 {
                Some(s.as_int(argv[3])? as usize)
            } else {
                None
            };
            let Some(SchemeVal::Vector(elems)) = s.heap.get_mut(v_h as usize) else {
                return Err(HostError::Failed);
            };
            let s_idx = start.unwrap_or(0);
            let e_idx = end.unwrap_or(elems.len());
            if s_idx > e_idx || e_idx > elems.len() {
                return Err(HostError::Failed);
            }
            elems[s_idx..e_idx].fill(fill);
            VAL_VOID
        }
        P_VEC_APPEND => {
            let mut out_vec = Vec::new();
            for a in argv {
                let SchemeVal::Vector(elems) = s.get(a)? else {
                    return Err(HostError::Failed);
                };
                out_vec.extend_from_slice(elems);
            }
            s.alloc(SchemeVal::Vector(out_vec))
        }
        P_VALUES => {
            if argv.len() == 1 {
                argv[0]
            } else {
                s.alloc(SchemeVal::Values(argv))
            }
        }
        P_STRING_COPY | P_SUBSTRING => {
            if argv.is_empty() || argv.len() > 3 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Str(txt) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let chars: Vec<char> = txt.chars().collect();
            let start = if argv.len() >= 2 {
                s.as_int(argv[1])? as usize
            } else {
                0
            };
            let end = if argv.len() == 3 {
                s.as_int(argv[2])? as usize
            } else {
                chars.len()
            };
            if start > end || end > chars.len() {
                return Err(HostError::Failed);
            }
            let sub: String = chars[start..end].iter().collect();
            s.alloc(SchemeVal::Str(sub))
        }
        // ---- 6.6 Characters ----
        P_CHAR_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::Char(_)))
        }
        P_CHAR_EQ | P_CHAR_LT | P_CHAR_GT | P_CHAR_LE | P_CHAR_GE | P_CHAR_CI_EQ | P_CHAR_CI_LT
        | P_CHAR_CI_GT | P_CHAR_CI_LE | P_CHAR_CI_GE => {
            if argv.len() < 2 {
                return Err(HostError::Failed);
            }
            let ci = matches!(
                *pid,
                P_CHAR_CI_EQ | P_CHAR_CI_LT | P_CHAR_CI_GT | P_CHAR_CI_LE | P_CHAR_CI_GE
            );
            let mut prev = match s.get(argv[0])? {
                SchemeVal::Char(c) => {
                    if ci {
                        c.to_lowercase().next().unwrap_or(*c)
                    } else {
                        *c
                    }
                }
                _ => return Err(HostError::Failed),
            };
            let mut ok = true;
            for &a in &argv[1..] {
                let cur = match s.get(a)? {
                    SchemeVal::Char(c) => {
                        if ci {
                            c.to_lowercase().next().unwrap_or(*c)
                        } else {
                            *c
                        }
                    }
                    _ => return Err(HostError::Failed),
                };
                let step = match *pid {
                    P_CHAR_EQ | P_CHAR_CI_EQ => prev == cur,
                    P_CHAR_LT | P_CHAR_CI_LT => prev < cur,
                    P_CHAR_GT | P_CHAR_CI_GT => prev > cur,
                    P_CHAR_LE | P_CHAR_CI_LE => prev <= cur,
                    P_CHAR_GE | P_CHAR_CI_GE => prev >= cur,
                    _ => unreachable!(),
                };
                if !step {
                    ok = false;
                    break;
                }
                prev = cur;
            }
            bval(ok)
        }
        P_CHAR_ALPHA_P | P_CHAR_NUM_P | P_CHAR_WS_P | P_CHAR_UPPER_P | P_CHAR_LOWER_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Char(c) = *s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let res = match *pid {
                P_CHAR_ALPHA_P => c.is_alphabetic(),
                P_CHAR_NUM_P => c.is_numeric(),
                P_CHAR_WS_P => c.is_whitespace(),
                P_CHAR_UPPER_P => c.is_uppercase(),
                P_CHAR_LOWER_P => c.is_lowercase(),
                _ => unreachable!(),
            };
            bval(res)
        }
        P_DIGIT_VALUE => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Char(c) = *s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let u = u32::from(c);
            let dv: Option<u32> = match u {
                0x0030..=0x0039 => Some(u - 0x0030), // ASCII 0-9
                0x0660..=0x0669 => Some(u - 0x0660), // Arabic-Indic
                0x06F0..=0x06F9 => Some(u - 0x06F0), // Extended Arabic-Indic
                0x0966..=0x096F => Some(u - 0x0966), // Devanagari
                0x0AE6..=0x0AEF => Some(u - 0x0AE6), // Gujarati
                0x0E50..=0x0E59 => Some(u - 0x0E50), // Thai
                _ => None,
            };
            match dv {
                Some(d) => s.alloc(SchemeVal::Int(i64::from(d))),
                None => VAL_FALSE,
            }
        }
        P_CHAR_TO_INT => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Char(c) = *s.get(*a)? else {
                return Err(HostError::Failed);
            };
            s.alloc(SchemeVal::Int(i64::from(u32::from(c))))
        }
        P_INT_TO_CHAR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let n = s.as_int(*a)?;
            let ch = u32::try_from(n)
                .ok()
                .and_then(char::from_u32)
                .ok_or(HostError::Failed)?;
            s.alloc(SchemeVal::Char(ch))
        }
        P_CHAR_UPCASE | P_CHAR_DOWNCASE | P_CHAR_FOLDCASE => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Char(c) = *s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let out_c = match *pid {
                P_CHAR_UPCASE => c.to_uppercase().next().unwrap_or(c),
                P_CHAR_DOWNCASE | P_CHAR_FOLDCASE => c.to_lowercase().next().unwrap_or(c),
                _ => unreachable!(),
            };
            s.alloc(SchemeVal::Char(out_c))
        }
        // ---- 6.7 Strings ----
        P_MAKE_STRING => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let k = s.as_int(argv[0])?;
            if k < 0 {
                return Err(HostError::Failed);
            }
            let fill = if argv.len() == 2 {
                match *s.get(argv[1])? {
                    SchemeVal::Char(c) => c,
                    _ => return Err(HostError::Failed),
                }
            } else {
                ' '
            };
            let txt: String = std::iter::repeat_n(fill, k as usize).collect();
            s.alloc(SchemeVal::Str(txt))
        }
        P_STRING => {
            let mut txt = String::with_capacity(argv.len());
            for &a in &argv {
                let SchemeVal::Char(c) = *s.get(a)? else {
                    return Err(HostError::Failed);
                };
                txt.push(c);
            }
            s.alloc(SchemeVal::Str(txt))
        }
        P_STRING_REF => {
            let [st, k] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = s.as_int(*k)?;
            let SchemeVal::Str(txt) = s.get(*st)? else {
                return Err(HostError::Failed);
            };
            let ch = usize::try_from(idx)
                .ok()
                .and_then(|i| txt.chars().nth(i))
                .ok_or(HostError::Failed)?;
            s.alloc(SchemeVal::Char(ch))
        }
        P_STRING_SET => {
            let [st, k, ch_h] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = s.as_int(*k)?;
            let SchemeVal::Char(ch) = *s.get(*ch_h)? else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Str(txt) = s.get(*st)? else {
                return Err(HostError::Failed);
            };
            let mut chars: Vec<char> = txt.chars().collect();
            let i = usize::try_from(idx).map_err(|_| HostError::Failed)?;
            if i >= chars.len() {
                return Err(HostError::Failed);
            }
            chars[i] = ch;
            let updated: String = chars.into_iter().collect();
            if let Some(SchemeVal::Str(slot)) = s.heap.get_mut(*st as usize) {
                *slot = updated;
            }
            VAL_VOID
        }
        P_STR_LT | P_STR_GT | P_STR_LE | P_STR_GE | P_STR_CI_LT | P_STR_CI_GT | P_STR_CI_LE
        | P_STR_CI_GE => {
            if argv.len() < 2 {
                return Err(HostError::Failed);
            }
            let ci = matches!(*pid, P_STR_CI_LT | P_STR_CI_GT | P_STR_CI_LE | P_STR_CI_GE);
            let mut prev = match s.get(argv[0])? {
                SchemeVal::Str(t) => {
                    if ci {
                        t.to_lowercase()
                    } else {
                        t.clone()
                    }
                }
                _ => return Err(HostError::Failed),
            };
            let mut ok = true;
            for &a in &argv[1..] {
                let cur = match s.get(a)? {
                    SchemeVal::Str(t) => {
                        if ci {
                            t.to_lowercase()
                        } else {
                            t.clone()
                        }
                    }
                    _ => return Err(HostError::Failed),
                };
                let step = match *pid {
                    P_STR_LT | P_STR_CI_LT => prev < cur,
                    P_STR_GT | P_STR_CI_GT => prev > cur,
                    P_STR_LE | P_STR_CI_LE => prev <= cur,
                    P_STR_GE | P_STR_CI_GE => prev >= cur,
                    _ => unreachable!(),
                };
                if !step {
                    ok = false;
                    break;
                }
                prev = cur;
            }
            bval(ok)
        }
        P_STR_UPCASE | P_STR_DOWNCASE | P_STR_FOLDCASE => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Str(txt) = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let res = match *pid {
                P_STR_UPCASE => txt.to_uppercase(),
                P_STR_DOWNCASE => txt.to_lowercase(),
                P_STR_FOLDCASE => txt
                    .replace('ß', "ss")
                    .replace('ſ', "s")
                    .to_lowercase()
                    .replace('ς', "σ"),
                _ => unreachable!(),
            };
            s.alloc(SchemeVal::Str(res))
        }
        P_STR_TO_LIST => {
            if argv.is_empty() || argv.len() > 3 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Str(txt) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let chars: Vec<char> = txt.chars().collect();
            let start = if argv.len() >= 2 {
                s.as_int(argv[1])? as usize
            } else {
                0
            };
            let end = if argv.len() == 3 {
                s.as_int(argv[2])? as usize
            } else {
                chars.len()
            };
            if start > end || end > chars.len() {
                return Err(HostError::Failed);
            }
            let handles: Vec<i64> = chars[start..end]
                .iter()
                .map(|&c| s.alloc(SchemeVal::Char(c)))
                .collect();
            s.pack_list(&handles, VAL_NIL)
        }
        P_LIST_TO_STR => {
            let [lst] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let items = s.unpack_list(*lst)?;
            let mut out_s = String::with_capacity(items.len());
            for item in items {
                let SchemeVal::Char(c) = *s.get(item)? else {
                    return Err(HostError::Failed);
                };
                out_s.push(c);
            }
            s.alloc(SchemeVal::Str(out_s))
        }
        P_STR_FILL => {
            if argv.len() < 2 || argv.len() > 4 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Char(fill) = *s.get(argv[1])? else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Str(txt) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let mut chars: Vec<char> = txt.chars().collect();
            let start = if argv.len() >= 3 {
                s.as_int(argv[2])? as usize
            } else {
                0
            };
            let end = if argv.len() == 4 {
                s.as_int(argv[3])? as usize
            } else {
                chars.len()
            };
            if start > end || end > chars.len() {
                return Err(HostError::Failed);
            }
            for c in &mut chars[start..end] {
                *c = fill;
            }
            let updated: String = chars.into_iter().collect();
            if let Some(SchemeVal::Str(slot)) = s.heap.get_mut(argv[0] as usize) {
                *slot = updated;
            }
            VAL_VOID
        }
        P_STR_COPY_BANG => {
            if argv.len() < 3 || argv.len() > 5 {
                return Err(HostError::Failed);
            }
            let at = s.as_int(argv[1])? as usize;
            let src_chars: Vec<char> = match s.get(argv[2])? {
                SchemeVal::Str(t) => t.chars().collect(),
                _ => return Err(HostError::Failed),
            };
            let start = if argv.len() >= 4 {
                s.as_int(argv[3])? as usize
            } else {
                0
            };
            let end = if argv.len() == 5 {
                s.as_int(argv[4])? as usize
            } else {
                src_chars.len()
            };
            if start > end || end > src_chars.len() {
                return Err(HostError::Failed);
            }
            let mut dst_chars: Vec<char> = match s.get(argv[0])? {
                SchemeVal::Str(t) => t.chars().collect(),
                _ => return Err(HostError::Failed),
            };
            let count = end - start;
            if at + count > dst_chars.len() {
                return Err(HostError::Failed);
            }
            dst_chars[at..at + count].copy_from_slice(&src_chars[start..end]);
            let updated: String = dst_chars.into_iter().collect();
            if let Some(SchemeVal::Str(slot)) = s.heap.get_mut(argv[0] as usize) {
                *slot = updated;
            }
            VAL_VOID
        }
        P_STR_TO_VEC => {
            if argv.is_empty() || argv.len() > 3 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Str(txt) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let chars: Vec<char> = txt.chars().collect();
            let start = if argv.len() >= 2 {
                s.as_int(argv[1])? as usize
            } else {
                0
            };
            let end = if argv.len() == 3 {
                s.as_int(argv[2])? as usize
            } else {
                chars.len()
            };
            if start > end || end > chars.len() {
                return Err(HostError::Failed);
            }
            let handles: Vec<i64> = chars[start..end]
                .iter()
                .map(|&c| s.alloc(SchemeVal::Char(c)))
                .collect();
            s.alloc(SchemeVal::Vector(handles))
        }
        P_VEC_TO_STR => {
            if argv.is_empty() || argv.len() > 3 {
                return Err(HostError::Failed);
            }
            let elems: Vec<i64> = match s.get(argv[0])? {
                SchemeVal::Vector(v) => v.clone(),
                _ => return Err(HostError::Failed),
            };
            let start = if argv.len() >= 2 {
                s.as_int(argv[1])? as usize
            } else {
                0
            };
            let end = if argv.len() == 3 {
                s.as_int(argv[2])? as usize
            } else {
                elems.len()
            };
            if start > end || end > elems.len() {
                return Err(HostError::Failed);
            }
            let mut out_s = String::with_capacity(end - start);
            for &h in &elems[start..end] {
                let SchemeVal::Char(c) = *s.get(h)? else {
                    return Err(HostError::Failed);
                };
                out_s.push(c);
            }
            s.alloc(SchemeVal::Str(out_s))
        }
        // ---- 6.9 Bytevectors ----
        P_BV_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::Bytevector(_)))
        }
        P_MAKE_BV => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let k = s.as_int(argv[0])?;
            if k < 0 {
                return Err(HostError::Failed);
            }
            let fill = if argv.len() == 2 {
                let b = s.as_int(argv[1])?;
                if !(0..=255).contains(&b) {
                    return Err(HostError::Failed);
                }
                b as u8
            } else {
                0
            };
            s.alloc(SchemeVal::Bytevector(vec![fill; k as usize]))
        }
        P_BV => {
            let mut bytes = Vec::with_capacity(argv.len());
            for &a in &argv {
                let b = s.as_int(a)?;
                if !(0..=255).contains(&b) {
                    return Err(HostError::Failed);
                }
                bytes.push(b as u8);
            }
            s.alloc(SchemeVal::Bytevector(bytes))
        }
        P_BV_LEN => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Bytevector(bv) = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let n = bv.len() as i64;
            s.alloc(SchemeVal::Int(n))
        }
        P_BV_REF => {
            let [bv_h, k] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = s.as_int(*k)?;
            let SchemeVal::Bytevector(bv) = s.get(*bv_h)? else {
                return Err(HostError::Failed);
            };
            let i = usize::try_from(idx).map_err(|_| HostError::Failed)?;
            let b = *bv.get(i).ok_or(HostError::Failed)?;
            s.alloc(SchemeVal::Int(i64::from(b)))
        }
        P_BV_SET => {
            let [bv_h, k, val_h] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = s.as_int(*k)?;
            let val = s.as_int(*val_h)?;
            if !(0..=255).contains(&val) {
                return Err(HostError::Failed);
            }
            let i = usize::try_from(idx).map_err(|_| HostError::Failed)?;
            match s.heap.get_mut(*bv_h as usize) {
                Some(SchemeVal::Bytevector(bv)) if i < bv.len() => {
                    bv[i] = val as u8;
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        P_BV_COPY => {
            if argv.is_empty() || argv.len() > 3 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Bytevector(bv) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let len = bv.len();
            let start = if argv.len() >= 2 {
                s.as_int(argv[1])? as usize
            } else {
                0
            };
            let end = if argv.len() == 3 {
                s.as_int(argv[2])? as usize
            } else {
                len
            };
            if start > end || end > len {
                return Err(HostError::Failed);
            }
            let slice = bv[start..end].to_vec();
            s.alloc(SchemeVal::Bytevector(slice))
        }
        P_BV_COPY_BANG => {
            if argv.len() < 3 || argv.len() > 5 {
                return Err(HostError::Failed);
            }
            let at = s.as_int(argv[1])? as usize;
            let src_bytes: Vec<u8> = match s.get(argv[2])? {
                SchemeVal::Bytevector(bv) => bv.clone(),
                _ => return Err(HostError::Failed),
            };
            let start = if argv.len() >= 4 {
                s.as_int(argv[3])? as usize
            } else {
                0
            };
            let end = if argv.len() == 5 {
                s.as_int(argv[4])? as usize
            } else {
                src_bytes.len()
            };
            if start > end || end > src_bytes.len() {
                return Err(HostError::Failed);
            }
            let count = end - start;
            match s.heap.get_mut(argv[0] as usize) {
                Some(SchemeVal::Bytevector(dst)) if at + count <= dst.len() => {
                    dst[at..at + count].copy_from_slice(&src_bytes[start..end]);
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        P_BV_APPEND => {
            let mut out_bv = Vec::new();
            for &a in &argv {
                let SchemeVal::Bytevector(bv) = s.get(a)? else {
                    return Err(HostError::Failed);
                };
                out_bv.extend_from_slice(bv);
            }
            s.alloc(SchemeVal::Bytevector(out_bv))
        }
        P_UTF8_TO_STR => {
            if argv.is_empty() || argv.len() > 3 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Bytevector(bv) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let start = if argv.len() >= 2 {
                s.as_int(argv[1])? as usize
            } else {
                0
            };
            let end = if argv.len() == 3 {
                s.as_int(argv[2])? as usize
            } else {
                bv.len()
            };
            if start > end || end > bv.len() {
                return Err(HostError::Failed);
            }
            let txt = std::str::from_utf8(&bv[start..end])
                .map_err(|_| HostError::Failed)?
                .to_string();
            s.alloc(SchemeVal::Str(txt))
        }
        P_STR_TO_UTF8 => {
            if argv.is_empty() || argv.len() > 3 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Str(txt) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let chars: Vec<char> = txt.chars().collect();
            let start = if argv.len() >= 2 {
                s.as_int(argv[1])? as usize
            } else {
                0
            };
            let end = if argv.len() == 3 {
                s.as_int(argv[2])? as usize
            } else {
                chars.len()
            };
            if start > end || end > chars.len() {
                return Err(HostError::Failed);
            }
            let sub: String = chars[start..end].iter().collect();
            s.alloc(SchemeVal::Bytevector(sub.into_bytes()))
        }
        // ---- 6.2 Extra Math ----
        P_SQUARE => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let n = s.as_scheme_num(*a)?;
            s.alloc_num(n.mul(&n))
        }
        P_EXP | P_SIN | P_COS | P_TAN | P_ASIN | P_ACOS => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let x = s.as_real_num(*a)?.to_f64();
            let r = match *pid {
                P_EXP => x.exp(),
                P_SIN => x.sin(),
                P_COS => x.cos(),
                P_TAN => x.tan(),
                P_ASIN => x.asin(),
                P_ACOS => x.acos(),
                _ => unreachable!(),
            };
            s.alloc(SchemeVal::Float(r))
        }
        P_LOG => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let x = s.as_real_num(argv[0])?.to_f64();
            let r = if argv.len() == 2 {
                x.log(s.as_real_num(argv[1])?.to_f64())
            } else {
                x.ln()
            };
            s.alloc(SchemeVal::Float(r))
        }
        P_ATAN => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let r = if argv.len() == 2 {
                s.as_real_num(argv[0])?
                    .to_f64()
                    .atan2(s.as_real_num(argv[1])?.to_f64())
            } else {
                s.as_real_num(argv[0])?.to_f64().atan()
            };
            s.alloc(SchemeVal::Float(r))
        }
        P_UNPACK_VALUES => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            match s.get(*a)? {
                SchemeVal::Values(vs) => {
                    let cloned = vs.clone();
                    s.pack_list(&cloned, VAL_NIL)
                }
                _ => s.pack_list(&[*a], VAL_NIL),
            }
        }
        P_MAKE_PROMISE_BOX => {
            let [done_h, val_h] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let done = *done_h != VAL_FALSE;
            s.alloc(SchemeVal::Promise { done, val: *val_h })
        }
        P_PROMISE_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::Promise { .. }))
        }
        P_PROMISE_DONE_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            match *s.get(*a)? {
                SchemeVal::Promise { done, .. } => bval(done),
                _ => return Err(HostError::Failed),
            }
        }
        P_PROMISE_VAL => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            match *s.get(*a)? {
                SchemeVal::Promise { val, .. } => val,
                _ => return Err(HostError::Failed),
            }
        }
        P_PROMISE_SET => {
            let [p, done_h, val_h] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let done = *done_h != VAL_FALSE;
            match s.heap.get_mut(*p as usize) {
                Some(SchemeVal::Promise { done: d, val: v }) => {
                    *d = done;
                    *v = *val_h;
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        P_MAKE_RECORD => {
            let (&tag, fields) = argv.split_first().ok_or(HostError::Failed)?;
            s.alloc(SchemeVal::Record {
                tag,
                fields: fields.to_vec(),
            })
        }
        P_RECORD_P => {
            let [tag, obj] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*obj)?, SchemeVal::Record { tag: t, .. } if t == tag))
        }
        P_RECORD_REF => {
            let [obj, idx_h] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = usize::try_from(s.as_int(*idx_h)?).map_err(|_| HostError::Failed)?;
            match s.get(*obj)? {
                SchemeVal::Record { fields, .. } => *fields.get(idx).ok_or(HostError::Failed)?,
                _ => return Err(HostError::Failed),
            }
        }
        P_RECORD_SET => {
            let [obj, idx_h, val] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let idx = usize::try_from(s.as_int(*idx_h)?).map_err(|_| HostError::Failed)?;
            match s.heap.get_mut(*obj as usize) {
                Some(SchemeVal::Record { fields, .. }) if idx < fields.len() => {
                    fields[idx] = *val;
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        P_ERROR => {
            if argv.is_empty() {
                return Err(HostError::Failed);
            }
            let msg = match s.get(argv[0])? {
                SchemeVal::Str(t) => t.clone(),
                _ => s.format_val(argv[0], false),
            };
            let irr = s.pack_list(&argv[1..], VAL_NIL);
            s.raise_error(ErrorKind::General, msg, irr)?
        }
        P_EXN_ENTER => {
            s.exn_depth += 1;
            VAL_VOID
        }
        P_EXN_LEAVE => {
            s.exn_depth = s.exn_depth.saturating_sub(1);
            VAL_VOID
        }
        P_IS_RAISED => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(*a == VAL_RAISED || s.raised_exn.is_some())
        }
        P_TAKE_RAISED => s.raised_exn.take().unwrap_or(VAL_FALSE),
        P_RAISE_RAW => {
            if s.raised_exn.is_some() {
                VAL_RAISED
            } else {
                let [a] = argv.as_slice() else {
                    return Err(HostError::Failed);
                };
                s.raise_value(*a)?
            }
        }
        // ---- 6.13 Input and Output ----
        P_PORT_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::Port { .. }))
        }
        P_INPUT_PORT_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(
                s.get(*a)?,
                SchemeVal::Port {
                    data: PortData::TextInput { .. } | PortData::BinInput { .. },
                    ..
                }
            ))
        }
        P_OUTPUT_PORT_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(
                s.get(*a)?,
                SchemeVal::Port {
                    data: PortData::TextOutput { .. } | PortData::BinOutput { .. },
                    ..
                }
            ))
        }
        P_TEXTUAL_PORT_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(
                s.get(*a)?,
                SchemeVal::Port {
                    data: PortData::TextInput { .. } | PortData::TextOutput { .. },
                    ..
                }
            ))
        }
        P_BINARY_PORT_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(
                s.get(*a)?,
                SchemeVal::Port {
                    data: PortData::BinInput { .. } | PortData::BinOutput { .. },
                    ..
                }
            ))
        }
        P_INPUT_PORT_OPEN_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(
                s.get(*a)?,
                SchemeVal::Port {
                    open: true,
                    data: PortData::TextInput { .. } | PortData::BinInput { .. }
                }
            ))
        }
        P_OUTPUT_PORT_OPEN_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(
                s.get(*a)?,
                SchemeVal::Port {
                    open: true,
                    data: PortData::TextOutput { .. } | PortData::BinOutput { .. }
                }
            ))
        }
        P_CUR_IN_PORT => s.stdin_port,
        P_CUR_OUT_PORT => s.stdout_port,
        P_CUR_ERR_PORT => s.stderr_port,
        P_OPEN_IN_STR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Str(txt) = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let buf = txt.clone();
            s.alloc(SchemeVal::Port {
                open: true,
                data: PortData::TextInput {
                    buf,
                    pos: 0,
                    fold_case: false,
                },
            })
        }
        P_OPEN_OUT_STR => s.alloc(SchemeVal::Port {
            open: true,
            data: PortData::TextOutput {
                buf: String::new(),
                is_stdout: false,
            },
        }),
        P_GET_OUT_STR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Port {
                data: PortData::TextOutput { buf, .. },
                ..
            } = s.get(*a)?
            else {
                return Err(HostError::Failed);
            };
            let txt = buf.clone();
            s.alloc(SchemeVal::Str(txt))
        }
        P_OPEN_IN_BV => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Bytevector(bv) = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let buf = bv.clone();
            s.alloc(SchemeVal::Port {
                open: true,
                data: PortData::BinInput { buf, pos: 0 },
            })
        }
        P_OPEN_OUT_BV => s.alloc(SchemeVal::Port {
            open: true,
            data: PortData::BinOutput { buf: Vec::new() },
        }),
        P_GET_OUT_BV => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Port {
                data: PortData::BinOutput { buf },
                ..
            } = s.get(*a)?
            else {
                return Err(HostError::Failed);
            };
            let cloned = buf.clone();
            s.alloc(SchemeVal::Bytevector(cloned))
        }
        P_CLOSE_PORT => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            match s.heap.get_mut(*a as usize) {
                Some(SchemeVal::Port { open, .. }) => {
                    *open = false;
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        P_EOF_OBJ => s.eof_handle,
        P_EOF_OBJ_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::Eof))
        }
        P_CHAR_READY_P => {
            let p = argv.first().copied().unwrap_or(s.stdin_port);
            bval(matches!(
                s.get(p)?,
                SchemeVal::Port {
                    open: true,
                    data: PortData::TextInput { .. }
                }
            ))
        }
        P_U8_READY_P => {
            let p = argv.first().copied().unwrap_or(s.stdin_port);
            bval(matches!(
                s.get(p)?,
                SchemeVal::Port {
                    open: true,
                    data: PortData::BinInput { .. }
                }
            ))
        }
        P_READ => {
            let p = argv.first().copied().unwrap_or(s.stdin_port);
            let (buf, pos, fc) = match s.get(p)? {
                SchemeVal::Port {
                    open: true,
                    data:
                        PortData::TextInput {
                            buf,
                            pos,
                            fold_case,
                        },
                } => (buf.clone(), *pos, *fold_case),
                _ => return Err(HostError::Failed),
            };
            let mut rdr = crate::reader::R7rsReader::new(&buf, pos, fc);
            let datum = match rdr.read_datum() {
                Ok(d) => d,
                Err(err) => {
                    rets[0] = Value::I64(s.raise_error(ErrorKind::Read, err.0, VAL_NIL)?);
                    return Ok(0);
                }
            };
            let new_pos = rdr.pos;
            let new_fc = rdr.fold_case;
            if let Some(SchemeVal::Port {
                data: PortData::TextInput { pos, fold_case, .. },
                ..
            }) = s.heap.get_mut(p as usize)
            {
                *pos = new_pos;
                *fold_case = new_fc;
            }
            let mut labels = HashMap::new();
            s.materialize_read_datum(&datum, &mut labels)?
        }
        P_READ_CHAR | P_PEEK_CHAR => {
            let p = argv.first().copied().unwrap_or(s.stdin_port);
            let ch_opt = match s.heap.get_mut(p as usize) {
                Some(SchemeVal::Port {
                    open: true,
                    data: PortData::TextInput { buf, pos, .. },
                }) => {
                    let ch = buf[*pos..].chars().next();
                    if *pid == P_READ_CHAR
                        && let Some(c) = ch
                    {
                        *pos += c.len_utf8();
                    }
                    ch
                }
                _ => {
                    rets[0] = Value::I64(s.raise_error(
                        ErrorKind::Read,
                        "port is closed".into(),
                        VAL_NIL,
                    )?);
                    return Ok(0);
                }
            };
            match ch_opt {
                Some(c) => s.alloc(SchemeVal::Char(c)),
                None => s.eof_handle,
            }
        }
        P_READ_LINE => {
            let p = argv.first().copied().unwrap_or(s.stdin_port);
            let line_opt = match s.heap.get_mut(p as usize) {
                Some(SchemeVal::Port {
                    open: true,
                    data: PortData::TextInput { buf, pos, .. },
                }) => {
                    if *pos >= buf.len() {
                        None
                    } else {
                        let rest = &buf[*pos..];
                        if let Some(nl) = rest.find('\n') {
                            let line = rest[..nl].trim_end_matches('\r').to_string();
                            *pos += nl + 1;
                            Some(line)
                        } else {
                            let line = rest.to_string();
                            *pos = buf.len();
                            Some(line)
                        }
                    }
                }
                _ => return Err(HostError::Failed),
            };
            match line_opt {
                Some(txt) => s.alloc(SchemeVal::Str(txt)),
                None => s.eof_handle,
            }
        }
        P_READ_STRING => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let k = usize::try_from(s.as_int(argv[0])?).map_err(|_| HostError::Failed)?;
            let p = argv.get(1).copied().unwrap_or(s.stdin_port);
            let out_opt = match s.heap.get_mut(p as usize) {
                Some(SchemeVal::Port {
                    open: true,
                    data: PortData::TextInput { buf, pos, .. },
                }) => {
                    if k == 0 {
                        Some(String::new())
                    } else if *pos >= buf.len() {
                        None
                    } else {
                        let mut taken = String::new();
                        let mut adv = 0usize;
                        for ch in buf[*pos..].chars().take(k) {
                            taken.push(ch);
                            adv += ch.len_utf8();
                        }
                        *pos += adv;
                        Some(taken)
                    }
                }
                _ => return Err(HostError::Failed),
            };
            match out_opt {
                Some(txt) => s.alloc(SchemeVal::Str(txt)),
                None => s.eof_handle,
            }
        }
        P_WRITE_CHAR => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Char(ch) = *s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let p = argv.get(1).copied().unwrap_or(s.stdout_port);
            match s.heap.get_mut(p as usize) {
                Some(SchemeVal::Port {
                    open: true,
                    data: PortData::TextOutput { buf, is_stdout },
                }) => {
                    if *is_stdout {
                        let mut tmp = [0u8; 4];
                        s.writer
                            .write_all(ch.encode_utf8(&mut tmp).as_bytes())
                            .map_err(|_| HostError::Failed)?;
                        let _ = s.writer.flush();
                    } else {
                        buf.push(ch);
                    }
                    VAL_VOID
                }
                _ => s.raise_error(ErrorKind::File, "port is closed".into(), VAL_NIL)?,
            }
        }
        P_WRITE_STRING => {
            if argv.is_empty() || argv.len() > 4 {
                return Err(HostError::Failed);
            }
            let SchemeVal::Str(txt) = s.get(argv[0])? else {
                return Err(HostError::Failed);
            };
            let chars: Vec<char> = txt.chars().collect();
            let p = argv.get(1).copied().unwrap_or(s.stdout_port);
            let start = if argv.len() >= 3 {
                usize::try_from(s.as_int(argv[2])?).map_err(|_| HostError::Failed)?
            } else {
                0
            };
            let end = if argv.len() == 4 {
                usize::try_from(s.as_int(argv[3])?).map_err(|_| HostError::Failed)?
            } else {
                chars.len()
            };
            if start > end || end > chars.len() {
                return Err(HostError::Failed);
            }
            let sub: String = chars[start..end].iter().collect();
            match s.heap.get_mut(p as usize) {
                Some(SchemeVal::Port {
                    open: true,
                    data: PortData::TextOutput { buf, is_stdout },
                }) => {
                    if *is_stdout {
                        s.writer
                            .write_all(sub.as_bytes())
                            .map_err(|_| HostError::Failed)?;
                        let _ = s.writer.flush();
                    } else {
                        buf.push_str(&sub);
                    }
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        P_FLUSH_OUT => {
            let _ = s.writer.flush();
            VAL_VOID
        }
        P_READ_U8 | P_PEEK_U8 => {
            let p = argv.first().copied().unwrap_or(s.stdin_port);
            let b_opt = match s.heap.get_mut(p as usize) {
                Some(SchemeVal::Port {
                    open: true,
                    data: PortData::BinInput { buf, pos },
                }) => {
                    let b = buf.get(*pos).copied();
                    if *pid == P_READ_U8 && b.is_some() {
                        *pos += 1;
                    }
                    b
                }
                _ => return Err(HostError::Failed),
            };
            match b_opt {
                Some(b) => s.alloc(SchemeVal::Int(i64::from(b))),
                None => s.eof_handle,
            }
        }
        P_READ_BV => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let k = usize::try_from(s.as_int(argv[0])?).map_err(|_| HostError::Failed)?;
            let p = argv.get(1).copied().unwrap_or(s.stdin_port);
            let out_opt = match s.heap.get_mut(p as usize) {
                Some(SchemeVal::Port {
                    open: true,
                    data: PortData::BinInput { buf, pos },
                }) => {
                    if k == 0 {
                        Some(Vec::new())
                    } else if *pos >= buf.len() {
                        None
                    } else {
                        let end = (*pos + k).min(buf.len());
                        let slice = buf[*pos..end].to_vec();
                        *pos = end;
                        Some(slice)
                    }
                }
                _ => return Err(HostError::Failed),
            };
            match out_opt {
                Some(bv) => s.alloc(SchemeVal::Bytevector(bv)),
                None => s.eof_handle,
            }
        }
        P_READ_BV_BANG => {
            if argv.is_empty() || argv.len() > 4 {
                return Err(HostError::Failed);
            }
            let bv_h = argv[0];
            let p = argv.get(1).copied().unwrap_or(s.stdin_port);
            let bv_len = match s.get(bv_h)? {
                SchemeVal::Bytevector(bv) => bv.len(),
                _ => return Err(HostError::Failed),
            };
            let start = if argv.len() >= 3 {
                usize::try_from(s.as_int(argv[2])?).map_err(|_| HostError::Failed)?
            } else {
                0
            };
            let end = if argv.len() == 4 {
                usize::try_from(s.as_int(argv[3])?).map_err(|_| HostError::Failed)?
            } else {
                bv_len
            };
            if start > end || end > bv_len {
                return Err(HostError::Failed);
            }
            let want = end - start;
            let bytes_opt = match s.heap.get_mut(p as usize) {
                Some(SchemeVal::Port {
                    open: true,
                    data: PortData::BinInput { buf, pos },
                }) => {
                    if want == 0 {
                        Some(Vec::new())
                    } else if *pos >= buf.len() {
                        None
                    } else {
                        let take_end = (*pos + want).min(buf.len());
                        let slice = buf[*pos..take_end].to_vec();
                        *pos = take_end;
                        Some(slice)
                    }
                }
                _ => return Err(HostError::Failed),
            };
            match bytes_opt {
                None => s.eof_handle,
                Some(chunk) => {
                    let n = chunk.len();
                    if let Some(SchemeVal::Bytevector(dst)) = s.heap.get_mut(bv_h as usize) {
                        dst[start..start + n].copy_from_slice(&chunk);
                    }
                    s.alloc(SchemeVal::Int(n as i64))
                }
            }
        }
        P_WRITE_U8 => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let b = s.as_int(argv[0])?;
            if !(0..=255).contains(&b) {
                return Err(HostError::Failed);
            }
            let p = argv.get(1).copied().unwrap_or(s.stdout_port);
            match s.heap.get_mut(p as usize) {
                Some(SchemeVal::Port {
                    open: true,
                    data: PortData::BinOutput { buf },
                }) => {
                    buf.push(b as u8);
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        P_WRITE_BV => {
            if argv.is_empty() || argv.len() > 4 {
                return Err(HostError::Failed);
            }
            let bytes = match s.get(argv[0])? {
                SchemeVal::Bytevector(bv) => bv.clone(),
                _ => return Err(HostError::Failed),
            };
            let p = argv.get(1).copied().unwrap_or(s.stdout_port);
            let start = if argv.len() >= 3 {
                usize::try_from(s.as_int(argv[2])?).map_err(|_| HostError::Failed)?
            } else {
                0
            };
            let end = if argv.len() == 4 {
                usize::try_from(s.as_int(argv[3])?).map_err(|_| HostError::Failed)?
            } else {
                bytes.len()
            };
            if start > end || end > bytes.len() {
                return Err(HostError::Failed);
            }
            match s.heap.get_mut(p as usize) {
                Some(SchemeVal::Port {
                    open: true,
                    data: PortData::BinOutput { buf },
                }) => {
                    buf.extend_from_slice(&bytes[start..end]);
                    VAL_VOID
                }
                _ => return Err(HostError::Failed),
            }
        }
        // ---- 6.14 System Interface ----
        P_GET_ENV_VAR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Str(k) = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            match std::env::var(k) {
                Ok(v) => s.alloc(SchemeVal::Str(v)),
                Err(_) => VAL_FALSE,
            }
        }
        P_GET_ENV_VARS => {
            let mut pairs = Vec::new();
            for (k, v) in std::env::vars() {
                let hk = s.alloc(SchemeVal::Str(k));
                let hv = s.alloc(SchemeVal::Str(v));
                pairs.push(s.alloc(SchemeVal::Pair(hk, hv)));
            }
            s.pack_list(&pairs, VAL_NIL)
        }
        P_COMMAND_LINE => {
            let args: Vec<i64> = std::env::args()
                .map(|a| s.alloc(SchemeVal::Str(a)))
                .collect();
            s.pack_list(&args, VAL_NIL)
        }
        P_CURRENT_SECOND => {
            #[cfg(not(target_arch = "wasm32"))]
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0);
            #[cfg(target_arch = "wasm32")]
            let secs = 0.0;
            s.alloc(SchemeVal::Float(secs))
        }
        P_CURRENT_JIFFY => {
            #[cfg(not(target_arch = "wasm32"))]
            let us = s.start_instant.elapsed().as_micros() as i64;
            #[cfg(target_arch = "wasm32")]
            let us = 0i64;
            s.alloc(SchemeVal::Int(us))
        }
        P_JIFFIES_PER_SEC => s.alloc(SchemeVal::Int(1_000_000)),
        P_FEATURES => {
            let feats: Vec<i64> = [
                "r7rs",
                "exact-closed",
                "ieee-float",
                "full-unicode",
                "tiny-scheme",
            ]
            .iter()
            .map(|f| s.intern(f))
            .collect();
            s.pack_list(&feats, VAL_NIL)
        }
        P_FILE_EXISTS_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Str(path) = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            bval(std::path::Path::new(path).exists())
        }
        P_DELETE_FILE => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Str(path) = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            if let Err(e) = std::fs::remove_file(path) {
                rets[0] = Value::I64(s.raise_error(ErrorKind::File, e.to_string(), VAL_NIL)?);
                return Ok(0);
            }
            VAL_VOID
        }
        P_OPEN_IN_FILE => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::Str(path) = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let buf = match std::fs::read_to_string(path) {
                Ok(b) => b,
                Err(e) => {
                    rets[0] = Value::I64(s.raise_error(ErrorKind::File, e.to_string(), VAL_NIL)?);
                    return Ok(0);
                }
            };
            s.alloc(SchemeVal::Port {
                open: true,
                data: PortData::TextInput {
                    buf,
                    pos: 0,
                    fold_case: false,
                },
            })
        }
        // ---- 6.11 Error Objects ----
        P_ERROR_OBJ_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(s.get(*a)?, SchemeVal::ErrorObj { .. }))
        }
        P_ERROR_OBJ_MSG => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::ErrorObj { message, .. } = s.get(*a)? else {
                return Err(HostError::Failed);
            };
            let m = message.clone();
            s.alloc(SchemeVal::Str(m))
        }
        P_ERROR_OBJ_IRR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeVal::ErrorObj { irritants, .. } = *s.get(*a)? else {
                return Err(HostError::Failed);
            };
            irritants
        }
        P_READ_ERR_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(
                s.get(*a)?,
                SchemeVal::ErrorObj {
                    kind: ErrorKind::Read,
                    ..
                }
            ))
        }
        P_FILE_ERR_P => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            bval(matches!(
                s.get(*a)?,
                SchemeVal::ErrorObj {
                    kind: ErrorKind::File,
                    ..
                }
            ))
        }
        // ---- 6.2 Rational, Complex, and Division Extras ----
        P_NUMERATOR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            match s.as_real_num(*a)? {
                Real::Exact(rat) => s.alloc_num(SchemeNum::from_rat(BigRat::from_int(rat.num))),
                Real::Inexact(f) => {
                    let rat = BigRat::from_f64_exact(f).ok_or(HostError::Failed)?;
                    s.alloc(SchemeVal::Float(rat.num.to_f64()))
                }
            }
        }
        P_DENOMINATOR => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            match s.as_real_num(*a)? {
                Real::Exact(rat) => s.alloc_num(SchemeNum::from_rat(BigRat::from_int(rat.den))),
                Real::Inexact(f) => {
                    let rat = BigRat::from_f64_exact(f).ok_or(HostError::Failed)?;
                    s.alloc(SchemeVal::Float(rat.den.to_f64()))
                }
            }
        }
        P_RATIONALIZE => {
            let [x_h, d_h] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let rx = s.as_real_num(*x_h)?;
            let rd = s.as_real_num(*d_h)?;
            let inexact = rx.is_inexact() || rd.is_inexact();
            let ex = rx.to_exact().ok_or(HostError::Failed)?;
            let ed = rd.to_exact().ok_or(HostError::Failed)?;
            let res = ex.rationalize(&ed);
            if inexact {
                s.alloc(SchemeVal::Float(res.to_f64()))
            } else {
                s.alloc_num(SchemeNum::from_rat(res))
            }
        }
        P_EXACT_ISQRT => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let SchemeNum::Real(Real::Exact(rat)) = s.as_scheme_num(*a)? else {
                return Err(HostError::Failed);
            };
            if !rat.is_int() {
                return Err(HostError::Failed);
            }
            let (root, rem) = rat.num.isqrt().ok_or(HostError::Failed)?;
            let h1 = s.alloc_num(SchemeNum::from_rat(BigRat::from_int(root)));
            let h2 = s.alloc_num(SchemeNum::from_rat(BigRat::from_int(rem)));
            s.alloc(SchemeVal::Values(vec![h1, h2]))
        }
        P_MAKE_RECT => {
            let [re_h, im_h] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let re = s.as_real_num(*re_h)?;
            let im = s.as_real_num(*im_h)?;
            let (re, im) = if re.is_inexact() && !im.is_exact_zero() && im.is_exact() {
                (re, im.to_inexact())
            } else if im.is_inexact() && re.is_exact() {
                (re.to_inexact(), im)
            } else {
                (re, im)
            };
            s.alloc_num(SchemeNum::make_rectangular(re, im))
        }
        P_MAKE_POLAR => {
            let [r_h, th_h] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let r = s.as_real_num(*r_h)?.to_f64();
            let th = s.as_real_num(*th_h)?.to_f64();
            s.alloc_num(SchemeNum::Complex(
                Real::Inexact(r * th.cos()),
                Real::Inexact(r * th.sin()),
            ))
        }
        P_REAL_PART => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let re = s.as_scheme_num(*a)?.real_part();
            s.alloc_num(SchemeNum::Real(re))
        }
        P_IMAG_PART => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let im = s.as_scheme_num(*a)?.imag_part();
            s.alloc_num(SchemeNum::Real(im))
        }
        P_MAGNITUDE => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let mag = s.as_scheme_num(*a)?.magnitude();
            s.alloc_num(SchemeNum::Real(mag))
        }
        P_ANGLE => {
            let [a] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let ang = s.as_scheme_num(*a)?.angle();
            s.alloc_num(SchemeNum::Real(ang))
        }
        P_FLOOR_DIV | P_TRUNC_DIV => {
            let [a, b] = argv.as_slice() else {
                return Err(HostError::Failed);
            };
            let ra = s.as_real_num(*a)?;
            let rb = s.as_real_num(*b)?;
            if !ra.is_integer() || !rb.is_integer() || rb.is_zero() {
                return Err(HostError::Failed);
            }
            let inexact = ra.is_inexact() || rb.is_inexact();
            let ia = ra.to_exact().ok_or(HostError::Failed)?.num;
            let ib = rb.to_exact().ok_or(HostError::Failed)?.num;
            let (mut q, mut r) = ia.div_rem(&ib).ok_or(HostError::Failed)?;
            if *pid == P_FLOOR_DIV && !r.is_zero() && (r.is_neg() != ib.is_neg()) {
                q = q.sub(&BigInt::one());
                r = r.add(&ib);
            }
            let (hq, hr) = if inexact {
                (
                    s.alloc(SchemeVal::Float(q.to_f64())),
                    s.alloc(SchemeVal::Float(r.to_f64())),
                )
            } else {
                (
                    s.alloc_num(SchemeNum::from_rat(BigRat::from_int(q))),
                    s.alloc_num(SchemeNum::from_rat(BigRat::from_int(r))),
                )
            };
            s.alloc(SchemeVal::Values(vec![hq, hr]))
        }
        // ---- 6.12 Environments & Eval ----
        P_ENVIRONMENT => VAL_TRUE,
        P_EVAL => {
            if argv.is_empty() || argv.len() > 2 {
                return Err(HostError::Failed);
            }
            let expr_src = s.format_write(argv[0], false);
            let (_, val_str) = run_source_captured(&expr_src).map_err(|_| HostError::Failed)?;
            let mut rdr = crate::reader::R7rsReader::new(&val_str, 0, false);
            let rd = rdr.read_datum().map_err(|_| HostError::Failed)?;
            let mut labels = HashMap::new();
            s.materialize_read_datum(&rd, &mut labels)?
        }
        _ => unreachable!("compiler only emits known primitive IDs"),
    };
    rets[0] = Value::I64(out);
    Ok(0)
}

pub fn build_host_functions<W: Write + 'static>() -> HostFunctions<SchemeHostState<W>> {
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
        SYM_FLOAT,
        HostSig {
            args: vec![ValueType::F64],
            rets: vec![ValueType::I64],
        },
        h_float,
    )
    .expect("float");
    f.register(
        SYM_STR,
        HostSig {
            args: vec![ValueType::Str],
            rets: vec![ValueType::I64],
        },
        h_str,
    )
    .expect("str");
    f.register(
        SYM_CHAR,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_char,
    )
    .expect("char");
    f.register(
        SYM_NUM_LIT,
        HostSig {
            args: vec![ValueType::Str],
            rets: vec![ValueType::I64],
        },
        h_num_lit,
    )
    .expect("num_lit");
    f.register(
        SYM_BYTEVEC_FROM_LIST,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_bytevec_from_list,
    )
    .expect("bytevec_from_list");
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
        SYM_APPEND2,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_append2,
    )
    .expect("append2");
    f.register(
        SYM_LIST_TO_VEC,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64],
        },
        h_list_to_vec,
    )
    .expect("list_to_vec");
    f.register(
        SYM_ENV_NEW,
        HostSig {
            args: vec![],
            rets: vec![ValueType::I64],
        },
        h_env_new,
    )
    .expect("env_new");
    f.register(
        SYM_ENV_DEFINE,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64, ValueType::I64],
            rets: vec![],
        },
        h_env_define,
    )
    .expect("env_define");
    f.register(
        SYM_ENV_SET,
        HostSig {
            args: vec![ValueType::I64, ValueType::I64, ValueType::I64],
            rets: vec![],
        },
        h_env_set,
    )
    .expect("env_set");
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
        h_env_bind_params,
    )
    .expect("env_bind_params");
    f.implement(MAKE_CLOSURE, h_make_closure)
        .expect("make_closure");
    f.implement(CLOSURE_TARGET, h_closure_target)
        .expect("closure_target");
    f.register(
        SYM_CALL_DISPATCH,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64, ValueType::I64],
        },
        h_call_dispatch,
    )
    .expect("call_dispatch");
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
        SYM_UNPACK_APPLY,
        HostSig {
            args: vec![ValueType::I64],
            rets: vec![ValueType::I64, ValueType::I64],
        },
        h_unpack_apply,
    )
    .expect("unpack_apply");
    f
}

pub type SchemeVm<W> = Vm<execution_tape::host_binding::BoundHost<SchemeHostState<W>>>;

/// Run a compiled R7RS-small Scheme tape and return `(vm, last_value_handle)`.
pub fn run_compiled<W: Write + 'static>(
    compiled: &CompiledScheme,
    entry: FuncId,
    state: SchemeHostState<W>,
    limits: Limits,
) -> Result<(SchemeVm<W>, i64), TrapInfo> {
    run_compiled_traced(compiled, entry, state, limits, TraceMask::NONE, None)
}

/// Execute a compiled Scheme program with an optional `execution_tape` `TraceSink`.
pub fn run_compiled_traced<W: Write + 'static>(
    compiled: &CompiledScheme,
    entry: FuncId,
    state: SchemeHostState<W>,
    limits: Limits,
    mask: TraceMask,
    sink: Option<&mut dyn execution_tape::trace::TraceSink>,
) -> Result<(SchemeVm<W>, i64), TrapInfo> {
    let funcs = build_host_functions::<W>();
    let verified = Arc::new(compiled.verified.clone());
    let bindings = funcs.bind(&verified).expect("Scheme host signatures match");
    let mut vm = Vm::new(bindings.with_state(state), limits);
    let unit = vm.install(verified).expect("install verified Scheme unit");
    let rets = vm.run(FuncRef::new(unit, entry), &[], mask, sink)?;
    let handle = match rets.first() {
        Some(Value::I64(h)) => *h,
        _ => unreachable!("verified return sig"),
    };
    Ok((vm, handle))
}

/// Convenience helper: parse, compile, and run R7RS-small Scheme source,
/// returning `(stdout, formatted_last_value)`.
pub fn run_source_captured(source: &str) -> Result<(String, String), Box<dyn std::error::Error>> {
    let datums = crate::parser::parse_program(source)?;
    let (compiled, entry) = crate::compiler::compile_program("inline.scm", source, &datums)?;
    let state = SchemeHostState::new(Vec::<u8>::new());
    let limits = Limits {
        fuel: 5_000_000,
        ..Limits::default()
    };
    let (vm, res) = run_compiled(&compiled, entry, state, limits)?;
    let val_str = vm.host().state().format_val(res, true);
    let out = String::from_utf8(vm.host().state().writer.clone())?;
    Ok((out, val_str))
}
