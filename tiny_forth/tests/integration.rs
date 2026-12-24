use execution_tape::vm::Trap;
use tiny_forth::compiler::{TRAP_ABORT, compile_program};
use tiny_forth::parser::{compiled_grammar, parse_program};
use tiny_forth::runtime::{ForthHostState, run_compiled, run_source_captured};

#[test]
fn arithmetic_and_stack_words() {
    let src = "\
( Classic stack manipulation and arithmetic )
3 4 + 2 * .
10 3 /MOD . .
-7 ABS 5 MIN 9 MAX .
1 2 3 ROT . . .
10 20 OVER NIP . .
";
    let (out, stack) = run_source_captured(src, []).unwrap();
    assert_eq!(out, "14 3 1 9 1 3 2 10 10 ");
    assert!(stack.is_empty());
}

#[test]
fn execute_selects_colon_words_and_negative_global_tokens() {
    let src = ": FIRST-WORD 10 ; : LAST-WORD 20 ; 12 CONSTANT EXTRA\n\
               ' FIRST-WORD EXECUTE ' LAST-WORD EXECUTE + ' EXTRA EXECUTE + .\n";
    let (out, stack) = run_source_captured(src, []).unwrap();
    assert_eq!(out, "42 ");
    assert!(stack.is_empty());
    let src = ": WORD-A 1 ; 4294967296 EXECUTE";
    let (compiled, entry) =
        compile_program("invalid.fs", src, &parse_program(src).unwrap()).unwrap();
    let state = ForthHostState::new(std::io::empty(), Vec::<u8>::new());
    let err = run_compiled(&compiled, entry, state, Default::default()).unwrap_err();
    assert!(matches!(err.trap, Trap::TrapCode(TRAP_ABORT)));
}

#[test]
fn colon_definitions_recursion_and_redefinition() {
    let src = "\
: SQUARE DUP * ;
: FACT ( n -- n! )
  DUP 2 < IF DROP 1 EXIT THEN
  DUP 1- RECURSE * ;
: DOUBLE DUP + ;
\\ Redefining DOUBLE calls the earlier DOUBLE inside its body!
: DOUBLE DOUBLE DOUBLE ;
7 SQUARE .
6 FACT .
5 DOUBLE .
";
    let (out, stack) = run_source_captured(src, []).unwrap();
    assert_eq!(out, "49 720 20 ");
    assert!(stack.is_empty());
}

#[test]
fn if_else_then_and_forth2012_flags() {
    let src = "\
: SIGN-LABEL ( n -- )
  DUP 0< IF
    DROP .\" neg \"
  ELSE
    0= IF .\" zero \" ELSE .\" pos \" THEN
  THEN ;
-5 SIGN-LABEL
0 SIGN-LABEL
8 SIGN-LABEL
TRUE . FALSE .
3 3 = . 3 4 = .
";
    let (out, _) = run_source_captured(src, []).unwrap();
    assert_eq!(out, "neg zero pos -1 0 -1 0 ");
}

#[test]
fn begin_until_and_while_repeat_loops() {
    let src = "\
: COUNTDOWN ( n -- )
  BEGIN DUP . 1- DUP 0= UNTIL DROP ;
: SUM-TO ( n -- sum )
  0 SWAP
  BEGIN DUP 0> WHILE
    DUP ROT + SWAP 1-
  REPEAT
  DROP ;
4 COUNTDOWN
10 SUM-TO .
";
    let (out, stack) = run_source_captured(src, []).unwrap();
    assert_eq!(out, "4 3 2 1 55 ");
    assert!(stack.is_empty());
}

#[test]
fn do_loop_plus_loop_nested_j_and_leave() {
    let src = "\
5 0 DO I . LOOP
10 0 DO I . 3 +LOOP
\\ Nested DO loops with I and J
3 1 DO
  2 0 DO J 10 * I + . LOOP
LOOP
\\ LEAVE exits loop cleanly
10 0 DO
  I 3 = IF LEAVE THEN
  I .
LOOP
";
    let (out, stack) = run_source_captured(src, []).unwrap();
    assert_eq!(out, "0 1 2 3 4 0 3 6 9 10 11 20 21 0 1 2 ");
    assert!(stack.is_empty());
}

#[test]
fn variables_constants_memory_and_strings() {
    let src = "\
42 CONSTANT ANSWER
VARIABLE COUNTER
10 COUNTER !
5 COUNTER +!
ANSWER .
COUNTER @ .
\\ Linear memory with HERE / ALLOT / C! / C@ and S\" / TYPE
HERE 3 CELLS ALLOT CONSTANT BUF
111 BUF !
222 BUF CELL+ !
BUF @ . BUF CELL+ @ .
S\" hello forth\" TYPE CR
CHAR A EMIT BL EMIT [CHAR] Z EMIT
";
    let (out, stack) = run_source_captured(src, []).unwrap();
    assert_eq!(out, "42 15 111 222 hello forth\nA Z");
    assert!(stack.is_empty());
}

#[test]
fn return_stack_hex_and_key_io() {
    let src = "\
10 20 >R 30 R@ + R> + + .
255 HEX . DECIMAL 255 .
HEX FF DECIMAL . $FF .
KEY EMIT KEY EMIT
";
    let (out, stack) = run_source_captured(src, *b"OK").unwrap();
    assert_eq!(out, "80 FF 255 255 255 OK");
    assert!(stack.is_empty());
}

#[test]
fn abort_traps_and_source_map_binds() {
    let src = include_str!("../examples/fibonacci.fs");
    let parsed = parse_program(src).unwrap();
    let (compiled, _) = compile_program("fibonacci.fs", src, &parsed).unwrap();
    assert!(
        compiled
            .source_map
            .bind(compiled.verified.program())
            .is_ok()
    );

    let (out, stack) = run_source_captured(src, []).unwrap();
    assert_eq!(
        out,
        "Fibonacci 0..10:\n0 1 1 2 3 5 8 13 21 34 55 \n10! = 3628800 \n"
    );
    assert!(stack.is_empty());

    // ABORT traps cleanly with TRAP_ABORT
    let bad = parse_program("1 2 ABORT").unwrap();
    let (c_bad, entry) = compile_program("abort.fs", "1 2 ABORT", &bad).unwrap();
    let state = ForthHostState::new(std::io::empty(), Vec::<u8>::new());
    let err = run_compiled(&c_bad, entry, state, Default::default()).unwrap_err();
    assert!(matches!(err.trap, Trap::TrapCode(TRAP_ABORT)));

    // Grammar validates cleanly
    let g = compiled_grammar();
    assert!(!g.effective_rules().is_empty());
}

#[test]
fn cli_and_repl_coverage() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let bin = env!("CARGO_BIN_EXE_tiny_forth");
    let help = Command::new(bin).arg("--help").output().unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("tiny_forth"));

    let bad = Command::new(bin).args(["a.fs", "b.fs"]).output().unwrap();
    assert!(!bad.status.success());

    let ex = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/fibonacci.fs");
    let dis = Command::new(bin).args(["--disasm", ex]).output().unwrap();
    assert!(dis.status.success());
    assert!(!dis.stdout.is_empty());

    let run = Command::new(bin).arg(ex).output().unwrap();
    assert!(run.status.success());
    assert!(String::from_utf8_lossy(&run.stdout).contains("55"));

    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let repl_input = "\n: DOUBLE DUP + ;\nDISASM\n21 DOUBLE .\n1 0 /\n;\nUNKNOWN_WORD_XYZ\nHEX #42 . %1010 . DECIMAL\nBYE\n";
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(repl_input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("42"));

    // EOF exit (no BYE)
    let eof = Command::new(bin).stdin(Stdio::null()).output().unwrap();
    assert!(eof.status.success());
}

#[test]
fn extra_forth_words_and_control_coverage() {
    use tiny_forth::compiler::compile_program;
    use tiny_forth::parser::parse_program;
    use tiny_forth::runtime::run_source_captured;

    let src = r#"
: COUNT3 0 BEGIN 1+ DUP 3 = IF EXIT THEN AGAIN ;
1 2 TUCK .S DROP DROP DROP
10 20 30 2 PICK . DROP DROP DROP
3 4 <> . 4 4 <> .
3 4 <= . 5 4 <= .
5 4 >= . 3 4 >= .
5 0<> . 0 0<> .
-1 1 U> . 1 -1 U> .
65 EMIT SPACE 3 SPACES 66 EMIT
42 U.
255 HEX U. DECIMAL
COUNT3 .
"#;
    let (out, _stack) = run_source_captured(src, []).unwrap();
    assert!(out.contains("<3> 2 1 2 "));
    assert!(out.contains("A    B"));
    assert!(out.contains("42 "));
    assert!(out.contains("FF "));
    assert!(out.ends_with("3 "));

    // Error paths (unmatched control flow, unknown word, LEAVE outside DO)
    for bad in [
        "IF 1",
        "ELSE",
        "THEN",
        "LOOP",
        "UNTIL",
        "UNKNOWN_XYZ",
        "LEAVE",
    ] {
        let msg = match parse_program(bad) {
            Err(e) => e.to_string(),
            Ok(p) => compile_program("bad.fs", bad, &p)
                .err()
                .unwrap()
                .to_string(),
        };
        assert!(!msg.is_empty());
    }
    let unclosed = parse_program(": UNCLOSED 1 2").unwrap();
    assert!(
        !compile_program("u.fs", ": UNCLOSED 1 2", &unclosed)
            .err()
            .unwrap()
            .to_string()
            .is_empty()
    );
}

#[test]
fn malformed_forth_syntax_errors() {
    use tiny_forth::parser::parse_program;

    for bad in [";", "ELSE", "THEN", "UNTIL", "REPEAT", "LOOP", "+LOOP"] {
        let err = parse_program(bad).expect_err(&format!("expected parse error for {bad:?}"));
        assert!(!err.to_string().is_empty());
    }
}

#[test]
fn recurse_outside_colon_is_compile_error() {
    use tiny_forth::compiler::compile_program;
    use tiny_forth::parser::parse_program;

    let p = parse_program("RECURSE").unwrap();
    let err = compile_program("bad.fs", "RECURSE", &p).err().unwrap();
    assert!(err.to_string().contains("RECURSE"));
}

#[test]
fn runtime_key_and_bounds_traps_coverage() {
    use tiny_forth::runtime::run_source_captured;

    // KEY reading a byte from real reader (`Cursor`) + trapping cleanly on EOF!
    use execution_tape::vm::Limits;
    use std::io::Cursor;
    use tiny_forth::compiler::compile_program;
    use tiny_forth::parser::parse_program;
    use tiny_forth::runtime::{ForthHostState, run_compiled};

    let p = parse_program("KEY .").unwrap();
    let (c, entry) = compile_program("k.fs", "KEY .", &p).unwrap();
    let st = ForthHostState::new(Cursor::new(vec![65u8]), Vec::<u8>::new());
    let vm = run_compiled(&c, entry, st, Limits::default()).unwrap();
    assert_eq!(
        String::from_utf8(vm.host().state().writer.clone()).unwrap(),
        "65 "
    );

    // KEY on EOF traps cleanly
    assert!(run_source_captured("KEY", []).is_err());

    for trap_src in [
        "-1 PICK",
        "99 PICK",
        "-1 @",
        "9999999 @",
        "1 -1 !",
        "1 9999999 !",
        "-1 5 TYPE",
        "0 -1 TYPE",
        "-1 5 65 FILL",
        "-1 0 5 MOVE",
        "DROP",
        "SWAP",
        "OVER",
        "ROT",
        "2DUP",
        "2OVER",
        ">R",
    ] {
        assert!(
            run_source_captured(trap_src, []).is_err(),
            "expected runtime trap for {trap_src:?}"
        );
    }
}

#[test]
fn remaining_forth_runtime_limits_and_traps() {
    use tiny_forth::runtime::run_source_captured;

    // Bare `-` word (hits `rest.is_empty()` in literal parser)
    assert_eq!(run_source_captured("10 3 - .", []).unwrap().0, "7 ");

    for trap_src in [
        // Data stack overflow (> 1024)
        "5000 0 DO 1 LOOP",
        // Return stack overflow (> 1024)
        "5000 0 DO 1 >R LOOP",
        // Memory ALLOT overflow (> 65536 bytes)
        "100000 ALLOT",
        "65536 ALLOT 1 ,",
        ": DEEPDO 1 0 DO RECURSE LOOP ; DEEPDO",
        // J without outer DO loop
        "1 0 DO J DROP LOOP",
        // C@, C!, 2@, 2!, +! out of bounds
        "-1 C@",
        "1 -1 C!",
        "-1 2@",
        "1 2 -1 2!",
        "1 -1 +!",
        // TYPE / FILL / MOVE negative/OOB length
        "65530 20 TYPE",
        "65530 20 65 FILL",
        "0 65530 20 MOVE",
        // Division by zero across all division words
        "10 0 /",
        "10 0 MOD",
        "10 0 /MOD",
        "10 2 0 */",
        "10 2 0 */MOD",
        "10 0 0 UM/MOD",
        "10 0 0 FM/MOD",
        "10 0 0 SM/REM",
    ] {
        assert!(
            run_source_captured(trap_src, []).is_err(),
            "expected runtime trap for Forth {trap_src:?}"
        );
    }
}

#[test]
fn pictured_numeric_accept_count_and_multi_while() {
    use tiny_forth::runtime::run_source_captured;

    // COUNT on a counted string + >NUMBER with lowercase hex + non-digit stop + ACCEPT with scripted line + multi-WHILE without ELSE!
    let src = r#"
CREATE CSTR 3 C, 65 C, 66 C, 67 C,
CSTR COUNT TYPE SPACE
S" 1aZ" 0 0 2SWAP HEX >NUMBER DECIMAL SWAP DROP . DROP .
CREATE INBUF 10 CHARS ALLOT
INBUF 10 ACCEPT INBUF SWAP TYPE SPACE
: MW 0 BEGIN DUP 3 < WHILE DUP 2 < WHILE 1+ REPEAT 99 THEN ;
MW . .
"#;
    let (out, _) = run_source_captured(src, b"HI\n".iter().copied()).unwrap();
    assert_eq!(out, "ABC 1 26 HI 99 2 ");

    // Error paths for >NUMBER and ACCEPT (negative / OOB)
    for bad in [
        "0 0 -1 5 >NUMBER",
        "0 0 0 -1 >NUMBER",
        "0 0 65530 20 >NUMBER",
        "-1 5 ACCEPT",
        "0 -1 ACCEPT",
        "65530 20 ACCEPT",
    ] {
        assert!(
            run_source_captured(bad, []).is_err(),
            "expected trap for {bad}"
        );
    }
}

#[test]
fn deep_tail_recurse_runs_in_constant_stack() {
    use tiny_forth::runtime::run_source_captured;

    // 25,000 recursive calls in O(1) VM call stack via self-tail RECURSE!
    let src = r#"
: SUM-TAIL ( acc n -- total )
  DUP 0= IF DROP EXIT THEN
  SWAP OVER + SWAP 1- RECURSE ;

: SUM-EXIT ( acc n -- total )
  DUP 0= IF DROP EXIT THEN
  SWAP OVER + SWAP 1- RECURSE EXIT ;

0 25000 SUM-TAIL .
0 10000 SUM-EXIT .
"#;
    let (out, _) = run_source_captured(src, []).unwrap();
    // 25000*25001/2 = 312512500, 10000*10001/2 = 50005000
    assert_eq!(out, "312512500 50005000 ");
}
